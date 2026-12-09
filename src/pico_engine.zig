//! The MLX text-generation engine behind libPicoMlxServe.dylib (`src/embed_lib.zig`): open a model directory, turn
//! text into token ids and back, and generate from a prompt of token ids. It is the server's own boot
//! (`main.zig`, `host/http/server.zig` `serve`) without the HTTP listener: one scheduler, whose inference thread
//! loads the model and runs every forward, and one registry holding that model.
//!
//! One model is open at a time: the engine's launch state (`server.launch()`, the admission hooks) is one per
//! process, and MLX has one caller, the inference thread.
//!
//! Callbacks run on the inference thread. Inside one, what would wait for that thread is refused at once:
//! `pico_ms_close` does nothing (the handle stays open; close it after the callback returns), `pico_ms_trim` returns
//! -1, `pico_ms_submit` returns 1 (no callback follows), and `pico_ms_open` returns NULL with a message.
//! `pico_ms_cancel`, `pico_ms_tokenize`, `pico_ms_detokenize`, `pico_ms_model_memory`, `pico_ms_can_serve` and
//! `pico_ms_load_bytes` work there as anywhere.
//!
//! Once `pico_ms_close` has begun, a submission, cancel, tokenize, detokenize or trim on the handle is refused before
//! it reads anything of the engine, and close frees nothing while one that began earlier is still inside. A second
//! close does nothing. A call after close has returned is refused too, unless a model opened since has the same
//! address; the handle is gone, so don't count on that.
//!
//! What opening a model leaves alone: no signal handler (the `Io` is `init_single_threaded`'s, which installs
//! none), no environment variable, no listener, no outside plugin, no sleep assertion, and nothing written outside
//! MLX and Metal's own doing: the warm-up marker, the SSD prefix cache and the round-cost table stay off, and
//! `model-settings.json` is not read (`embed_lib.mlx_serve_embedded`). It does set this MLX's buffer-pool cap and
//! wired limit, as the server does (`configureProcess`, `mlx.applyWiredPolicy`).
//!
//! The engine plans memory as if the machine were its own. A host that runs other work on the GPU, such as its own
//! MLX, opens the model with a memory limit (`pico_ms_open`), and the engine keeps to it: see `limitMemory`.

const std = @import("std");
const lib = @import("embed_lib.zig");
const abi = @import("abi/engine.zig");
const mlx = @import("mlx/ffi.zig");
const mlx_state = @import("mlx/state.zig");
const log = @import("sdk/util/log.zig");
const model_mod = @import("sdk/config/model.zig");
const tokenizer_mod = @import("sdk/tokenizer/tokenizer.zig");
const chat_mod = @import("host/chat/chat.zig");
const gen_mod = @import("host/media_jobs/gen.zig");
const registry_mod = @import("host/registry/registry.zig");
const requests = @import("host/gpu_thread/requests.zig");
const server_mod = @import("host/http/server.zig");
const scheduler = @import("engines/mlx/scheduler.zig");
const configure = @import("engines/mlx/configure.zig");
const admission = @import("engines/mlx/engine_admission.zig");
const admit_mod = @import("engines/mlx/admission/admit.zig");
const preflight = @import("engines/mlx/runtime/preflight.zig");
const system = @import("sdk/util/system.zig");
const publishHotCacheResidency = @import("engines/mlx/cache/budget.zig").publishHotCacheResidency;
const Slot = @import("engines/mlx/slot.zig").Slot;
const Scheduler = scheduler.Scheduler;
const LoadedModel = registry_mod.LoadedModel;
const ModelRegistry = registry_mod.ModelRegistry;
const ModelConfig = model_mod.ModelConfig;
const Tokenizer = tokenizer_mod.Tokenizer;

const gpa = std.heap.c_allocator;

/// Requests decoded in one batched pass; more wait their turn.
const max_concurrent: u32 = 8;

/// `std.Io.Threaded.init` installs SIGIO and SIGPIPE handlers; the statically initialized instance installs none.
/// Nothing here cancels a task or runs one concurrently, which is all that instance leaves out.
var threaded: std.Io.Threaded = blk: {
    var t: std.Io.Threaded = .init_single_threaded;
    t.allocator = gpa;
    break :blk t;
};

fn theIo() std.Io {
    return threaded.io();
}

/// `f(args)` on a thread of the library's own, started for the call and joined before it returns; null when the
/// thread could not start. A pack's config parse alone takes over 1 MB of stack, and a caller may have 512 KB (a
/// Grand Central Dispatch or Swift concurrency thread): what parses a config, or loads or frees a model, runs here.
/// The calls left on the caller's thread stay under 64 KB.
fn onOwnStack(comptime R: type, comptime f: anytype, args: anytype) ?R {
    const Call = struct {
        args: @TypeOf(args),
        result: R = undefined,

        fn run(c: *@This()) void {
            c.result = @call(.auto, f, c.args);
        }
    };
    var call: Call = .{ .args = args };
    const t = std.Thread.spawn(.{}, Call.run, .{&call}) catch return null;
    t.join();
    return call.result;
}

/// Guards `open_engine` and the once-per-process settings.
var open_mutex: @import("sdk/util/os_mutex.zig").Mutex = .{};
var open_engine: ?*Engine = null;
var process_configured = false;

/// The handle calls may use, from its open until its close begins. Under `handle_mutex` a call checks its handle
/// against it and becomes one of the engine's users (`Engine.enter`) in one step, and close lets go of it there
/// before it drains: a call that began earlier is one close waits for, and one after reads nothing of the engine.
/// Apart from `open_mutex`, which a load and a teardown hold for seconds.
var handle_mutex: @import("sdk/util/os_mutex.zig").Mutex = .{};
var live_handle: ?*Engine = null;

/// The engine behind `h`, the caller one of its users until `leave`; null, with nothing of it read, when `h` is not
/// the open handle or its close has begun.
fn acquire(h: ?*anyopaque) ?*Engine {
    const p = h orelse return null;
    handle_mutex.lock();
    defer handle_mutex.unlock();
    const e = live_handle orelse return null;
    if (@intFromPtr(e) != @intFromPtr(p)) return null;
    return if (e.enter()) e else null;
}

/// Calls may use `e` from now on.
fn adopt(e: *Engine) void {
    handle_mutex.lock();
    defer handle_mutex.unlock();
    live_handle = e;
}

/// Calls with `e` are refused from now on; false when it was not the open handle, as on a second close.
fn letGo(e: *Engine) bool {
    handle_mutex.lock();
    defer handle_mutex.unlock();
    const live = live_handle orelse return false;
    if (live != e) return false;
    live_handle = null;
    return true;
}

/// Set on the inference thread while it runs one of the caller's callbacks: what would wait on that thread is
/// refused there (`pico_ms_close`, `pico_ms_trim`, `pico_ms_submit`, `pico_ms_open`).
threadlocal var in_callback = false;

fn release(r: *Request) void {
    if (r.refs.fetchSub(1, .acq_rel) == 1) destroy(r);
}

fn destroy(r: *Request) void {
    r.alloc.free(r.end_ids);
    r.alloc.destroy(r);
}

fn deliver(r: *Request, tokens: ?[*]const i32, n: i32, status: i32, usage: ?*const [6]i64) void {
    in_callback = true;
    defer in_callback = false;
    r.cb(r.ctx, tokens, n, status, usage);
}

pub const EventCb = *const fn (ctx: ?*anyopaque, tokens: ?[*]const i32, n: i32, status: i32, usage: ?*const [6]i64) callconv(.c) void;

const Status = enum(i32) { stopped = 0, cancelled = 1, failed = 2, length = 3 };

const Request = struct {
    engine: *Engine,
    /// The engine's, copied: the last owner may let go after the engine is freed.
    alloc: std.mem.Allocator,
    id: u64,
    cb: EventCb,
    ctx: ?*anyopaque,
    /// Set by `submit` once the scheduler has the slot, or by the slot's last event, whichever comes first.
    slot: ?*Slot = null,
    /// The thread inside `submit`. Events come from the inference thread; one from this thread is the scheduler
    /// freeing a slot it refused, never a real one.
    submitter: std.Thread.Id,
    cancel_wanted: bool = false,
    prompt_tokens: u32 = 0,
    cached: u32 = 0,
    generated: i64 = 0,
    /// The tokens this request's reply ends on, its own copy: the caller's, or the model's end tokens.
    end_ids: []u32 = &.{},
    /// An end token the engine handed over as a generated token: the reply ends there.
    end_token: i64 = -1,
    /// Past its final callback (under `Engine.mu`).
    finished: bool = false,
    /// Its owners: the submitting call, until it has published the slot, and the engine, until the reaper has handed
    /// the slot back. A request can finish and be reaped before its submitter returns from the scheduler; the last
    /// owner frees it, so the submitter never meets another request at its address.
    refs: std.atomic.Value(u8) = .init(2),
};

const Engine = struct {
    io: std.Io,
    model_dir: []u8,
    registry: *ModelRegistry,
    entry: *LoadedModel,
    sch: *Scheduler,
    /// Prompt and reply together, frozen at load.
    context: u32,
    /// The model's end tokens.
    end_ids: []const u32,
    /// Where requests live.
    alloc: std.mem.Allocator = gpa,
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    /// Accepted requests that have not had their final callback.
    live: std.ArrayList(*Request) = .empty,
    /// Requests past their final callback whose slot the reaper still hands back.
    done: std.ArrayList(*Request) = .empty,
    reaping: u32 = 0,
    /// Calls inside the engine past its lock: each from `acquire` until `leave` (a submission, a cancel, a tokenize, a
    /// detokenize, a trim), and a submission again from `track` until it has published or been refused. Close frees
    /// nothing while any is.
    users: u32 = 0,
    /// Close has begun: no request, tokenize, detokenize or trim is taken.
    closing: bool = false,
    /// Close has drained: the reaper ends.
    stop: bool = false,
    reaper: ?std.Thread = null,
    /// What the model's memory limit replaced, put back when it closes; null when it was opened without one.
    replaced: ?Replaced = null,

    fn config(e: *const Engine) *ModelConfig {
        return e.entry.config.?;
    }

    fn tok(e: *const Engine) *const Tokenizer {
        return e.entry.tokenizer.?;
    }

    fn findLive(e: *Engine, id: u64) ?*Request {
        for (e.live.items) |r| if (r.id == id) return r;
        return null;
    }

    /// Cancels every request and waits until each has had its final callback and its slot is back with the scheduler,
    /// or was refused; then takes no more, and lets the reaper end.
    fn drain(e: *Engine) void {
        e.mu.lockUncancelable(e.io);
        defer e.mu.unlock(e.io);
        e.closing = true;
        for (e.live.items) |r| cancelLocked(r);
        while (e.live.items.len > 0 or e.done.items.len > 0 or e.reaping > 0 or e.users > 0) e.cond.waitUncancelable(e.io, &e.mu);
        e.stop = true;
        e.cond.broadcast(e.io);
    }

    fn newRequest(e: *Engine, id: u64, end_ids: []const u32, cb: EventCb, ctx: ?*anyopaque) !*Request {
        const ends = try e.alloc.dupe(u32, end_ids);
        errdefer e.alloc.free(ends);
        const r = try e.alloc.create(Request);
        r.* = .{
            .engine = e, .alloc = e.alloc, .id = id, .cb = cb, .ctx = ctx, .submitter = std.Thread.getCurrentId(),
            .end_ids = ends,
        };
        return r;
    }

    /// Takes `r` into the live set, its submitter one of the engine's users until `publish` or `untrack`; false, and
    /// nothing changed, when the engine is closing or `r.id` is live.
    fn track(e: *Engine, r: *Request) bool {
        e.mu.lockUncancelable(e.io);
        defer e.mu.unlock(e.io);
        if (e.closing or e.stop or e.findLive(r.id) != null) return false;
        e.live.append(gpa, r) catch return false;
        e.users += 1;
        return true;
    }

    /// A call that uses the engine past its lock begins; false once close has begun.
    fn enter(e: *Engine) bool {
        e.mu.lockUncancelable(e.io);
        defer e.mu.unlock(e.io);
        if (e.closing) return false;
        e.users += 1;
        return true;
    }

    /// That call is done with the engine: its last touch of it.
    fn leave(e: *Engine) void {
        e.mu.lockUncancelable(e.io);
        defer e.mu.unlock(e.io);
        e.users -= 1;
        e.cond.broadcast(e.io);
    }

    /// A submission refused after `track`: no event of `r` was passed on and none follows. Wakes a close waiting for
    /// the live set to empty.
    fn untrack(e: *Engine, r: *Request) void {
        e.mu.lockUncancelable(e.io);
        for (e.live.items, 0..) |x, i| if (x == r) {
            _ = e.live.swapRemove(i);
            break;
        };
        e.users -= 1;
        e.cond.broadcast(e.io);
        e.mu.unlock(e.io);
        destroy(r);
    }

    /// The submitter's last word on `r`: the slot the scheduler gave it, unless `r` has finished (the slot may then
    /// be freed). Lets go of the submitter's reference.
    fn publish(e: *Engine, r: *Request, slot: *Slot) void {
        {
            e.mu.lockUncancelable(e.io);
            defer e.mu.unlock(e.io);
            if (!r.finished) {
                r.slot = slot;
                if (r.cancel_wanted) cancelLocked(r);
            }
            // The submitter is done with the engine: close may free it once the lock is let go.
            e.users -= 1;
            e.cond.broadcast(e.io);
        }
        release(r);
    }

    /// `r`'s final callback has returned: it leaves the live set, and the reaper hands its slot back.
    fn retire(e: *Engine, r: *Request, slot: *Slot) void {
        e.mu.lockUncancelable(e.io);
        defer e.mu.unlock(e.io);
        r.slot = slot;
        r.finished = true;
        for (e.live.items, 0..) |x, i| if (x == r) {
            _ = e.live.swapRemove(i);
            break;
        };
        e.done.append(gpa, r) catch @panic("pico_ms: out of memory");
        e.cond.broadcast(e.io);
    }

    /// The reaper's next finished request; null once the engine stops with none left.
    fn takeDone(e: *Engine) ?*Request {
        e.mu.lockUncancelable(e.io);
        defer e.mu.unlock(e.io);
        while (e.done.items.len == 0 and !e.stop) e.cond.waitUncancelable(e.io, &e.mu);
        const r = e.done.pop() orelse return null;
        e.reaping += 1;
        return r;
    }

    /// The reaper has handed `r`'s slot back to the scheduler.
    fn reaped(e: *Engine, r: *Request) void {
        release(r);
        e.mu.lockUncancelable(e.io);
        defer e.mu.unlock(e.io);
        e.reaping -= 1;
        e.cond.broadcast(e.io);
    }
};

// ── sink: the scheduler's events for one request, on the inference thread

fn isEnd(r: *const Request, token: u32) bool {
    for (r.end_ids) |id| if (id == token) return true;
    return false;
}

fn onEvent(ctx: *anyopaque, slot_addr: u64, ev: *const abi.Event) callconv(.c) abi.Action {
    const r: *Request = @ptrCast(@alignCast(ctx));
    if (std.Thread.getCurrentId() == r.submitter) return .go;
    const e = r.engine;
    switch (ev.kind) {
        .prefilled => {
            r.prompt_tokens = ev.prompt_tokens;
            r.cached = ev.cached;
        },
        .tokens => {
            if (r.end_token >= 0) return .stop;
            const ids = abi.items(u32, ev.tokens);
            // The engine ends a reply before its end token; one that still arrives as a token ends it here.
            const n = for (ids, 0..) |t, i| {
                if (isEnd(r, t)) break i;
            } else ids.len;
            if (n > 0) {
                r.generated += @intCast(n);
                deliver(r, @ptrCast(ids.ptr), @intCast(n), -1, null);
            }
            if (n < ids.len) {
                r.end_token = ids[n];
                return .stop;
            }
        },
        .audio => {},
        .finished => {
            const slot: *Slot = @ptrFromInt(slot_addr);
            var status: Status = switch (ev.reason) {
                .stop => .stopped,
                .length => .length,
                .cancelled => .cancelled,
                .failed => .failed,
            };
            var end: i64 = -1;
            if (r.end_token >= 0) {
                status = .stopped;
                end = r.end_token;
            } else if (status == .stopped) {
                // The generator stopped on the token it was about to yield.
                if (slot.legacy_gen) |*g| if (isEnd(r, g.next_token_id)) {
                    end = g.next_token_id;
                };
            }
            if (status == .failed) log.err("pico_ms: request {d} failed: {s}\n", .{ r.id, ev.verdict.why.slice() });
            const stats: abi.Stats = if (ev.stats) |s| s.* else .{};
            const usage: [6]i64 = .{
                r.prompt_tokens -| r.cached,
                r.cached,
                r.generated,
                @intCast(stats.prefill_ns / std.time.ns_per_us),
                @intCast(stats.decode_ns / std.time.ns_per_us),
                end,
            };
            deliver(r, null, 0, @backingInt(status), &usage);
            e.retire(r, slot);
        },
    }
    return .go;
}

/// Hands each finished request's slot back to the scheduler. `complete` waits out the pass that holds the slot, so
/// it cannot run on the inference thread that just finished it.
fn reaperLoop(e: *Engine) void {
    while (e.takeDone()) |r| {
        scheduler.complete(e.sch, r.slot.?);
        e.reaped(r);
    }
}

// ── model directory checks, without a handle

fn dirOf(model_dir: ?[*:0]const u8) ?[]const u8 {
    const d = std.mem.span(model_dir orelse return null);
    return if (std.fs.path.isAbsolute(d)) std.mem.trimEnd(u8, d, "/") else null;
}

fn hasFile(io: std.Io, dir: []const u8, name: []const u8) bool {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = std.fmt.bufPrint(&buf, "{s}/{s}", .{ dir, name }) catch return false;
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

/// The config of a pack this library's MLX engine generates text from; caller deinits. An error otherwise.
fn servedConfig(io: std.Io, dir: []const u8) !ModelConfig {
    var config = try model_mod.parseConfig(io, gpa, dir);
    errdefer config.deinit(gpa);
    if (!servesText(&config)) return error.UnsupportedModel;
    if (!hasFile(io, dir, "tokenizer.json") and !hasFile(io, dir, "vocab.json")) return error.TokenizerMissing;
    return config;
}

/// Whether this library runs `config` as a text model: only a plugin of the tree serves a pack (`load.zig`), a media
/// pack is no text model, and nor is a pack that parses as an embedder, a companion or a drafter. `pico_ms_can_serve`
/// goes by it, and the model-support export (`embed_lib.zig`) is tested against it.
pub fn servesText(config: *const ModelConfig) bool {
    const binding = config.plugin orelse return false;
    if (binding.outside or gen_mod.modalityFromType(config.model_type) != null) return false;
    return !(binding.parsed.caps.embed or binding.parsed.caps.companion or binding.parsed.caps.drafter);
}

/// tokenizer_config.json's `eos_token`, the token a chat turn ends on, in `gpa`; null when the file names none.
fn turnEndToken(io: std.Io, dir: []const u8) ?[]const u8 {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = std.fmt.bufPrint(&buf, "{s}/tokenizer_config.json", .{dir}) catch return null;
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20)) catch return null;
    defer gpa.free(text);
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, text, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const v = parsed.value.object.get("eos_token") orelse return null;
    const name = switch (v) {
        .string => |s| s,
        .object => |o| if (o.get("content")) |c| (if (c == .string) c.string else return null) else return null,
        else => return null,
    };
    return gpa.dupe(u8, name) catch null;
}

fn loadBytes(io: std.Io, dir: []const u8) !u64 {
    var config = try servedConfig(io, dir);
    defer config.deinit(gpa);
    const bytes = try preflight.residentModelDiskBytes(gpa, io, dir, &config);
    return if (bytes == 0) error.WeightsMissing else bytes;
}

/// The bytes loading the pack at `dir` takes, -1 when this library does not serve it.
fn loadBytesOf(dir: []const u8) i64 {
    return @intCast(loadBytes(theIo(), dir) catch return -1);
}

export fn pico_ms_can_serve(model_dir: ?[*:0]const u8) i32 {
    return @intFromBool(pico_ms_load_bytes(model_dir) >= 0);
}

export fn pico_ms_load_bytes(model_dir: ?[*:0]const u8) i64 {
    lib.ensureInit();
    const dir = dirOf(model_dir) orelse return -1;
    return onOwnStack(i64, loadBytesOf, .{dir}) orelse -1;
}

/// The smallest memory limit `pico_ms_open` opens the pack at `model_dir` with: its weights and the load's own room
/// for warmup and a first KV cache (`preflight.loadRequirementBytes`), which the load checks against the limit.
/// -1 when this library does not serve it.
export fn pico_ms_min_memory_limit(model_dir: ?[*:0]const u8) i64 {
    const bytes = pico_ms_load_bytes(model_dir);
    if (bytes < 0) return -1;
    return @intCast(preflight.loadRequirementBytes(@intCast(bytes)));
}

// ── open, close

/// The engine's process-wide settings, as `main` sets them from its flags, once. Sleep is not held off while a
/// request runs, and MLX's buffer pool is capped (its own default is most of RAM).
fn configureProcess() void {
    if (process_configured) return;
    process_configured = true;
    configure.apply(&.{ .no_vision = true, .prevent_sleep = false });
    mlx_state.applyMlxCacheLimit();
    var metal = false;
    if (mlx.mlx_metal_is_available(&metal) == 0 and metal) {
        const gpu = mlx.mlx_device_new_type(.gpu, 0);
        defer _ = mlx.mlx_device_free(gpu);
        _ = mlx.mlx_set_default_device(gpu);
    }
    _ = mlx.mlx_random_seed(@intCast(std.Io.Timestamp.now(theIo(), .real).toMilliseconds()));
}

fn fail(err: ?[*]u8, err_len: i32, comptime fmt: []const u8, args: anytype) ?*anyopaque {
    if (err) |p| if (err_len > 0) {
        const buf = p[0..@intCast(err_len)];
        const text = std.fmt.bufPrint(buf[0 .. buf.len - 1], fmt, args) catch buf[0 .. buf.len - 1];
        buf[text.len] = 0;
    };
    return null;
}

/// Opens the model in `model_dir`, an absolute path. `memory_limit` is the most the model may hold, in bytes: its
/// weights, every request's KV cache, the kept prompt prefixes and MLX's buffer pool. 0 or less plans against the
/// whole machine, as the server does without `--gpu-ceiling-gib`. NULL on failure, with the reason in `err`.
export fn pico_ms_open(model_dir: ?[*:0]const u8, memory_limit: i64, err: ?[*]u8, err_len: i32) ?*anyopaque {
    if (in_callback) return fail(err, err_len, "not inside a callback: call pico_ms_open after it returns", .{});
    lib.ensureInit();
    const dir = dirOf(model_dir) orelse return fail(err, err_len, "the model directory must be an absolute path", .{});
    return onOwnStack(?*anyopaque, openHandle, .{ dir, memory_limit, err, err_len }) orelse fail(err, err_len, "no thread to load the model on", .{});
}

fn openHandle(dir: []const u8, memory_limit: i64, err: ?[*]u8, err_len: i32) ?*anyopaque {
    open_mutex.lock();
    defer open_mutex.unlock();
    if (open_engine != null) return fail(err, err_len, "a model is already open: this library serves one at a time", .{});
    configureProcess();
    const replaced = limitMemory(memory_limit);
    const e = open(dir) catch |x| {
        restoreMemory(replaced);
        var mlx_buf: [512]u8 = undefined;
        const why = mlx.takeError(&mlx_buf) orelse "";
        return fail(err, err_len, "{s}{s}{s}", .{ @errorName(x), if (why.len > 0) ": " else "", why });
    };
    e.replaced = replaced;
    open_engine = e;
    adopt(e);
    return e;
}

/// What a memory limit replaced: the ceiling the engine's plans read, whether it was a host's grant, and MLX's own
/// memory limit.
const Replaced = struct { ceiling: ?u64, host_grant: bool, mlx_limit: usize };

/// Holds the model about to open to `bytes`, before it loads. Every plan the engine makes reads one ceiling, the one
/// the server's `--gpu-ceiling-gib` sets (`system.deviceWorkingSet`): the context the model is served with, each
/// request's admission, the wired limit and the kept prefixes. The limit is the host's grant, and the host keeps the
/// system's headroom, so the context is planned to the whole limit with no OS reserve of the engine's own
/// (`memory_ceiling.contextCeiling`). Each request's admission still checks the RAM free at that moment less the
/// reserve, since the host's accounting can't hold memory against other apps. MLX's buffer pool is capped on its own
/// (`configureProcess`) and would sit on top of the limit; MLX's memory limit makes the pool give buffers back before
/// the pool and the live buffers together pass it. Null, changing nothing, when `bytes` is 0 or less.
fn limitMemory(bytes: i64) ?Replaced {
    if (bytes <= 0) return null;
    const limits = system.memoryOverrides();
    var replaced: Replaced = .{ .ceiling = limits.static_ceiling, .host_grant = limits.host_grant, .mlx_limit = 0 };
    limits.static_ceiling = @intCast(bytes);
    limits.host_grant = true;
    _ = mlx.mlx_set_memory_limit(&replaced.mlx_limit, @intCast(bytes));
    return replaced;
}

fn restoreMemory(replaced: ?Replaced) void {
    const r = replaced orelse return;
    system.memoryOverrides().static_ceiling = r.ceiling;
    system.memoryOverrides().host_grant = r.host_grant;
    var limit: usize = 0;
    _ = mlx.mlx_set_memory_limit(&limit, r.mlx_limit);
}

fn open(dir: []const u8) !*Engine {
    const io = theIo();
    const config = try gpa.create(ModelConfig);
    var owned = true; // until the load installs config, tokenizer and chat config on the registry's entry
    config.* = servedConfig(io, dir) catch |x| {
        gpa.destroy(config);
        return x;
    };
    defer if (owned) {
        config.deinit(gpa);
        gpa.destroy(config);
    };
    const tok = try gpa.create(Tokenizer);
    tok.* = tokenizer_mod.loadTokenizerAny(io, gpa, dir) catch |x| {
        gpa.destroy(tok);
        return x;
    };
    defer if (owned) {
        tok.deinit();
        gpa.destroy(tok);
    };
    // No chat template: the caller renders its own prompts, and loading one would bring in the Jinja renderer. The
    // turn terminator it names (Qwen's `<|im_end|>`) still joins the end tokens below.
    const chat_config = try gpa.create(chat_mod.ChatConfig);
    chat_config.* = .{
        .chat_template = gpa.dupe(u8, "") catch |x| {
            gpa.destroy(chat_config);
            return x;
        },
        .bos_token = null,
        .eos_token = turnEndToken(io, dir),
        .add_bos_token = false,
        .allocator = gpa,
        .renders_tool_turn = false,
    };
    defer if (owned) {
        chat_config.deinit();
        gpa.destroy(chat_config);
    };
    // No drafting head and no Neural Engine, whatever the pack ships: the reply is the plain decode.
    config.mtp_override = false;
    config.ane_override = false;
    config.applyTokenizer(tok, chat_config.eos_token);

    const e = try gpa.create(Engine);
    errdefer gpa.destroy(e);
    const model_dir = try gpa.dupe(u8, dir);
    errdefer gpa.free(model_dir);
    const registry = try ModelRegistry.init(gpa, io, null, 1, 0, null);
    errdefer registry.deinit();
    const entry = try registry.registerStub(std.fs.path.basename(model_dir), model_dir, null);
    try registry.setDefault(entry.id);
    // Whatever happens next, the entry owns these three if the load got as far as installing them.
    defer owned = entry.config == null;

    const l = server_mod.launch();
    l.configured_kv_quant = .dense;
    defer l.configured_kv_quant = null;
    const sch = scheduler.init(gpa, io, .{
        .registry = registry,
        .entry = entry,
        .config = config,
        .tok = tok,
        .chat_config = chat_config,
        .model_dir = model_dir,
        .no_drafter = true,
        .mtp_enabled = false,
        .load_vision = false,
        // The load's own warm-up leaves a marker in the user's cache directory and serves requests of its own while
        // idle; `warmUp` below runs its forwards alone.
        .warmup_eager = false,
        .launch_warmup_eager = false,
        .prefix_cache_capacity = l.prefix_cache_capacity,
        .prefix_cache_ram_enabled = l.prefix_cache_ram_enabled,
        .prefix_cache_mem_bytes = l.prefix_cache_mem_bytes,
        .prefix_cache_clamp = true,
        .prefix_cache_disk_bytes = 0,
        .ssm_checkpoint_stride = l.ssm_checkpoint_stride,
        .ssm_checkpoint_max = l.ssm_checkpoint_max,
        .tokenize_cache_entries = 0,
    }, max_concurrent) catch |x| {
        if (entry.error_name) |name| log.err("pico_ms: {s} not loaded: {s}\n", .{ model_dir, name });
        return if (entry.error_name) |name| loadError(name) else x;
    };
    errdefer scheduler.deinit(sch);
    l.global_scheduler = sch;
    errdefer l.global_scheduler = null;
    admit_mod.installSchedulerHooks(true);
    errdefer admit_mod.installSchedulerHooks(false);

    // The weights are bound lazily: forward once so they are resident and the decode kernels compiled before the
    // context is sized against what memory is left, and before the first request.
    var warm: requests.GenRequest = .{ .ctx = entry, .run = warmUp, .model = entry };
    try scheduler.runGeneration(sch, &warm);

    e.* = .{
        .io = io,
        .model_dir = model_dir,
        .registry = registry,
        .entry = entry,
        .sch = sch,
        .context = admission.table.pin_context(entry.config.?, false),
        .end_ids = entry.config.?.eosTokenSlice(),
    };
    e.reaper = try std.Thread.spawn(.{}, reaperLoop, .{e});
    return e;
}

/// On the inference thread: the two forwards of the server's eager warm-up (`load.zig`), without its marker file.
fn warmUp(ctx: *anyopaque) void {
    const entry: *LoadedModel = @ptrCast(@alignCast(ctx));
    const xfm = entry.transformer orelse return;
    xfm.warmup(0) catch |x| {
        var buf: [256]u8 = undefined;
        log.warn("pico_ms: warm-up failed ({s}: {s}); the first request loads the weights itself\n", .{ @errorName(x), mlx.takeError(&buf) orelse "" });
    };
}

/// The load's own refusals by name; anything else is `LoadFailed`, with the name in the log.
fn loadError(name: []const u8) anyerror {
    inline for (.{ error.InsufficientMemory, error.PluginDeclinedNoLegacy, error.OutOfMemory, error.FileNotFound }) |x| {
        if (std.mem.eql(u8, name, @errorName(x))) return x;
    }
    return error.LoadFailed;
}

export fn pico_ms_close(h: ?*anyopaque) void {
    const e: *Engine = @ptrCast(@alignCast(h orelse return));
    // Close waits for every request's final callback, this one's included: here it would wait forever.
    if (in_callback) {
        log.err("pico_ms_close called inside a callback: ignored, the handle stays open\n", .{});
        return;
    }
    // Without a thread of its own the model is still closed, on the caller's.
    onOwnStack(void, closeHandle, .{e}) orelse closeHandle(e);
}

fn closeHandle(e: *Engine) void {
    // First, so no call that begins from here on reads the engine, and a second close finds nothing to do.
    if (!letGo(e)) return;
    e.drain();
    if (e.reaper) |t| t.join();

    open_mutex.lock();
    defer open_mutex.unlock();
    admit_mod.installSchedulerHooks(false);
    server_mod.launch().global_scheduler = null;
    scheduler.deinit(e.sch);
    e.registry.deinit();
    e.live.deinit(gpa);
    e.done.deinit(gpa);
    gpa.free(e.model_dir);
    const replaced = e.replaced;
    gpa.destroy(e);
    open_engine = null;
    // The model's buffers are in MLX's pool now: give them back, and wire nothing.
    _ = mlx.mlx_clear_cache();
    var prev: usize = 0;
    _ = mlx.mlx_set_wired_limit(&prev, 0);
    restoreMemory(replaced);
}

// ── tokens

export fn pico_ms_tokenize(h: ?*anyopaque, text: ?[*]const u8, len: i32, out: ?[*]i32, cap: i32) i32 {
    if (len < 0 or (len > 0 and text == null)) return -1;
    const bytes: []const u8 = if (len > 0) text.?[0..@intCast(len)] else "";
    if (!std.unicode.utf8ValidateSlice(bytes)) return -1;
    const e = acquire(h) orelse return -1;
    defer e.leave();
    const ids = e.tok().encode(gpa, bytes) catch return -1;
    defer gpa.free(ids);
    if (ids.len > std.math.maxInt(i32)) return -1;
    if (out) |o| if (cap > 0) {
        const n = @min(ids.len, @as(usize, @intCast(cap)));
        for (o[0..n], ids[0..n]) |*dst, id| dst.* = @bitCast(id);
    };
    return @intCast(ids.len);
}

export fn pico_ms_detokenize(h: ?*anyopaque, tokens: ?[*]const i32, n: i32, out: ?[*]u8, cap: i32) i32 {
    if (n < 0 or (n > 0 and tokens == null)) return -1;
    const ids: []const u32 = if (n > 0) @ptrCast(tokens.?[0..@intCast(n)]) else &.{};
    for (ids) |id| if (id > std.math.maxInt(i32)) return -1;
    const e = acquire(h) orelse return -1;
    defer e.leave();
    const text = e.tok().decode(gpa, ids, false) catch return -1;
    defer gpa.free(text);
    if (text.len > std.math.maxInt(i32)) return -1;
    if (out) |o| if (cap > 0) {
        const m = @min(text.len, @as(usize, @intCast(cap - 1)));
        @memcpy(o[0..m], text[0..m]);
        o[m] = 0;
    };
    return @intCast(text.len);
}

// ── requests

/// The sampling arguments are those of `samplingOf`. `stop` holds the `stop_n` tokens the reply ends on, and on no
/// others; 0 of them runs it to its limit, and a negative `stop_n` ends it on the model's end tokens.
export fn pico_ms_submit(h: ?*anyopaque, id: u64, prompt: ?[*]const i32, n: i32, max_tokens: i32, temperature: f32, top_p: f32, top_k: i32, min_p: f32, repetition_penalty: f32, repetition_window: i32, presence_penalty: f32, presence_window: i32, frequency_penalty: f32, frequency_window: i32, seed: ?*const u64, stop: ?[*]const i32, stop_n: i32, cb: ?EventCb, ctx: ?*anyopaque) i32 {
    const callback = cb orelse return 1;
    if (in_callback) return 1;
    if (n <= 0 or prompt == null) return 1;
    const ids: []const u32 = @ptrCast(prompt.?[0..@intCast(n)]);
    for (ids) |t| if (t > std.math.maxInt(i32)) return 1;
    const e = acquire(h) orelse return 1;
    defer e.leave();
    const ends: []const u32 = if (stop_n < 0) e.end_ids else if (stop_n == 0) &.{} else @ptrCast((stop orelse return 1)[0..@intCast(stop_n)]);
    for (ends) |t| if (t > std.math.maxInt(i32)) return 1;
    // The reply needs room for one token at least.
    if (ids.len >= e.context) return 1;
    const room: u32 = e.context - @as(u32, @intCast(ids.len));
    const budget: u32 = if (max_tokens <= 0) room else @min(@as(u32, @intCast(max_tokens)), room);

    const r = e.newRequest(id, ends, callback, ctx) catch return 1;
    if (!e.track(r)) {
        destroy(r);
        return 1;
    }
    // What the server asks before it queues a prompt: whether its prefill and reply fit in memory now.
    var bill: abi.Bill = .{};
    if (!admission.table.admit(e.config(), .of(e.entry.id), .of(ids), budget, abi.kv_configured, false, 0, &bill)) {
        e.untrack(r);
        return 1;
    }
    const sampling = samplingOf(temperature, top_p, top_k, min_p, repetition_penalty, repetition_window, presence_penalty, presence_window, frequency_penalty, frequency_window, seed);
    const slot = scheduler.submitNow(e.sch, submission(e, r, ids, budget, sampling)) catch {
        // Refused: no event of it was passed on (the refused slot's own came on this thread), and none follows.
        e.untrack(r);
        return 1;
    };
    e.publish(r, slot);
    return 0;
}

const SamplingParams = @FieldType(scheduler.SubmitParams, "sampling");

/// The sampler's settings for a request, which it applies as mlx-lm does (`SamplingParams.mlx_lm`). A `temperature`
/// of 0 or less is greedy. Each other setting is off at a value that leaves the distribution as it is, and at one
/// outside its range: `top_p` outside (0, 1], a `top_k` of 0 or less, a `min_p` outside (0, 1], a
/// `repetition_penalty` of 0 or less, and a penalty that isn't finite. Each penalty reads the latest tokens of the
/// prompt and the reply, as many as its window, and is off with a window of 0 or less. `seed` points at the seed of a
/// sample that repeats, or is null. The flag holds for every draw because the library asks for no logprobs: a
/// request that did would take the sync sampler, which samples in the server's order.
fn samplingOf(temperature: f32, top_p: f32, top_k: i32, min_p: f32, repetition_penalty: f32, repetition_window: i32, presence_penalty: f32, presence_window: i32, frequency_penalty: f32, frequency_window: i32, seed: ?*const u64) SamplingParams {
    const greedy = !(temperature > 0);
    return .{
        .temperature = if (greedy) 0 else temperature,
        .top_p = if (top_p > 0 and top_p <= 1) top_p else 1,
        .top_k = if (top_k > 0) @intCast(top_k) else 0,
        .min_p = if (min_p > 0 and min_p <= 1) min_p else null,
        .repeat_penalty = if (repetition_penalty > 0 and std.math.isFinite(repetition_penalty) and repetition_window > 0) repetition_penalty else 1,
        .presence_penalty = if (std.math.isFinite(presence_penalty) and presence_window > 0) presence_penalty else 0,
        .frequency_penalty = if (std.math.isFinite(frequency_penalty) and frequency_window > 0) frequency_penalty else 0,
        .seed = if (seed) |s| s.* else null,
        .mlx_lm = true,
        .repetition_window = @intCast(@max(repetition_window, 0)),
        .presence_window = @intCast(@max(presence_window, 0)),
        .frequency_window = @intCast(@max(frequency_window, 0)),
    };
}

/// What the scheduler is asked for one request.
fn submission(e: *Engine, r: *Request, ids: []const u32, budget: u32, sampling: SamplingParams) scheduler.SubmitParams {
    return .{
        .model = e.entry,
        .prompt_ids = ids,
        .sink = .{ .ctx = r, .event = onEvent },
        .sampling = sampling,
        .eos_token_ids = r.end_ids,
        .max_tokens = budget,
        // The host's stop set and max_tokens are the only ends of a reply, as on the host's own engine.
        .stop_on_padding = false,
        .stop_on_repetition = false,
    };
}

/// Caller holds `mu`, so the request is live and its slot (when the scheduler has one) is not yet handed back. The
/// flag alone: `Slot.cancel` also takes the slot's lock, which the inference thread holds around a final event.
fn cancelLocked(r: *Request) void {
    r.cancel_wanted = true;
    if (r.slot) |s| s.cancelled.store(true, .release);
}

export fn pico_ms_cancel(h: ?*anyopaque, id: u64) void {
    // Once close has begun there is nothing left to cancel: it cancels every request itself.
    const e = acquire(h) orelse return;
    defer e.leave();
    e.mu.lockUncancelable(e.io);
    defer e.mu.unlock(e.io);
    if (e.findLive(id)) |r| cancelLocked(r);
}

// ── memory

export fn pico_ms_model_memory(h: ?*anyopaque, out: ?*[3]i64) i32 {
    if (h == null) return -1;
    return lib.pico_ms_memory(out);
}

fn dropPrefixCache(ctx: *anyopaque) void {
    const e: *Engine = @ptrCast(@alignCast(ctx));
    if (e.entry.prefix_cache) |hc| hc.invalidateAll("pico_ms_trim");
    publishHotCacheResidency(e.sch);
}

fn heldBytes() u64 {
    var active: usize = 0;
    var cache: usize = 0;
    _ = mlx.mlx_get_active_memory(&active);
    _ = mlx.mlx_get_cache_memory(&cache);
    return active + cache;
}

/// Drops the kept prompt prefixes (on the inference thread, between two passes) and MLX's buffer pool. -1 inside a
/// callback.
export fn pico_ms_trim(h: ?*anyopaque, want_bytes: i64) i64 {
    if (h == null) return 0;
    // The trim runs on the inference thread, which is running this callback.
    if (in_callback) return -1;
    if (want_bytes <= 0) return 0;
    const e = acquire(h) orelse return 0;
    defer e.leave();
    const before = heldBytes();
    // The scheduler clears MLX's pool itself once the job has run.
    var job: requests.GenRequest = .{ .ctx = e, .run = dropPrefixCache, .model = e.entry };
    scheduler.runGeneration(e.sch, &job) catch {};
    _ = mlx.mlx_clear_cache();
    return @intCast(before -| heldBytes());
}

// ── tests (`zig build pico-test`; `PICO_MS_TEST_MODEL=<dir>` adds the ones that need a model)

const testing = std.testing;
const env = @import("env.zig");
const memory_ceiling = @import("host/registry/memory_ceiling.zig");

fn ignoreEvent(_: ?*anyopaque, _: ?[*]const i32, _: i32, _: i32, _: ?*const [6]i64) callconv(.c) void {}

test "pico_ms: calls without a model or a handle refuse, and say so" {
    try testing.expectEqual(@as(i32, 5), lib.pico_ms_abi_version());
    try testing.expectEqual(@as(i32, 0), pico_ms_can_serve(null));
    try testing.expectEqual(@as(i32, 0), pico_ms_can_serve("relative/dir"));
    try testing.expectEqual(@as(i32, 0), pico_ms_can_serve("/"));
    try testing.expectEqual(@as(i64, -1), pico_ms_load_bytes("/"));
    try testing.expectEqual(@as(i64, -1), pico_ms_min_memory_limit("/"));
    try testing.expectEqual(@as(i64, -1), pico_ms_min_memory_limit(null));
    var err: [128]u8 = @splat(0xaa);
    try testing.expect(pico_ms_open("relative/dir", 0, &err, err.len) == null);
    try testing.expectEqualStrings("the model directory must be an absolute path", std.mem.sliceTo(&err, 0));
    try testing.expect(pico_ms_open("/", 0, &err, err.len) == null);
    try testing.expect(std.mem.sliceTo(&err, 0).len > 0);
    // A message that does not fit is cut, and still ends in NUL.
    var small: [4]u8 = @splat(0xaa);
    try testing.expect(pico_ms_open("relative", 0, &small, small.len) == null);
    try testing.expectEqualStrings("the", std.mem.sliceTo(&small, 0));
    pico_ms_close(null);
    pico_ms_cancel(null, 1);
    var ids: [4]i32 = undefined;
    try testing.expectEqual(@as(i32, -1), pico_ms_tokenize(null, "a", 1, &ids, ids.len));
    try testing.expectEqual(@as(i32, -1), pico_ms_detokenize(null, &ids, 1, null, 0));
    try testing.expectEqual(@as(i32, 1), pico_ms_submit(null, 1, &ids, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, null, null, -1, ignoreEvent, null));
    var mem: [3]i64 = undefined;
    try testing.expectEqual(@as(i32, -1), pico_ms_model_memory(null, &mem));
    try testing.expectEqual(@as(i64, 0), pico_ms_trim(null, 1));
}

/// The ceiling the engine's plans read, whether it is a host's grant, and MLX's memory limit: what `limitMemory`
/// changes.
fn memoryLimits() struct { ceiling: ?u64, host_grant: bool, mlx_limit: usize } {
    var mlx_limit: usize = 0;
    _ = mlx.mlx_get_memory_limit(&mlx_limit);
    const overrides = system.memoryOverrides();
    return .{ .ceiling = overrides.static_ceiling, .host_grant = overrides.host_grant, .mlx_limit = mlx_limit };
}

test "pico_ms: a host's limit plans the context to all of it; a forced ceiling keeps the OS reserve" {
    const GiB: u64 = 1 << 30;
    const overrides = system.memoryOverrides();
    const saved = overrides.*;
    defer overrides.* = saved;
    system.osReserveOverride().* = 8 * GiB;
    defer system.osReserveOverride().* = null;
    overrides.* = .{ .device_working_set = 112 * GiB, .static_ceiling = 40 * GiB };
    try testing.expectEqual(32 * GiB, memory_ceiling.contextCeiling());
    overrides.static_ceiling = null;
    const replaced = limitMemory(40 * GiB);
    defer restoreMemory(replaced);
    try testing.expectEqual(40 * GiB, memory_ceiling.contextCeiling());
}

test "pico_ms: an open that fails puts the memory limits back" {
    const before = memoryLimits();
    var err: [128]u8 = @splat(0);
    // "/" is an absolute path, so the limit is set before the load finds no model there.
    try testing.expect(pico_ms_open("/", 1 << 30, &err, err.len) == null);
    try testing.expectEqual(before, memoryLimits());
}

/// An engine with no model behind it: no scheduler, no reaper, for the request bookkeeping alone.
fn ledgerEngine(alloc: std.mem.Allocator) Engine {
    return .{ .io = theIo(), .model_dir = &.{}, .registry = undefined, .entry = undefined, .sch = undefined, .context = 0, .end_ids = &.{}, .alloc = alloc };
}

/// Request 1 finishes on the inference thread and the reaper hands its slot back, all before the thread that submitted
/// it gets back from the scheduler; request 2 is submitted meanwhile; then request 1's submitter publishes its slot.
fn finishBeforePublish(alloc: std.mem.Allocator) !void {
    var e = ledgerEngine(alloc);
    defer e.live.deinit(gpa);
    defer e.done.deinit(gpa);
    // Open, so `pico_ms_cancel` reaches the engine.
    adopt(&e);
    defer _ = letGo(&e);
    var slot1: Slot = undefined;
    slot1.cancelled = .init(false);

    const r1 = try e.newRequest(1, &.{}, ignoreEvent, null);
    try testing.expect(e.track(r1));
    e.retire(r1, &slot1);
    e.reaped(e.takeDone().?);
    const r2 = try e.newRequest(2, &.{}, ignoreEvent, null);
    try testing.expect(e.track(r2));
    e.publish(r1, &slot1);

    try testing.expect(r2.slot == null);
    pico_ms_cancel(&e, 2);
    try testing.expect(!slot1.cancelled.load(.acquire));
    try testing.expect(r2.cancel_wanted);
    e.untrack(r2);
    try testing.expectEqual(@as(usize, 0), e.live.items.len);
}

test "pico_ms: a request ends only on its stop set or at its limit: the scheduler's own stops are off" {
    var e = ledgerEngine(testing.allocator);
    const ends = [_]u32{ 7, 9 };
    const r = try e.newRequest(1, &ends, ignoreEvent, null);
    defer destroy(r);
    const prompt = [_]u32{ 1, 2, 3 };
    const p = submission(&e, r, &prompt, 64, samplingOf(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, null));
    try testing.expectEqualSlices(u32, &ends, p.eos_token_ids);
    try testing.expectEqual(@as(u32, 64), p.max_tokens);
    try testing.expect(!p.stop_on_padding);
    try testing.expect(!p.stop_on_repetition);
    // The server's own requests keep both.
    const server: scheduler.SubmitParams = .{ .model = undefined, .prompt_ids = &prompt, .sampling = .{}, .eos_token_ids = &ends, .max_tokens = 64 };
    try testing.expect(server.stop_on_padding and server.stop_on_repetition);
}

test "pico_ms: a request that finishes before its submitter publishes is never taken for the next one" {
    // An allocator that hands a freed request's memory to the next request, as malloc may.
    var buf: [4096]u8 align(64) = undefined;
    var fba: std.heap.FixedBufferAllocator = .init(&buf);
    try finishBeforePublish(fba.allocator());
    // And each request is freed exactly once (the test allocator reports a leak or a double free).
    try finishBeforePublish(testing.allocator);
}

test "pico_ms: a submission refused while close waits does not leave close waiting" {
    var e = ledgerEngine(gpa);
    defer e.live.deinit(gpa);
    // Tracked, then refused by admission or the scheduler while close is already waiting for it.
    const r = try e.newRequest(1, &.{}, ignoreEvent, null);
    try testing.expect(e.track(r));
    var drained: std.atomic.Value(bool) = .init(false);
    const Close = struct {
        fn run(eng: *Engine, flag: *std.atomic.Value(bool)) void {
            eng.drain();
            flag.store(true, .release);
        }
    };
    const t = try std.Thread.spawn(.{}, Close.run, .{ &e, &drained });
    std.Io.sleep(theIo(), .fromMilliseconds(200), .awake) catch {};
    try testing.expect(!drained.load(.acquire));
    e.untrack(r);
    var waited_ms: u32 = 0;
    while (!drained.load(.acquire)) : (waited_ms += 10) {
        if (waited_ms >= 5_000) {
            t.detach();
            return error.Deadlocked;
        }
        std.Io.sleep(theIo(), .fromMilliseconds(10), .awake) catch {};
    }
    t.join();
    try testing.expect(e.stop);
}

/// Starts `e.drain` (what `pico_ms_close` does first) on a thread of its own.
const Drain = struct {
    e: *Engine,
    done: std.atomic.Value(bool) = .init(false),
    thread: std.Thread = undefined,

    fn start(d: *Drain) !void {
        d.thread = try std.Thread.spawn(.{}, run, .{d});
        // Long enough to be waiting, with the engine's lock released.
        std.Io.sleep(theIo(), .fromMilliseconds(200), .awake) catch {};
    }

    fn run(d: *Drain) void {
        d.e.drain();
        d.done.store(true, .release);
    }

    /// Joined once drained within 5 s; else left to its wait.
    fn finish(d: *Drain) !void {
        var waited_ms: u32 = 0;
        while (!d.done.load(.acquire)) : (waited_ms += 10) {
            if (waited_ms >= 5_000) {
                d.thread.detach();
                return error.Deadlocked;
            }
            std.Io.sleep(theIo(), .fromMilliseconds(10), .awake) catch {};
        }
        d.thread.join();
    }
};

test "pico_ms: close does not finish while a submitter whose request already finished has yet to return" {
    var e = ledgerEngine(gpa);
    defer e.live.deinit(gpa);
    defer e.done.deinit(gpa);
    var slot: Slot = undefined;
    slot.cancelled = .init(false);
    const r = try e.newRequest(1, &.{}, ignoreEvent, null);
    try testing.expect(e.track(r));
    var d: Drain = .{ .e = &e };
    try d.start();
    // The accepted request is cancelled, finishes and is reaped, all before its submitter reaches `publish`.
    e.retire(r, &slot);
    e.reaped(e.takeDone().?);
    std.Io.sleep(theIo(), .fromMilliseconds(200), .awake) catch {};
    // Close would free the engine here, under the submitter about to lock it.
    const early = d.done.load(.acquire);
    e.publish(r, &slot);
    try d.finish();
    try testing.expect(!early);
}

test "pico_ms: once close has begun, a new submission, tokenize, detokenize and trim are refused" {
    var e = ledgerEngine(gpa);
    defer e.live.deinit(gpa);
    // Open, so each call gets past the handle to the engine's own check.
    adopt(&e);
    defer _ = letGo(&e);
    const r1 = try e.newRequest(1, &.{}, ignoreEvent, null);
    try testing.expect(e.track(r1));
    var d: Drain = .{ .e = &e };
    try d.start();
    // Close is waiting for request 1, with the engine's lock released.
    const r2 = try e.newRequest(2, &.{}, ignoreEvent, null);
    const accepted = e.track(r2);
    if (accepted) e.untrack(r2) else destroy(r2);
    var ids: [4]i32 = undefined;
    // The tokenizer and the scheduler belong to an engine close is about to free: none is touched.
    const tokenized = if (!accepted) pico_ms_tokenize(&e, "a", 1, &ids, ids.len) else -1;
    const detokenized = if (!accepted) pico_ms_detokenize(&e, &ids, 1, null, 0) else -1;
    const trimmed = if (!accepted) pico_ms_trim(&e, 1) else 0;
    e.untrack(r1);
    try d.finish();
    try testing.expect(!accepted);
    try testing.expectEqual(@as(i32, -1), tokenized);
    try testing.expectEqual(@as(i32, -1), detokenized);
    try testing.expectEqual(@as(i64, 0), trimmed);
}

/// Every call that reads the engine, on a handle its close has let go of, from a thread of its own.
const StaleCalls = struct {
    e: *Engine,
    submitted: i32 = 0,
    tokenized: i32 = 0,
    detokenized: i32 = 0,
    trimmed: i64 = -2,
    done: std.atomic.Value(bool) = .init(false),

    fn run(c: *StaleCalls) void {
        const prompt = [_]i32{ 1, 2, 3 };
        c.submitted = pico_ms_submit(c.e, 1, &prompt, prompt.len, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, null, null, -1, ignoreEvent, null);
        var ids: [4]i32 = undefined;
        c.tokenized = pico_ms_tokenize(c.e, "a", 1, &ids, ids.len);
        c.detokenized = pico_ms_detokenize(c.e, &prompt, prompt.len, null, 0);
        c.trimmed = pico_ms_trim(c.e, 1);
        pico_ms_cancel(c.e, 1);
        c.done.store(true, .release);
    }
};

test "pico_ms: a call on a handle its close has let go of reads nothing of the engine, and a second close does nothing" {
    var e = ledgerEngine(gpa);
    defer e.live.deinit(gpa);
    // What a drained engine says, with room for the prompt: a call that read it would go on to its lock.
    e.context = 4096;
    e.closing = true;
    adopt(&e);
    // What close does first; a second close finds the handle gone.
    try testing.expect(letGo(&e));
    try testing.expect(!letGo(&e));
    // In place of an engine already freed, its lock is held: a call that took it would wait.
    e.mu.lockUncancelable(e.io);
    var c: StaleCalls = .{ .e = &e };
    const t = try std.Thread.spawn(.{}, StaleCalls.run, .{&c});
    var waited_ms: u32 = 0;
    while (!c.done.load(.acquire) and waited_ms < 2_000) : (waited_ms += 10) {
        std.Io.sleep(theIo(), .fromMilliseconds(10), .awake) catch {};
    }
    const returned = c.done.load(.acquire);
    e.mu.unlock(e.io);
    t.join();
    try testing.expect(returned);
    try testing.expectEqual(@as(i32, 1), c.submitted);
    try testing.expectEqual(@as(i32, -1), c.tokenized);
    try testing.expectEqual(@as(i32, -1), c.detokenized);
    try testing.expectEqual(@as(i64, 0), c.trimmed);
}

test "pico_ms: a live id is refused, and a closing engine takes no request" {
    var e = ledgerEngine(gpa);
    defer e.live.deinit(gpa);
    const r1 = try e.newRequest(7, &.{}, ignoreEvent, null);
    try testing.expect(e.track(r1));
    const dup = try e.newRequest(7, &.{}, ignoreEvent, null);
    try testing.expect(!e.track(dup));
    destroy(dup);
    e.untrack(r1);
    // Its id is free again once it has left.
    const again = try e.newRequest(7, &.{}, ignoreEvent, null);
    try testing.expect(e.track(again));
    e.untrack(again);
    e.closing = true;
    const late = try e.newRequest(8, &.{}, ignoreEvent, null);
    try testing.expect(!e.track(late));
    destroy(late);
}

/// An engine whose scheduler runs with no model, as a headless server boots: its inference thread idles and runs
/// jobs, and the reaper runs. Nothing it holds needs the GPU.
const Bare = struct {
    e: *Engine,
    stub: gen_mod.StubCpuState,

    fn open() !Bare {
        lib.ensureInit();
        const io = theIo();
        var stub = try gen_mod.buildStubCpuState(gpa, .image);
        errdefer gen_mod.freeStubCpuState(gpa, &stub);
        const registry = try ModelRegistry.init(gpa, io, null, 1, 0, null);
        errdefer registry.deinit();
        const entry = try registry.registerStub("bare", "/nonexistent/pico-ms-bare", null);
        const sch = try scheduler.init(gpa, io, .{
            .registry = registry,
            .entry = entry,
            .config = stub.config,
            .tok = stub.tok,
            .chat_config = stub.chat_config,
            .model_dir = "",
            .no_initial_load = true,
            .warmup_eager = false,
            .launch_warmup_eager = false,
        }, 1);
        errdefer scheduler.deinit(sch);
        const e = try gpa.create(Engine);
        e.* = .{ .io = io, .model_dir = &.{}, .registry = registry, .entry = entry, .sch = sch, .context = 4096, .end_ids = &.{} };
        e.reaper = try std.Thread.spawn(.{}, reaperLoop, .{e});
        return .{ .e = e, .stub = stub };
    }

    fn close(b: *Bare) void {
        const e = b.e;
        e.mu.lockUncancelable(e.io);
        e.stop = true;
        e.cond.broadcast(e.io);
        e.mu.unlock(e.io);
        e.reaper.?.join();
        scheduler.deinit(e.sch);
        e.registry.deinit();
        gen_mod.freeStubCpuState(gpa, &b.stub);
        e.live.deinit(gpa);
        e.done.deinit(gpa);
        gpa.destroy(e);
    }
};

/// Runs `run(ctx)` on `e`'s inference thread, where callbacks run, and waits for it at most 10 s.
fn onInferenceThread(e: *Engine, run: *const fn (*anyopaque) void, ctx: *anyopaque) !void {
    const Job = struct {
        job: requests.GenRequest,
        sch: *Scheduler,
        finished: std.atomic.Value(bool) = .init(false),
        fn post(j: *@This()) void {
            scheduler.runGeneration(j.sch, &j.job) catch {};
            j.finished.store(true, .release);
        }
    };
    // On a timeout the stuck threads still hold it: it is left to them.
    const j = try gpa.create(Job);
    j.* = .{ .job = .{ .ctx = ctx, .run = run, .model = e.entry }, .sch = e.sch };
    const t = try std.Thread.spawn(.{}, Job.post, .{j});
    var waited_ms: u32 = 0;
    while (!j.finished.load(.acquire)) : (waited_ms += 10) {
        if (waited_ms >= 10_000) {
            t.detach();
            return error.Deadlocked;
        }
        std.Io.sleep(theIo(), .fromMilliseconds(10), .awake) catch {};
    }
    t.join();
    gpa.destroy(j);
}

/// A caller's callback that calls back into the library.
const Reentry = struct {
    e: *Engine,
    call: enum { close, trim, submit_open },
    trimmed: i64 = 0,
    submitted: i32 = 0,
    opened: ?*anyopaque = null,
    err: [128]u8 = @splat(0),
    returned: bool = false,

    fn cb(ctx: ?*anyopaque, _: ?[*]const i32, _: i32, _: i32, _: ?*const [6]i64) callconv(.c) void {
        const p: *Reentry = @ptrCast(@alignCast(ctx.?));
        switch (p.call) {
            .close => pico_ms_close(p.e),
            .trim => p.trimmed = pico_ms_trim(p.e, 1 << 30),
            .submit_open => {
                const prompt = [_]i32{ 1, 2, 3 };
                p.submitted = pico_ms_submit(p.e, 99, &prompt, prompt.len, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, null, null, -1, ignoreEvent, null);
                p.opened = pico_ms_open("/nonexistent/pico-ms", 0, &p.err, p.err.len);
            },
        }
        p.returned = true;
    }
};

/// One batch for the request at `ctx`, delivered as the scheduler delivers it.
fn deliverBatch(ctx: *anyopaque) void {
    const one = [_]u32{42};
    const ev: abi.Event = .{ .kind = .tokens, .tokens = abi.span(u32, &one) };
    _ = onEvent(ctx, 0, &ev);
}

fn reenter(call: @FieldType(Reentry, "call")) !Reentry {
    var bare = try Bare.open();
    const e = bare.e;
    var p: Reentry = .{ .e = e, .call = call };
    const r = try e.newRequest(1, &.{}, Reentry.cb, &p);
    try testing.expect(e.track(r));
    // A deadlock leaves the engine to its stuck threads.
    try onInferenceThread(e, deliverBatch, r);
    try testing.expect(p.returned);
    // The engine is still open and still has its request.
    try testing.expect(e.findLive(1) == r);
    e.untrack(r);
    bare.close();
    return p;
}

test "pico_ms: closing the handle from inside a callback returns at once and leaves it open" {
    _ = try reenter(.close);
}

test "pico_ms: trimming from inside a callback is refused at once" {
    const p = try reenter(.trim);
    try testing.expectEqual(@as(i64, -1), p.trimmed);
}

test "pico_ms: submitting or opening from inside a callback is refused" {
    const p = try reenter(.submit_open);
    try testing.expectEqual(@as(i32, 1), p.submitted);
    try testing.expect(p.opened == null);
    try testing.expectEqualStrings("not inside a callback: call pico_ms_open after it returns", std.mem.sliceTo(&p.err, 0));
}

// ── with a model (`PICO_MS_TEST_MODEL`)

/// What one request delivered, filled from the inference thread.
const Seen = struct {
    tokens: std.atomic.Value(i64) = .init(0),
    batches: std.atomic.Value(u32) = .init(0),
    finals: std.atomic.Value(u32) = .init(0),
    late: std.atomic.Value(u32) = .init(0),
    status: std.atomic.Value(i32) = .init(-99),
    usage: [6]i64 = @splat(0),
    /// The first token of the reply, -1 before it.
    first: std.atomic.Value(i64) = .init(-1),
    /// A hash of the reply's tokens in order, to tell two replies apart.
    digest: std.atomic.Value(u64) = .init(0xcbf29ce484222325),

    fn cb(ctx: ?*anyopaque, tokens: ?[*]const i32, n: i32, status: i32, usage: ?*const [6]i64) callconv(.c) void {
        const s: *Seen = @ptrCast(@alignCast(ctx.?));
        if (s.finals.load(.acquire) > 0) _ = s.late.fetchAdd(1, .acq_rel);
        if (status == -1) {
            std.debug.assert(tokens != null and n > 0 and usage == null);
            _ = s.first.cmpxchgStrong(-1, tokens.?[0], .acq_rel, .acquire);
            _ = s.tokens.fetchAdd(n, .acq_rel);
            // One request's batches come in order, from one thread.
            var digest = s.digest.load(.acquire);
            for (tokens.?[0..@intCast(n)]) |t| digest = (digest ^ @as(u32, @bitCast(t))) *% 0x100000001b3;
            s.digest.store(digest, .release);
            _ = s.batches.fetchAdd(1, .acq_rel);
            return;
        }
        s.usage = usage.?.*;
        s.status.store(status, .release);
        _ = s.finals.fetchAdd(1, .acq_rel);
    }

    fn wait(s: *Seen, what: enum { batch, final }) !void {
        var ms: u32 = 0;
        while (ms < 120_000) : (ms += 2) {
            switch (what) {
                .batch => if (s.batches.load(.acquire) > 0 or s.finals.load(.acquire) > 0) return,
                .final => if (s.finals.load(.acquire) > 0) return,
            }
            std.Io.sleep(theIo(), .fromMilliseconds(2), .awake) catch {};
        }
        return error.Timeout;
    }
};

fn openTestModel(memory_limit: i64) !?*anyopaque {
    const dir = env.get(.PICO_MS_TEST_MODEL) orelse return null;
    var err: [256]u8 = @splat(0);
    const h = pico_ms_open(dir, memory_limit, &err, err.len) orelse {
        std.debug.print("pico_ms_open({s}): {s}\n", .{ dir, std.mem.sliceTo(&err, 0) });
        return error.OpenFailed;
    };
    return h;
}

fn promptOf(h: *anyopaque, text: []const u8, out: []i32) []const i32 {
    const n = pico_ms_tokenize(h, text.ptr, @intCast(text.len), out.ptr, @intCast(out.len));
    return out[0..@intCast(n)];
}

test "pico_ms: with a model: refusals get no callback; generation, a live id, cancel and close behave" {
    const h = try openTestModel(0) orelse return error.SkipZigTest;
    const e: *Engine = @ptrCast(@alignCast(h));
    var buf: [64]i32 = undefined;
    const prompt = promptOf(h, "The capital of France is", &buf);

    // Refused: a prompt that leaves the reply no room, an empty one. No callback, ever.
    var refused: Seen = .{};
    const long = try gpa.alloc(i32, e.context);
    defer gpa.free(long);
    @memset(long, prompt[0]);
    try testing.expectEqual(@as(i32, 1), pico_ms_submit(h, 1, long.ptr, @intCast(long.len), 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, null, null, -1, Seen.cb, &refused));
    try testing.expectEqual(@as(i32, 1), pico_ms_submit(h, 1, prompt.ptr, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, null, null, -1, Seen.cb, &refused));

    // Runs to max_tokens.
    var a: Seen = .{};
    try testing.expectEqual(@as(i32, 0), pico_ms_submit(h, 1, prompt.ptr, @intCast(prompt.len), 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, null, null, -1, Seen.cb, &a));
    try a.wait(.final);
    try testing.expectEqual(@as(i32, 3), a.status.load(.acquire));
    try testing.expectEqual(@as(i64, 8), a.tokens.load(.acquire));
    try testing.expectEqual(@as(i64, 8), a.usage[2]);
    try testing.expectEqual(@as(i64, @intCast(prompt.len)), a.usage[0] + a.usage[1]);

    // A live id is refused; once cancelled, its final callback still comes, and the id is free again.
    var b: Seen = .{};
    var dup: Seen = .{};
    try testing.expectEqual(@as(i32, 0), pico_ms_submit(h, 2, prompt.ptr, @intCast(prompt.len), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, null, null, -1, Seen.cb, &b));
    try b.wait(.batch);
    try testing.expectEqual(@as(i32, 1), pico_ms_submit(h, 2, prompt.ptr, @intCast(prompt.len), 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, null, null, -1, Seen.cb, &dup));
    pico_ms_cancel(h, 2);
    try b.wait(.final);
    try testing.expectEqual(@as(i32, 1), b.status.load(.acquire));
    try testing.expectEqual(b.tokens.load(.acquire), b.usage[2]);

    // Close with a request running: it is cancelled and has its final callback before close returns.
    var c: Seen = .{};
    try testing.expectEqual(@as(i32, 0), pico_ms_submit(h, 2, prompt.ptr, @intCast(prompt.len), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, null, null, -1, Seen.cb, &c));
    try c.wait(.batch);
    pico_ms_close(h);
    try testing.expectEqual(@as(u32, 1), c.finals.load(.acquire));
    try testing.expectEqual(@as(i32, 1), c.status.load(.acquire));

    for ([_]*Seen{ &refused, &dup }) |s| try testing.expectEqual(@as(u32, 0), s.finals.load(.acquire) + s.batches.load(.acquire));
    for ([_]*Seen{ &a, &b, &c }) |s| try testing.expectEqual(@as(u32, 0), s.late.load(.acquire));
}

test "pico_ms: with a model: a reply ends on the tokens its request names, and on no others" {
    const h = try openTestModel(0) orelse return error.SkipZigTest;
    defer pico_ms_close(h);
    var buf: [64]i32 = undefined;
    // Written out in Qwen's chat format, so a Qwen model ends its short answer; any model can read it as text.
    const prompt = promptOf(h, "<|im_start|>user\nThe capital of France, in one word?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", &buf);
    const len: i32 = @intCast(prompt.len);

    // A count of stop tokens with none behind it is refused, without a callback.
    var refused: Seen = .{};
    try testing.expectEqual(@as(i32, 1), pico_ms_submit(h, 1, prompt.ptr, len, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, null, null, 1, Seen.cb, &refused));
    try testing.expectEqual(@as(u32, 0), refused.finals.load(.acquire));

    // Without a set, the reply ends on one of the model's end tokens.
    var natural: Seen = .{};
    try testing.expectEqual(@as(i32, 0), pico_ms_submit(h, 1, prompt.ptr, len, 256, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, null, null, -1, Seen.cb, &natural));
    try natural.wait(.final);
    const first = natural.first.load(.acquire);
    try testing.expect(first >= 0);

    // A set holding the first token the model writes ends the reply on it, before any token.
    var stopped: Seen = .{};
    const stop = [_]i32{@intCast(first)};
    try testing.expectEqual(@as(i32, 0), pico_ms_submit(h, 2, prompt.ptr, len, 256, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, null, &stop, 1, Seen.cb, &stopped));
    try stopped.wait(.final);
    try testing.expectEqual(@as(i32, 0), stopped.status.load(.acquire));
    try testing.expectEqual(@as(i64, 0), stopped.tokens.load(.acquire));
    try testing.expectEqual(first, stopped.usage[5]);

    // An empty set runs past the model's end token, to the limit.
    try testing.expectEqual(@as(i32, 0), natural.status.load(.acquire));
    const ended = natural.tokens.load(.acquire);
    var unstopped: Seen = .{};
    const none = [_]i32{};
    try testing.expectEqual(@as(i32, 0), pico_ms_submit(h, 3, prompt.ptr, len, @intCast(ended + 2), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, null, &none, 0, Seen.cb, &unstopped));
    try unstopped.wait(.final);
    try testing.expectEqual(@as(i32, 3), unstopped.status.load(.acquire));
    try testing.expectEqual(ended + 2, unstopped.tokens.load(.acquire));
}

test "pico_ms: a request's sampling settings reach the sampler, and a setting out of range is off" {
    const seed: u64 = 7;
    const on = samplingOf(0.8, 0.9, 40, 0.05, 1.1, 20, 0.5, 30, -0.5, 40, &seed);
    try testing.expectEqual(@as(f32, 0.8), on.temperature);
    try testing.expectEqual(@as(f32, 0.9), on.top_p);
    try testing.expectEqual(@as(u32, 40), on.top_k);
    try testing.expectEqual(@as(?f32, 0.05), on.min_p);
    try testing.expectEqual(@as(f32, 1.1), on.repeat_penalty);
    try testing.expectEqual(@as(f32, 0.5), on.presence_penalty);
    try testing.expectEqual(@as(f32, -0.5), on.frequency_penalty);
    try testing.expectEqual(@as(?u64, 7), on.seed);
    try testing.expect(on.mlx_lm);
    try testing.expectEqual(@as(u32, 20), on.repetition_window);
    try testing.expectEqual(@as(u32, 30), on.presence_window);
    try testing.expectEqual(@as(u32, 40), on.frequency_window);

    const nan = std.math.nan(f32);
    for ([_]SamplingParams{
        samplingOf(-1, -1, 0, 0, 0, 0, 0, 0, 0, 0, null),
        samplingOf(0, 2, -3, 1.5, nan, 20, nan, 20, std.math.inf(f32), 20, null),
        samplingOf(0, 1, 0, 0, 1.1, 0, 0.5, -1, -0.5, 0, null),
    }) |off| {
        try testing.expectEqual(@as(f32, 0), off.temperature);
        try testing.expectEqual(@as(f32, 1), off.top_p);
        try testing.expectEqual(@as(u32, 0), off.top_k);
        try testing.expectEqual(@as(?f32, null), off.min_p);
        try testing.expectEqual(@as(f32, 1), off.repeat_penalty);
        try testing.expectEqual(@as(f32, 0), off.presence_penalty);
        try testing.expectEqual(@as(f32, 0), off.frequency_penalty);
        try testing.expectEqual(@as(?u64, null), off.seed);
    }
}

/// The row `out` holds after an eval, `[1, n]` floats.
fn rowOf(out: mlx.mlx_array, n: usize) ![]const f32 {
    try mlx.check(mlx.mlx_array_eval(out));
    return (mlx.mlx_array_data_float32(out) orelse return error.MlxArrayDataNull)[0..n];
}

test "pico_ms: mlx-lm's filters keep top-p, min-p and top-k on the log-softmax, and the temperature comes after" {
    const filters = @import("engines/mlx/sampling/filters.zig");
    const s = mlx.gpuStream();
    const probs = [_]f32{ 0.5, 0.2, 0.15, 0.1, 0.05 };
    var data: [5]f32 = undefined;
    for (&data, probs) |*d, p| d.* = @log(p);
    const logits = mlx.mlx_array_new_data(&data, &[_]c_int{ 1, 5 }, 2, .float32);
    defer _ = mlx.mlx_array_free(logits);
    const inf = std.math.inf(f32);
    // At temperature 2 the server's order keeps more of each: the tempered distribution is flatter. top-p 0.6 keeps
    // three there, min-p 0.25 all five.
    const cases = [_]struct { sampling: SamplingParams, kept: [5]bool }{
        .{ .sampling = .{ .temperature = 2, .top_p = 0.6, .mlx_lm = true }, .kept = .{ true, true, false, false, false } },
        .{ .sampling = .{ .temperature = 2, .min_p = 0.25, .mlx_lm = true }, .kept = .{ true, true, true, false, false } },
        .{ .sampling = .{ .temperature = 2, .top_k = 2, .mlx_lm = true }, .kept = .{ true, true, false, false, false } },
        .{ .sampling = .{ .temperature = 2, .top_p = 0.9, .top_k = 4, .min_p = 0.25, .mlx_lm = true }, .kept = .{ true, true, true, false, false } },
    };
    for (cases) |c| {
        var out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out);
        try filters.applyMlxLmFilters(&out, logits, c.sampling, s);
        for (try rowOf(out, 5), c.kept, probs) |got, kept, p| {
            if (kept) try testing.expectApproxEqAbs(@log(p) / 2, got, 1e-5) else try testing.expectEqual(-inf, got);
        }
    }
    // With no filter on, the logits scaled by the temperature.
    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    try filters.applyMlxLmFilters(&out, logits, .{ .temperature = 0.5, .mlx_lm = true }, s);
    for (try rowOf(out, 5), data) |got, x| try testing.expectApproxEqAbs(x * 2, got, 1e-5);
}

test "pico_ms: mlx-lm's penalties each read their window of the prompt and the reply, in turn" {
    const filters = @import("engines/mlx/sampling/filters.zig");
    const s = mlx.gpuStream();
    var data = [_]f32{ 2, 2, 2, 2, 2, -2, 2, 2 };
    const logits = mlx.mlx_array_new_data(&data, &[_]c_int{ 1, 8 }, 2, .float32);
    defer _ = mlx.mlx_array_free(logits);
    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    // Prompt then reply: 1 2 3 | 3 4. Repetition reads 3 4, presence 3 3 4, frequency all five.
    try filters.applyWindowedPenalties(&out, logits, &.{ 1, 2, 3 }, &.{ 3, 4 }, .{
        .repeat_penalty = 2,
        .presence_penalty = 0.5,
        .frequency_penalty = 0.25,
        .mlx_lm = true,
        .repetition_window = 2,
        .presence_window = 3,
        .frequency_window = 5,
    }, s);
    try testing.expectEqualSlices(f32, &.{ 2, 1.75, 1.75, 0, 0.25, -2, 2, 2 }, try rowOf(out, 8));
}

test "pico_ms: under mlx-lm's penalties the first draw reads the prompt" {
    const pipeline = @import("engines/mlx/generate/pipeline.zig");
    const evalLazyToken = @import("engines/mlx/sampling/params.zig").evalLazyToken;
    const s = mlx.gpuStream();
    var data = [_]f32{ 1, 2, 0, 3 };
    const logits = mlx.mlx_array_new_data(&data, &[_]c_int{ 1, 1, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(logits);
    const prompt = [_]u32{ 0, 3 };
    const server: SamplingParams = .{ .temperature = 0, .repeat_penalty = 100 };
    try testing.expectEqual(@as(u32, 3), try evalLazyToken(pipeline.samplePenalized(logits, &prompt, &.{}, server, s)));
    var mlx_lm = server;
    mlx_lm.mlx_lm = true;
    mlx_lm.repetition_window = 1;
    try testing.expectEqual(@as(u32, 1), try evalLazyToken(pipeline.samplePenalized(logits, &prompt, &.{}, mlx_lm, s)));
}

test "pico_ms: with a model: a seeded sample repeats" {
    const h = try openTestModel(0) orelse return error.SkipZigTest;
    defer pico_ms_close(h);
    var buf: [64]i32 = undefined;
    const prompt = promptOf(h, "Once upon a time", &buf);
    const len: i32 = @intCast(prompt.len);
    const seed: u64 = 42;
    const none = [_]i32{};
    var runs: [2]Seen = .{ .{}, .{} };
    for (&runs, 1..) |*run, id| {
        // Sampled at temperature 1, to its limit, so both replies are as long.
        try testing.expectEqual(@as(i32, 0), pico_ms_submit(h, id, prompt.ptr, len, 24, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, &seed, &none, 0, Seen.cb, run));
        try run.wait(.final);
    }
    try testing.expectEqual(@as(i64, 24), runs[0].tokens.load(.acquire));
    try testing.expectEqual(runs[0].tokens.load(.acquire), runs[1].tokens.load(.acquire));
    try testing.expectEqual(runs[0].digest.load(.acquire), runs[1].digest.load(.acquire));
}

test "pico_ms: with a model: racing submitters each get exactly one final callback per accepted request" {
    const h = try openTestModel(0) orelse return error.SkipZigTest;
    defer pico_ms_close(h);
    var buf: [64]i32 = undefined;
    const prompt = promptOf(h, "The capital of France is", &buf);
    const per_thread = 32;
    const Submitter = struct {
        seen: [per_thread]Seen = @splat(.{}),
        accepted: [per_thread]bool = @splat(false),

        fn run(s: *@This(), handle: *anyopaque, base: u64, ids: []const i32) void {
            for (&s.seen, &s.accepted, 0..) |*seen, *ok, i| {
                const id = base + i;
                // Short requests: they finish while their submitter is still on its way out of submit.
                ok.* = pico_ms_submit(handle, id, ids.ptr, @intCast(ids.len), 1 + @as(i32, @intCast(i % 3)), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, null, null, -1, Seen.cb, seen) == 0;
                if (i % 4 == 0) pico_ms_cancel(handle, id);
            }
        }
    };
    var subs: [4]Submitter = @splat(.{});
    var threads: [4]std.Thread = undefined;
    for (&subs, &threads, 0..) |*s, *t, k| t.* = try std.Thread.spawn(.{}, Submitter.run, .{ s, h, @as(u64, k) * 1000, prompt });
    for (threads) |t| t.join();
    var accepted: u32 = 0;
    for (&subs) |*s| for (&s.seen, s.accepted) |*seen, ok| {
        if (!ok) {
            try testing.expectEqual(@as(u32, 0), seen.finals.load(.acquire) + seen.batches.load(.acquire));
            continue;
        }
        accepted += 1;
        try seen.wait(.final);
        try testing.expectEqual(@as(u32, 1), seen.finals.load(.acquire));
        try testing.expectEqual(@as(u32, 0), seen.late.load(.acquire));
        try testing.expectEqual(seen.tokens.load(.acquire), seen.usage[2]);
    };
    try testing.expect(accepted > 0);
}

test "pico_ms: with a model: a memory limit holds its context, MLX's pool and wired memory, until close" {
    const dir = env.get(.PICO_MS_TEST_MODEL) orelse return error.SkipZigTest;
    const before = memoryLimits();
    const unlimited_context = blk: {
        const h = try openTestModel(0) orelse unreachable;
        defer pico_ms_close(h);
        break :blk @as(*Engine, @ptrCast(@alignCast(h))).context;
    };
    try testing.expectEqual(before, memoryLimits());

    // The weights, the load's own room for warmup and a first KV cache (`preflight.loadRequirementBytes`: an eighth of
    // the weights plus 1 GiB), and the rest for requests. The engine keeps no OS reserve inside a host's limit. A Mac
    // whose GPU holds less than that plans as before.
    const limit = pico_ms_load_bytes(dir) + (4 << 30);
    if (limit >= @as(i64, @intCast(mlx.maxRecommendedWorkingSet()))) return error.SkipZigTest;
    const h = try openTestModel(limit) orelse unreachable;
    const e: *Engine = @ptrCast(@alignCast(h));
    try testing.expect(e.context > 0);
    try testing.expect(e.context < unlimited_context);
    try testing.expectEqual(@as(?u64, @as(u64, @intCast(limit))), memoryLimits().ceiling);
    try testing.expect(memoryLimits().host_grant);
    try testing.expectEqual(@as(usize, @intCast(limit)), memoryLimits().mlx_limit);
    try testing.expect(mlx.wired_limit_shared.get().load(.acquire) <= limit);

    // It still generates, inside the limit.
    var buf: [64]i32 = undefined;
    const prompt = promptOf(h, "The capital of France is", &buf);
    var a: Seen = .{};
    try testing.expectEqual(@as(i32, 0), pico_ms_submit(h, 1, prompt.ptr, @intCast(prompt.len), 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, null, null, -1, Seen.cb, &a));
    try a.wait(.final);
    try testing.expectEqual(@as(i64, 4), a.usage[2]);
    var mem: [3]i64 = undefined;
    try testing.expectEqual(@as(i32, 0), pico_ms_model_memory(h, &mem));
    try testing.expect(mem[0] + mem[1] <= limit);

    pico_ms_close(h);
    try testing.expectEqual(before, memoryLimits());

    // Weights that do not fit the limit are not loaded, and the limits go back.
    var err: [256]u8 = @splat(0);
    try testing.expect(pico_ms_open(dir, @divTrunc(pico_ms_load_bytes(dir), 2), &err, err.len) == null);
    try testing.expect(std.mem.sliceTo(&err, 0).len > 0);
    try testing.expectEqual(before, memoryLimits());

    // Nor are weights that fit without the load's own room: the smallest limit is the weights and that room.
    const minimum = pico_ms_min_memory_limit(dir);
    try testing.expectEqual(@as(i64, @intCast(preflight.loadRequirementBytes(@intCast(pico_ms_load_bytes(dir))))), minimum);
    try testing.expect(pico_ms_open(dir, minimum - 1, &err, err.len) == null);
    try testing.expectEqual(before, memoryLimits());
}
