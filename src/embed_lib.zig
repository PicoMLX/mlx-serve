//! Root of libPicoMlxServe.dylib (`zig build pico-lib`, build/pico.zig): a C interface over an MLX that lives inside
//! the library, and over mlx-serve's MLX text-generation engine on top of it (`pico_engine.zig`). mlx + mlx-c are
//! linked in statically and the final link exports only the `pico_ms_*` functions, so a host process that already
//! holds another MLX (Swift MLX, linked statically) keeps its own: the two copies share no symbol, no allocator and
//! no Metal library.
//!
//! Loading the library runs none of this code and changes nothing process-wide: no signal handler, no memory or
//! wired limit, no environment variable. mlx-c's error handler (state inside this library's mlx-c) is set on the first
//! call, since its default prints and calls `exit`.

const std = @import("std");
const os_mutex = @import("sdk/util/os_mutex.zig");

// What Sushi's EXL3 module reads from its host root (`mlx_host`), as `main.zig` declares them.
pub const env = @import("env.zig");
pub const mlx = @import("mlx/ffi.zig");
pub const io_util = @import("sdk/util/io_util.zig");
pub const log = @import("sdk/util/log.zig");

/// Marks a library inside another program: the engine reads none of the user's mlx-serve settings (`~/.mlx-serve`).
pub const mlx_serve_embedded = true;

test {
    _ = @import("pico_engine.zig");
}

/// The test process caps MLX's buffer pool as the library does on open; `build/test_runner.zig` calls it first.
fn testProcessInit() callconv(.c) void {
    @import("mlx/state.zig").applyMlxCacheLimit();
}

comptime {
    if (@import("builtin").is_test) @export(&testProcessInit, .{ .name = "msv_test_process_init" });
    _ = @import("pico_engine.zig");
    // One compile unit: the MLX engine's table (`mlx_serve_mlx_api`, which its own code calls through) is here.
    _ = @import("engines/mlx/api.zig");
    // And every plugin, exporting the tables `plugins/registry.zig` takes by name when the build runs with `-Dunits`.
    _ = @import("plugins/registry_full.zig");
}

// Prints the message and traps: a panic in a library has no business symbolizing the host's stack.
pub const panic = std.debug.simple_panic;

var init_mutex: os_mutex.Mutex = .{};
var initialized: std.atomic.Value(bool) = .init(false);
/// The MLX version, copied out of mlx-c once; empty when mlx-c could not report it.
var version_buf: [64:0]u8 = @splat(0);

pub fn ensureInit() void {
    if (initialized.load(.acquire)) return;
    init_mutex.lock();
    defer init_mutex.unlock();
    if (initialized.load(.monotonic)) return;
    // The engine's handler: it keeps the first failure for the call that reads it and logs each one.
    mlx.installErrorHandler();
    // The engine's warnings and errors reach stderr; its running account of loads and requests does not.
    log.setLevel(.warn);
    var str = mlx.mlx_string_new();
    defer _ = mlx.mlx_string_free(str);
    if (mlx.mlx_version(&str) == 0) {
        const text = std.mem.span(mlx.mlx_string_data(str));
        const len = @min(text.len, version_buf.len);
        @memcpy(version_buf[0..len], text[0..len]);
    }
    initialized.store(true, .release);
}

/// Raised when an entry point changes its arguments, which keep their names. 3: `pico_ms_open` takes a memory limit,
/// and `pico_ms_min_memory_limit` says the smallest it opens with. 4: `pico_ms_submit` takes the tokens the reply
/// stops on. 5: `pico_ms_submit` takes top-k, min-p, the repetition, presence and frequency penalties with the
/// window each reads, and a seed.
pub export fn pico_ms_abi_version() i32 {
    return 5;
}

/// Static UTF-8 JSON, or null when the library was built without source metadata.
export fn pico_ms_build_info_v1() ?[*:0]const u8 {
    return if (comptime @import("pico_build_info").json) |json| std.fmt.comptimePrint("{s}", .{json}) else null;
}

/// Static UTF-8 JSON naming what this library runs, read without loading anything: `architectures`, the config.json
/// `model_type`s the MLX engine serves through a model plugin that runs text, and `weightFormats`, the quantization
/// modes its loader reads and `unquantized`. A type is one this library may run: its pack is the test
/// (`pico_ms_can_serve`), since a plugin can decline a pack of its type, and a pack of a text type can still parse as
/// an embedder or a drafter.
pub export fn pico_ms_model_support_v1() [*:0]const u8 {
    return model_support_json;
}

/// Model plugins whose every pack parses as an encoder (`caps.embed`), which `pico_engine.servesText` refuses.
const encoder_plugins = [_][]const u8{ "bert", "embedding_gemma", "embedding_gemma2" };

const model_support_json = json: {
    @setEvalBranchQuota(1_000_000);
    var architectures: []const u8 = "";
    for (@import("engines/mlx/plugin/served.zig").types) |model_type| {
        if (!claimedForText(model_type)) continue;
        architectures = architectures ++ (if (architectures.len == 0) "" else ",") ++ "\"" ++ model_type ++ "\"";
    }
    var formats: []const u8 = "";
    for (@import("host/registry/discovery.zig").supported_quant_modes) |mode| formats = formats ++ "\"" ++ mode ++ "\",";
    break :json std.fmt.comptimePrint(
        "{{\"architectures\":[{s}],\"weightFormats\":[{s}\"unquantized\"]}}",
        .{ architectures, formats },
    );
};

/// Whether a model plugin other than an encoder claims `model_type`.
fn claimedForText(comptime model_type: []const u8) bool {
    for (@import("plugins/registry.zig").entries) |entry| {
        if (entry.plugin.kind != .model or isNamed(&encoder_plugins, entry.plugin.name)) continue;
        if (isNamed(entry.plugin.claims, model_type)) return true;
    }
    return false;
}

fn isNamed(names: []const []const u8, name: []const u8) bool {
    for (names) |n| if (std.mem.eql(u8, n, name)) return true;
    return false;
}

const ModelSupport = struct { architectures: []const []const u8, weightFormats: []const []const u8 };

test "pico_ms: the model support names the served text types and the loader's formats, as JSON" {
    const parsed = try std.json.parseFromSlice(ModelSupport, std.testing.allocator, std.mem.span(pico_ms_model_support_v1()), .{});
    defer parsed.deinit();
    for ([_][]const u8{ "qwen3_5_moe", "inkling2_loop", "llama", "gemma4", "gemma3_text" }) |model_type|
        try std.testing.expect(isNamed(parsed.value.architectures, model_type));
    // Encoders, and a type a plugin claims that the MLX engine doesn't serve.
    for ([_][]const u8{ "bert", "embedding_gemma2", "qwen3_forced_aligner" }) |model_type|
        try std.testing.expect(!isNamed(parsed.value.architectures, model_type));
    const formats = [_][]const u8{ "affine", "nvfp4", "mxfp4", "mxfp8", "unquantized" };
    try std.testing.expectEqual(formats.len, parsed.value.weightFormats.len);
    for (formats, parsed.value.weightFormats) |want, got| try std.testing.expectEqualStrings(want, got);
}

// Every real checkpoint config the fixtures carry, bound as `pico_ms_can_serve` binds a pack and put to its test
// (`servesText`): a pack it runs as text has its type listed, a type listed runs as text from some pack its plugin
// takes, and an encoder plugin named above parses its packs as encoders.
test "pico_ms: the model support lists what the library runs as text, by its own test" {
    const plugin_config = @import("engines/mlx/plugin/config.zig");
    const model_mod = @import("sdk/config/model.zig");
    const sdk_plugin = @import("sdk/plugin.zig");
    const servesText = @import("pico_engine.zig").servesText;
    const io = std.Io.Threaded.global_single_threaded.io();
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const parsed = try std.json.parseFromSlice(ModelSupport, std.testing.allocator, std.mem.span(pico_ms_model_support_v1()), .{});
    defer parsed.deinit();
    const listed = parsed.value.architectures;

    var bound_types: std.ArrayList([]const u8) = .empty;
    var text_types: std.ArrayList([]const u8) = .empty;
    var failed = false;
    for (@import("plugins/registry.zig").model_configs) |fixture| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = fixture.bytes });
        var buf: [512]u8 = undefined;
        const dir = buf[0..try tmp.dir.realPath(io, &buf)];
        const model_type = sdk_plugin.modelTypeOf(arena, fixture.bytes) catch continue;
        const binding = switch (plugin_config.resolve(io, std.heap.page_allocator, dir, fixture.bytes, null) catch continue) {
            .bound => |b| b,
            .declined => continue,
        };
        defer binding.destroy(std.heap.page_allocator);
        try bound_types.append(arena, model_type);
        const config: model_mod.ModelConfig = .{ .plugin = binding, .model_type = model_type };
        if (servesText(&config)) {
            try text_types.append(arena, model_type);
            if (!isNamed(listed, model_type)) {
                std.debug.print("{s}: runs as text, but {s} is not listed\n", .{ fixture.name, model_type });
                failed = true;
            }
        } else if (isNamed(&encoder_plugins, binding.table.name.slice()) and !binding.parsed.caps.embed) {
            std.debug.print("{s}: {s} is named an encoder plugin, but parses it as no encoder\n", .{ fixture.name, binding.table.name.slice() });
            failed = true;
        }
    }
    for (bound_types.items) |model_type| {
        if (isNamed(listed, model_type) and !isNamed(text_types.items, model_type)) {
            std.debug.print("{s} is listed, but no pack of it its plugin takes runs as text\n", .{model_type});
            failed = true;
        }
    }
    try std.testing.expect(text_types.items.len > 0);
    try std.testing.expect(!failed);
}

/// The version of the MLX inside this library; static storage.
export fn pico_ms_mlx_version() [*:0]const u8 {
    ensureInit();
    return &version_buf;
}

/// Builds A, an n×n float32 matrix of 1/n, on the default GPU stream, multiplies P = A by A `rounds` times (A is
/// idempotent, so P stays A), evaluates it and returns the sum of P's elements: n. NaN on any failure.
export fn pico_ms_smoke(n: i32, rounds: i32) f64 {
    return smoke(n, rounds) catch {
        // Its own failure: nothing later should read it.
        var buf: [64]u8 = undefined;
        _ = mlx.takeError(&buf);
        return std.math.nan(f64);
    };
}

fn smoke(n: i32, rounds: i32) !f64 {
    if (n <= 0 or rounds < 0) return error.InvalidArgument;
    ensureInit();
    // The calling thread's own default GPU stream: MLX keeps default streams per thread.
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    // Empty when MLX could not bring the GPU up (no Metal device, or no mlx.metallib beside the library).
    if (s.ctx == null) return error.MlxError;

    const fill = mlx.mlx_array_new_float(1.0 / @as(f32, @floatFromInt(n)));
    defer _ = mlx.mlx_array_free(fill);
    var a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a);
    const shape = [_]c_int{ n, n };
    try mlx.check(mlx.mlx_full(&a, &shape, shape.len, fill, .float32, s));

    var p = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(p);
    try mlx.check(mlx.mlx_array_set(&p, a));
    for (0..@intCast(rounds)) |_| try mlx.check(mlx.mlx_matmul(&p, p, a, s));

    var total = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(total);
    try mlx.check(mlx.mlx_sum(&total, p, false, s));
    try mlx.check(mlx.mlx_array_eval(total));
    var value: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&value, total));
    return value;
}

/// This MLX's active, cache and peak bytes into `out[0..3]`. 0 on success.
pub export fn pico_ms_memory(out: ?*[3]i64) i32 {
    const o = out orelse return -1;
    ensureInit();
    var bytes: [3]usize = undefined;
    if (mlx.mlx_get_active_memory(&bytes[0]) != 0) return -1;
    if (mlx.mlx_get_cache_memory(&bytes[1]) != 0) return -1;
    if (mlx.mlx_get_peak_memory(&bytes[2]) != 0) return -1;
    for (o, bytes) |*dst, b| dst.* = @intCast(b);
    return 0;
}
