//! Bounded typed-event journals for background Responses; replay copies events while the owner is locked.
const std = @import("std");
const json = @import("json");
const Allocator = std.mem.Allocator;

pub const max_bytes = 1 << 20;

pub const Log = struct {
    gpa: Allocator,
    arena: std.heap.ArenaAllocator,
    events: std.ArrayList(*json.Object) = .empty,
    last: ?u64 = null,
    truncated: bool = false,

    pub fn init(gpa: Allocator) Log {
        return .{ .gpa = gpa, .arena = .init(gpa) };
    }

    pub fn deinit(log: *Log) void {
        log.arena.deinit();
        log.* = init(log.gpa);
    }

    pub fn charge(log: *const Log) usize {
        return log.arena.queryCapacity();
    }

    pub fn record(log: *Log, payload: *json.Object) Allocator.Error!void {
        const raw = payload.get("sequence_number") orelse return;
        const sequence = std.fmt.parseInt(u64, raw.int, 10) catch return;
        log.last = sequence;
        if (log.truncated) return;
        const a = log.arena.allocator();
        const copied = try json.deepCopy(a, .{ .object = payload });
        try log.events.append(a, copied.object);
        if (log.charge() <= max_bytes) return;
        log.truncated = true;
        log.arena.deinit();
        log.arena = .init(log.gpa);
        log.events = .empty;
    }

    const SlotBuf = struct {
        text: std.ArrayList(u8) = .empty,
        text_part: ?*json.Object = null,
        arguments: std.ArrayList(u8) = .empty,
        arguments_active: bool = false,
        input: std.ArrayList(u8) = .empty,
        input_active: bool = false,

        fn resetText(s: *SlotBuf, a: Allocator) void {
            s.text.deinit(a);
            s.text = .empty;
            s.text_part = null;
        }

        fn reset(s: *SlotBuf, a: Allocator) void {
            s.resetText(a);
            s.arguments.deinit(a);
            s.arguments = .empty;
            s.arguments_active = false;
            s.input.deinit(a);
            s.input = .empty;
            s.input_active = false;
        }

        fn flush(s: *SlotBuf, a: Allocator, item: *json.Object) Allocator.Error!void {
            if (s.text_part) |part| {
                try part.put(a, "text", .{ .string = try s.text.toOwnedSlice(a) });
                s.text_part = null;
            }
            if (s.arguments_active) {
                try item.put(a, "arguments", .{ .string = try s.arguments.toOwnedSlice(a) });
                s.arguments_active = false;
            }
            if (s.input_active) {
                try item.put(a, "input", .{ .string = try s.input.toOwnedSlice(a) });
                s.input_active = false;
            }
        }
    };

    /// The latest full terminal response, or the base response with every journaled output change applied.
    pub fn response(log: *const Log, a: Allocator, base: *json.Object) !json.Value {
        const out = try json.copyObject(a, base);
        var items: std.ArrayList(json.Value) = .empty;
        errdefer items.deinit(a);
        var bufs: std.ArrayList(SlotBuf) = .empty;
        defer {
            for (bufs.items) |*b| b.reset(a);
            bufs.deinit(a);
        }
        for (log.events.items) |one| {
            const kind = (json.Value{ .object = one }).strField("type") orelse continue;
            if (std.mem.eql(u8, kind, "response.completed") or std.mem.eql(u8, kind, "response.failed") or std.mem.eql(u8, kind, "response.incomplete")) {
                return json.deepCopy(a, one.get("response") orelse continue);
            }
            const at = std.math.cast(usize, (one.get("output_index") orelse continue).int64() orelse continue) orelse continue;
            if (std.mem.eql(u8, kind, "response.output_item.added") or std.mem.eql(u8, kind, "response.output_item.done")) {
                while (items.items.len <= at) {
                    try items.append(a, .null);
                    try bufs.append(a, .{});
                }
                const item_val = one.get("item") orelse continue;
                bufs.items[at].reset(a);
                items.items[at] = try json.deepCopy(a, item_val);
                continue;
            }
            if (at >= items.items.len or items.items[at] != .object) continue;
            const item = items.items[at].object;
            if (std.mem.eql(u8, kind, "response.content_part.added")) {
                const part_val = one.get("part") orelse continue;
                const parts = try a.alloc(json.Value, 1);
                parts[0] = try json.deepCopy(a, part_val);
                bufs.items[at].resetText(a);
                try item.put(a, "content", .{ .array = parts });
                continue;
            }
            const delta = (json.Value{ .object = one }).strField("delta") orelse continue;
            if (std.mem.eql(u8, kind, "response.output_text.delta") or std.mem.eql(u8, kind, "response.reasoning_text.delta")) {
                const parts = item.get("content") orelse continue;
                if (parts != .array or parts.array.len == 0) continue;
                const part = parts.array[0].object;
                const buf = &bufs.items[at];
                if (buf.text_part != part) {
                    buf.resetText(a);
                    const old = (json.Value{ .object = part }).strField("text") orelse "";
                    try buf.text.ensureTotalCapacity(a, old.len + delta.len);
                    buf.text.appendSliceAssumeCapacity(old);
                    buf.text_part = part;
                }
                try buf.text.appendSlice(a, delta);
            } else if (std.mem.eql(u8, kind, "response.function_call_arguments.delta")) {
                const buf = &bufs.items[at];
                if (!buf.arguments_active) {
                    const old = (json.Value{ .object = item }).strField("arguments") orelse "";
                    try buf.arguments.ensureTotalCapacity(a, old.len + delta.len);
                    buf.arguments.appendSliceAssumeCapacity(old);
                    buf.arguments_active = true;
                }
                try buf.arguments.appendSlice(a, delta);
            } else if (std.mem.eql(u8, kind, "response.custom_tool_call_input.delta")) {
                const buf = &bufs.items[at];
                if (!buf.input_active) {
                    const old = (json.Value{ .object = item }).strField("input") orelse "";
                    try buf.input.ensureTotalCapacity(a, old.len + delta.len);
                    buf.input.appendSliceAssumeCapacity(old);
                    buf.input_active = true;
                }
                try buf.input.appendSlice(a, delta);
            }
        }
        for (items.items, bufs.items) |it, *buf| {
            if (it == .object) try buf.flush(a, it.object);
        }
        try out.put(a, "output", .{ .array = try items.toOwnedSlice(a) });
        return .{ .object = out };
    }

    pub fn copyAfter(log: *const Log, a: Allocator, after: ?u64, queued_base: ?*json.Object) ![]*json.Object {
        if (log.truncated) return error.StaleCursor;
        const last = log.last orelse if (queued_base != null) 0 else return error.StaleCursor;
        if (after) |cursor| if (cursor > last) return error.InvalidCursor;
        var copied: std.ArrayList(*json.Object) = .empty;
        errdefer copied.deinit(a);
        if (log.events.items.len == 0) {
            const base = queued_base.?;
            const created = try json.newObject(a);
            try created.put(a, "type", .{ .string = "response.created" });
            try created.put(a, "sequence_number", try json.intValue(a, 0));
            try created.put(a, "response", try json.deepCopy(a, .{ .object = base }));
            if (after == null) try copied.append(a, created);
            return copied.toOwnedSlice(a);
        }
        var count: usize = 0;
        for (log.events.items) |event| {
            const raw = event.get("sequence_number").?;
            const sequence = std.fmt.parseInt(u64, raw.int, 10) catch unreachable;
            if (after) |cursor| if (sequence <= cursor) continue;
            count += 1;
        }
        try copied.ensureTotalCapacityPrecise(a, count);
        for (log.events.items) |event| {
            const raw = event.get("sequence_number").?;
            const sequence = std.fmt.parseInt(u64, raw.int, 10) catch unreachable;
            if (after) |cursor| if (sequence <= cursor) continue;
            copied.appendAssumeCapacity((try json.deepCopy(a, .{ .object = event })).object);
        }
        return copied.toOwnedSlice(a);
    }
};

test "background Responses: journal replays an exclusive cursor and rejects a future one" {
    var route: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer route.deinit();
    const a = route.allocator();
    var log: Log = .init(std.testing.allocator);
    defer log.deinit();
    for (0..3) |i| {
        const event = try json.newObject(a);
        try event.put(a, "type", .{ .string = "response.output_text.delta" });
        try event.put(a, "sequence_number", try json.intValue(a, i));
        try event.put(a, "delta", .{ .string = "x" });
        try log.record(event);
    }
    const suffix = try log.copyAfter(a, 1, null);
    try std.testing.expectEqual(@as(usize, 1), suffix.len);
    try std.testing.expectEqualStrings("2", suffix[0].get("sequence_number").?.int);
    try std.testing.expectError(error.InvalidCursor, log.copyAfter(a, 4, null));
}

test "background Responses: a queued journal has typed liveness without output" {
    var route: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer route.deinit();
    const a = route.allocator();
    var log: Log = .init(std.testing.allocator);
    defer log.deinit();
    const base = try json.newObject(a);
    try base.put(a, "status", .{ .string = "queued" });
    const events = try log.copyAfter(a, null, base);
    try std.testing.expectEqual(@as(usize, 1), events.len);
    try std.testing.expectEqualStrings("response.created", events[0].get("type").?.string);
    const after = try log.copyAfter(a, 0, base);
    try std.testing.expectEqual(@as(usize, 0), after.len);
}

test "background Responses: an oversized journal reports a stale cursor instead of a false complete replay" {
    var route: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer route.deinit();
    const a = route.allocator();
    var log: Log = .init(std.testing.allocator);
    defer log.deinit();
    const event = try json.newObject(a);
    try event.put(a, "sequence_number", try json.intValue(a, 0));
    const text = try a.alloc(u8, max_bytes + 1);
    @memset(text, 'x');
    try event.put(a, "delta", .{ .string = text });
    try log.record(event);
    try std.testing.expect(log.truncated);
    try std.testing.expectError(error.StaleCursor, log.copyAfter(a, null, null));
}

test "background Responses: linear delta assembly matches exact text, arguments, input, and resets" {
    const gpa = std.testing.allocator;
    var route: std.heap.ArenaAllocator = .init(gpa);
    defer route.deinit();
    const a = route.allocator();
    var log: Log = .init(gpa);
    defer log.deinit();

    var seq: u64 = 0;
    const addItem = struct {
        fn run(l: *Log, alloc: Allocator, s: *u64, idx: i64, kind: []const u8, init_field: ?[]const u8, init_val: []const u8) !void {
            const ev = try json.newObject(alloc);
            try ev.put(alloc, "type", .{ .string = kind });
            try ev.put(alloc, "sequence_number", try json.intValue(alloc, s.*));
            s.* += 1;
            try ev.put(alloc, "output_index", try json.intValue(alloc, idx));
            const item = try json.newObject(alloc);
            if (init_field) |k| try item.put(alloc, k, .{ .string = init_val });
            try ev.put(alloc, "item", .{ .object = item });
            try l.record(ev);
        }
    }.run;

    try addItem(&log, a, &seq, 0, "response.output_item.added", null, "");
    {
        const ev = try json.newObject(a);
        try ev.put(a, "type", .{ .string = "response.content_part.added" });
        try ev.put(a, "sequence_number", try json.intValue(a, seq));
        seq += 1;
        try ev.put(a, "output_index", try json.intValue(a, 0));
        const part = try json.newObject(a);
        try part.put(a, "text", .{ .string = "hi:" });
        try ev.put(a, "part", .{ .object = part });
        try log.record(ev);
    }
    for (0..40) |_| {
        const ev = try json.newObject(a);
        try ev.put(a, "type", .{ .string = "response.output_text.delta" });
        try ev.put(a, "sequence_number", try json.intValue(a, seq));
        seq += 1;
        try ev.put(a, "output_index", try json.intValue(a, 0));
        try ev.put(a, "delta", .{ .string = "ab" });
        try log.record(ev);
    }
    try addItem(&log, a, &seq, 1, "response.output_item.added", "arguments", "{");
    for ([_][]const u8{ "\"k\":", "\"v\"", "}" }) |chunk| {
        const ev = try json.newObject(a);
        try ev.put(a, "type", .{ .string = "response.function_call_arguments.delta" });
        try ev.put(a, "sequence_number", try json.intValue(a, seq));
        seq += 1;
        try ev.put(a, "output_index", try json.intValue(a, 1));
        try ev.put(a, "delta", .{ .string = chunk });
        try log.record(ev);
    }
    try addItem(&log, a, &seq, 2, "response.output_item.added", "input", "p");
    {
        const ev = try json.newObject(a);
        try ev.put(a, "type", .{ .string = "response.custom_tool_call_input.delta" });
        try ev.put(a, "sequence_number", try json.intValue(a, seq));
        seq += 1;
        try ev.put(a, "output_index", try json.intValue(a, 2));
        try ev.put(a, "delta", .{ .string = "ayload" });
        try log.record(ev);
    }

    const base = try json.newObject(a);
    try base.put(a, "status", .{ .string = "in_progress" });
    const built = try log.response(a, base);
    const out = built.object.get("output").?.array;
    try std.testing.expectEqual(@as(usize, 3), out.len);
    const text = out[0].object.get("content").?.array[0].object.get("text").?.string;
    try std.testing.expectEqual(@as(usize, 3 + 80), text.len);
    try std.testing.expect(std.mem.startsWith(u8, text, "hi:abab"));
    try std.testing.expectEqualStrings("{\"k\":\"v\"}", out[1].object.get("arguments").?.string);
    try std.testing.expectEqualStrings("payload", out[2].object.get("input").?.string);

    try std.testing.checkAllAllocationFailures(gpa, struct {
        fn run(failing: Allocator, l: *const Log, b: *json.Object) !void {
            var arena: std.heap.ArenaAllocator = .init(failing);
            defer arena.deinit();
            _ = try l.response(arena.allocator(), b);
            _ = try l.copyAfter(arena.allocator(), 5, null);
        }
    }.run, .{ &log, base });
}
