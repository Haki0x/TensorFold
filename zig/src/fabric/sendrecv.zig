//! Two-sided links, as Apple's Thunderbolt RDMA runs every request: ordered messages per peer, received into rings.
const std = @import("std");
const words = @import("words.zig");
const collective = @import("collective.zig");

pub const Error = error{ TooLarge, Outstanding, PeerTimeout, PeerDown, NoSuchRank, Protocol };

pub const Link = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        rank: *const fn (ptr: *anyopaque) u32,
        size: *const fn (ptr: *anyopaque) u32,
        /// Send `bytes` as `peer`'s next message (empty allowed); `bytes` may be reused once this returns.
        send: *const fn (ptr: *anyopaque, peer: u32, bytes: []const u8) Error!void,
        /// The oldest whole message from `peer` not yet returned, or null; it stays valid until released.
        next: *const fn (ptr: *anyopaque, peer: u32) Error!?[]const u8,
        /// Free the oldest returned message from `peer`.
        release: *const fn (ptr: *anyopaque, peer: u32) Error!void,
        /// Return once every posted send has left this rank.
        flush: *const fn (ptr: *anyopaque) Error!void,
    };

    pub fn rank(l: Link) u32 {
        return l.vtable.rank(l.ptr);
    }
    pub fn size(l: Link) u32 {
        return l.vtable.size(l.ptr);
    }
    pub fn send(l: Link, peer: u32, bytes: []const u8) Error!void {
        return l.vtable.send(l.ptr, peer, bytes);
    }
    pub fn next(l: Link, peer: u32) Error!?[]const u8 {
        return l.vtable.next(l.ptr, peer);
    }
    pub fn release(l: Link, peer: u32) Error!void {
        return l.vtable.release(l.ptr, peer);
    }
    pub fn flush(l: Link) Error!void {
        return l.vtable.flush(l.ptr);
    }
};

const max = collective.max_ranks;

/// Poll iterations between monotonic clock reads during active receive waits (power of two).
pub const deadline_poll_stride: usize = 64;

/// Lockstep steps over a link: each step one message to and from every peer; a step's views live until the next post.
pub const Exchange = struct {
    link: Link,
    step: u64 = 0,
    completed: u64 = 0,
    held: bool = false,
    own: []const u8 = &.{},
    timeout_ns: u64 = 10 * std.time.ns_per_s,
    clock: *const fn () u64 = words.nowNs,

    pub fn init(link: Link) Exchange {
        std.debug.assert(link.size() <= max);
        return .{ .link = link };
    }

    /// Release the last step's messages, then send chunks[p] to each rank p; returns the step.
    pub fn post(x: *Exchange, chunks: []const []const u8) Error!u64 {
        if (x.completed != x.step) return error.Outstanding;
        const me = x.link.rank();
        std.debug.assert(chunks.len == x.link.size());
        if (x.held) for (0..x.link.size()) |i| {
            if (i != me) try x.link.release(@intCast(i));
        };
        x.held = false;
        x.step += 1;
        for (chunks, 0..) |c, i| {
            if (i != me) try x.link.send(@intCast(i), c);
        }
        x.own = chunks[me];
        return x.step;
    }

    /// Wait for every peer's message of `step`; out[p] views it until the next post.
    pub fn complete(x: *Exchange, step: u64, out: [][]const u8) Error!void {
        comptime std.debug.assert(deadline_poll_stride > 0 and (deadline_poll_stride & (deadline_poll_stride - 1)) == 0);
        std.debug.assert(step == x.step and out.len == x.link.size());
        const me = x.link.rank();
        var deadline: ?u64 = null;
        var acquired_mask: u64 = 0;
        errdefer {
            for (0..x.link.size()) |idx| {
                const bit = @as(u64, 1) << @intCast(idx);
                if ((acquired_mask & bit) != 0) x.link.release(@intCast(idx)) catch {};
            }
            x.held = false;
            x.completed = x.step;
        }
        for (out, 0..) |*o, i| {
            const p: u32 = @intCast(i);
            if (p == me) {
                o.* = x.own;
                continue;
            }
            var spins: usize = 0;
            while (true) {
                if (try x.link.next(p)) |m| {
                    o.* = m;
                    acquired_mask |= @as(u64, 1) << @intCast(i);
                    break;
                }
                if (deadline == null) {
                    deadline = x.clock() +| x.timeout_ns;
                    if (x.timeout_ns == 0) return error.PeerTimeout;
                } else if (spins > 0 and (spins & (deadline_poll_stride - 1)) == 0) {
                    if (x.clock() > deadline.?) return error.PeerTimeout;
                }
                spins +%= 1;
                std.atomic.spinLoopHint();
            }
        }
        try x.link.flush();
        x.held = true;
        x.completed = step;
    }

    /// Releases any held receive views and resets step state so a caller can recover at a boundary.
    pub fn abortStep(x: *Exchange) void {
        if (x.held) {
            const me = x.link.rank();
            for (0..x.link.size()) |i| {
                if (i != me) x.link.release(@intCast(i)) catch {};
            }
            x.held = false;
        }
        x.completed = x.step;
    }

    pub fn exchange(x: *Exchange, chunks: []const []const u8, out: [][]const u8) Error!void {
        try x.complete(try x.post(chunks), out);
    }

    pub fn ranks(x: *const Exchange) u32 {
        return x.link.size();
    }

    pub fn myRank(x: *const Exchange) u32 {
        return x.link.rank();
    }
};

test "sendrecv Exchange.complete skips clock on ready rings, batches polls 64x, and releases peers on timeout" {
    const t = std.testing;
    const Mock = struct {
        misses_left: [3]usize = .{ 0, 0, 0 },
        msgs: [3][]const u8 = .{ "r0", "r1", "r2" },
        released: [3]usize = .{ 0, 0, 0 },
        flushes: usize = 0,

        fn of(ptr: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ptr));
        }
        fn rankFn(_: *anyopaque) u32 {
            return 0;
        }
        fn sizeFn(_: *anyopaque) u32 {
            return 3;
        }
        fn sendFn(_: *anyopaque, _: u32, _: []const u8) Error!void {}
        fn nextFn(ptr: *anyopaque, peer: u32) Error!?[]const u8 {
            const self = of(ptr);
            if (self.misses_left[peer] > 0) {
                self.misses_left[peer] -= 1;
                return null;
            }
            return self.msgs[peer];
        }
        fn releaseFn(ptr: *anyopaque, peer: u32) Error!void {
            of(ptr).released[peer] += 1;
        }
        fn flushFn(ptr: *anyopaque) Error!void {
            of(ptr).flushes += 1;
        }
        const vtable: Link.VTable = .{
            .rank = rankFn,
            .size = sizeFn,
            .send = sendFn,
            .next = nextFn,
            .release = releaseFn,
            .flush = flushFn,
        };
    };
    const Clock = struct {
        var now: u64 = 1000;
        var step_ns: u64 = 0;
        var calls: usize = 0;
        fn read() u64 {
            calls += 1;
            now += step_ns;
            return now;
        }
    };

    var mock: Mock = .{};
    var ex = Exchange.init(.{ .ptr = &mock, .vtable = &Mock.vtable });
    ex.clock = Clock.read;
    ex.timeout_ns = 500;
    const chunks = [_][]const u8{ "own", "to1", "to2" };
    var out: [3][]const u8 = undefined;

    // 1. Ready on first poll: zero clock reads across all peers.
    Clock.now = 1000;
    Clock.step_ns = 0;
    Clock.calls = 0;
    try ex.exchange(&chunks, &out);
    try t.expectEqual(@as(usize, 0), Clock.calls);
    try t.expectEqualStrings("own", out[0]);
    try t.expectEqualStrings("r1", out[1]);
    try t.expectEqualStrings("r2", out[2]);
    try t.expectEqual(@as(usize, 1), mock.flushes);

    // 2. Delayed peer arriving after 129 misses: 1 lazy deadline arm + 2 stride checks = 3 clock reads.
    mock.misses_left = .{ 0, 129, 0 };
    Clock.now = 1000;
    Clock.step_ns = 10;
    Clock.calls = 0;
    try ex.exchange(&chunks, &out);
    try t.expectEqual(@as(usize, 3), Clock.calls);
    try t.expectEqualStrings("r1", out[1]);
    try t.expectEqualStrings("r2", out[2]);

    // 3. Peer 2 stalls past deadline: PeerTimeout releases already-acquired peer 1 and resets held state.
    const rel_before = mock.released[1];
    mock.misses_left = .{ 0, 0, 500 };
    Clock.now = 1000;
    Clock.step_ns = 600;
    Clock.calls = 0;
    try t.expectError(error.PeerTimeout, ex.exchange(&chunks, &out));
    try t.expectEqual(@as(usize, 2), Clock.calls);
    try t.expectEqual(rel_before + 2, mock.released[1]); // 1 release from prior post + 1 from errdefer
    try t.expect(!ex.held);
    try t.expectEqual(ex.step, ex.completed);
}
