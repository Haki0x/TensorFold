//! More lanes for one stream: continuations of its context found by suffix match, grafted onto the head's chain.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// One proposed continuation of the pending token, the planner's trust in it, and whether Recall's record gave it.
pub const Proposal = struct { tokens: []const u32, weight: f64, recalled: bool = false };

/// Host drafts after a window's held drafts: each one's token, parent draft (-1: the pending row) and Recall's mark.
pub const Branches = struct {
    tokens: []u32,
    parents: []i32,
    recalled: []bool,

    pub fn deinit(b: Branches, gpa: Allocator) void {
        gpa.free(b.tokens);
        gpa.free(b.parents);
        gpa.free(b.recalled);
    }
};

pub fn freeProposals(gpa: Allocator, proposals: []Proposal) void {
    for (proposals) |p| gpa.free(p.tokens);
    gpa.free(proposals);
}

/// Distinct continuations of the last n context tokens (n from `longest` down to `shortest`), most recent match first.
pub fn suffixCandidates(gpa: Allocator, context: []const u32, longest: usize, shortest: usize, span: usize, most: usize) ![]Proposal {
    var out: std.ArrayList(Proposal) = .empty;
    errdefer {
        for (out.items) |p| gpa.free(p.tokens);
        out.deinit(gpa);
    }
    if (context.len < shortest + 1 or shortest == 0 or most == 0) return out.toOwnedSlice(gpa);
    // Longer matches share this tail. Cache its positions on demand so short loops stop at `most`.
    const tail = context[context.len - shortest ..];
    var ends_stack: [64]usize = undefined;
    var ends_stack_len: usize = 0;
    var ends_heap: std.ArrayList(usize) = .empty;
    defer ends_heap.deinit(gpa);
    var below = context.len - shortest;
    var n = @min(longest, context.len - 1);
    while (n >= shortest and out.items.len < most) : (n -= 1) {
        const target = context[context.len - n ..];
        var k: usize = 0;
        while (out.items.len < most) : (k += 1) {
            const ends_len = if (ends_heap.items.len != 0) ends_heap.items.len else ends_stack_len;
            if (k == ends_len) {
                while (below > 0) {
                    below -= 1;
                    if (std.mem.eql(u32, context[below .. below + shortest], tail)) break;
                } else break;
                if (ends_heap.items.len == 0 and ends_stack_len < ends_stack.len) {
                    ends_stack[ends_stack_len] = below;
                    ends_stack_len += 1;
                } else {
                    if (ends_heap.items.len == 0) {
                        try ends_heap.ensureTotalCapacity(gpa, ends_stack.len * 2);
                        ends_heap.appendSliceAssumeCapacity(ends_stack[0..ends_stack_len]);
                    }
                    try ends_heap.append(gpa, below);
                }
            }
            const p = if (ends_heap.items.len != 0) ends_heap.items[k] else ends_stack[k];
            if (p < n - shortest) break; // `ends` descends: no later end reaches this length's start
            const at = p - (n - shortest);
            const next = context[at + n .. @min(at + n + span, context.len)];
            if (n != shortest and !std.mem.eql(u32, context[at .. at + n], target)) continue;
            if (seen(out.items, next)) continue;
            try out.ensureUnusedCapacity(gpa, 1);
            out.appendAssumeCapacity(.{ .tokens = try gpa.dupe(u32, next), .weight = @floatFromInt(n) });
        }
    }
    return out.toOwnedSlice(gpa);
}

fn seen(have: []const Proposal, next: []const u32) bool {
    for (have) |p| if (std.mem.eql(u32, p.tokens, next)) return true;
    return false;
}

/// The head's chain the branches graft onto: its drafts level by level and the head's other best tokens at each level.
pub const Trunk = struct { tokens: []const u32 = &.{}, others: []const [3]u32 = &.{} };

/// Proposals grafted onto the trunk, heaviest first, leaving it past its end or at a token the head ranked there.
pub fn graft(gpa: Allocator, trunk: Trunk, proposals: []const Proposal, budget: usize) !Branches {
    if (budget == 0 or proposals.len == 0) return .{ .tokens = &.{}, .parents = &.{}, .recalled = &.{} };
    var order_stack: [32]usize = undefined;
    const order_heap: ?[]usize = if (proposals.len <= order_stack.len) null else try gpa.alloc(usize, proposals.len);
    defer if (order_heap) |h| gpa.free(h);
    const order = if (order_heap) |h| h else order_stack[0..proposals.len];
    for (order, 0..) |*o, i| o.* = i;
    std.mem.sort(usize, order, proposals, heavier);
    const first = trunk.tokens.len;
    if (budget <= 64) {
        var t_buf: [64]u32 = undefined;
        var p_buf: [64]i32 = undefined;
        var r_buf: [64]bool = undefined;
        var n: usize = 0;
        for (order) |pi| {
            var at: i32 = -1;
            var on_trunk = true;
            for (proposals[pi].tokens, 0..) |t, level| {
                if (on_trunk and level < first and trunk.tokens[level] == t) {
                    at = @intCast(level);
                    continue;
                }
                if (child(t_buf[0..n], p_buf[0..n], first, at, t)) |d| {
                    at = d;
                    on_trunk = false;
                    continue;
                }
                if (on_trunk and level < first and !ranked(trunk, level, t)) break;
                if (n == budget) break;
                t_buf[n] = t;
                p_buf[n] = at;
                r_buf[n] = proposals[pi].recalled;
                n += 1;
                at = @intCast(first + n - 1);
                on_trunk = false;
            }
        }
        if (n == 0) return .{ .tokens = &.{}, .parents = &.{}, .recalled = &.{} };
        const out_t = try gpa.dupe(u32, t_buf[0..n]);
        errdefer gpa.free(out_t);
        const out_p = try gpa.dupe(i32, p_buf[0..n]);
        errdefer gpa.free(out_p);
        return .{ .tokens = out_t, .parents = out_p, .recalled = try gpa.dupe(bool, r_buf[0..n]) };
    }
    var tokens: std.ArrayList(u32) = .empty;
    errdefer tokens.deinit(gpa);
    var parents: std.ArrayList(i32) = .empty;
    errdefer parents.deinit(gpa);
    var recalled: std.ArrayList(bool) = .empty;
    errdefer recalled.deinit(gpa);
    for (order) |pi| {
        var at: i32 = -1;
        var on_trunk = true;
        for (proposals[pi].tokens, 0..) |t, level| {
            if (on_trunk and level < first and trunk.tokens[level] == t) {
                at = @intCast(level);
                continue;
            }
            if (child(tokens.items, parents.items, first, at, t)) |d| {
                at = d;
                on_trunk = false;
                continue;
            }
            if (on_trunk and level < first and !ranked(trunk, level, t)) break;
            if (tokens.items.len == budget) break;
            try tokens.append(gpa, t);
            try parents.append(gpa, at);
            try recalled.append(gpa, proposals[pi].recalled);
            at = @intCast(first + tokens.items.len - 1);
            on_trunk = false;
        }
    }
    const out_t = try tokens.toOwnedSlice(gpa);
    errdefer gpa.free(out_t);
    const out_p = try parents.toOwnedSlice(gpa);
    errdefer gpa.free(out_p);
    return .{ .tokens = out_t, .parents = out_p, .recalled = try recalled.toOwnedSlice(gpa) };
}

/// The stream's own candidates, then Recall's that no own candidate equals: own context wins ties (graft sorts stably).
pub fn merge(a: Allocator, own: []const Proposal, recalled: []const Proposal) ![]const Proposal {
    if (recalled.len == 0) return own;
    var out: std.ArrayList(Proposal) = .empty;
    errdefer out.deinit(a);
    try out.ensureTotalCapacity(a, own.len);
    out.appendSliceAssumeCapacity(own);
    for (recalled) |r| {
        if (seen(own, r.tokens)) continue;
        try out.append(a, r);
    }
    return out.toOwnedSlice(a);
}

fn ranked(trunk: Trunk, level: usize, t: u32) bool {
    if (level >= trunk.others.len) return false;
    return std.mem.indexOfScalar(u32, &trunk.others[level], t) != null;
}

fn heavier(ps: []const Proposal, a: usize, b: usize) bool {
    return ps[a].weight > ps[b].weight;
}

/// The draft under `parent` already carrying `token`, if the trie has one.
fn child(tokens: []const u32, parents: []const i32, first: usize, parent: i32, token: u32) ?i32 {
    for (tokens, parents, 0..) |t, p, k| if (p == parent and t == token) return @intCast(first + k);
    return null;
}

test "suffix candidates find what followed earlier occurrences, longest match first" {
    const gpa = std.testing.allocator;
    const ctx = [_]u32{ 1, 2, 3, 9, 8, 1, 2, 3, 7, 6, 2, 3 };
    const got = try suffixCandidates(gpa, &ctx, 4, 2, 3, 8);
    defer freeProposals(gpa, got);
    try std.testing.expectEqual(@as(usize, 2), got.len);
    try std.testing.expectEqualSlices(u32, &.{ 7, 6, 2 }, got[0].tokens);
    try std.testing.expectEqualSlices(u32, &.{ 9, 8, 1 }, got[1].tokens);
}

test "graft without a trunk keeps shared prefixes once and respects the budget" {
    const gpa = std.testing.allocator;
    const ps = [_]Proposal{ .{ .tokens = &.{ 5, 6, 7 }, .weight = 3 }, .{ .tokens = &.{ 5, 6, 9 }, .weight = 2 }, .{ .tokens = &.{4}, .weight = 1 } };
    const b = try graft(gpa, .{}, &ps, 8);
    defer b.deinit(gpa);
    try std.testing.expectEqualSlices(u32, &.{ 5, 6, 7, 9, 4 }, b.tokens);
    try std.testing.expectEqualSlices(i32, &.{ -1, 0, 1, 1, -1 }, b.parents);
    const small = try graft(gpa, .{}, &ps, 3);
    defer small.deinit(gpa);
    try std.testing.expectEqualSlices(u32, &.{ 5, 6, 7 }, small.tokens);
}

test "graft extends the head's chain and leaves it only at the head's own ranked tokens" {
    const gpa = std.testing.allocator;
    const trunk: Trunk = .{ .tokens = &.{ 5, 6 }, .others = &.{ .{ 9, 10, 11 }, .{ 12, 13, 14 } } };
    const ps = [_]Proposal{
        .{ .tokens = &.{ 5, 6, 7, 8 }, .weight = 4 }, // agrees with the chain, then extends it
        .{ .tokens = &.{ 5, 12, 3 }, .weight = 3 }, // leaves at level 1 for the head's second choice
        .{ .tokens = &.{ 9, 4 }, .weight = 2 }, // leaves at level 0 for the head's second choice
        .{ .tokens = &.{ 7, 1 }, .weight = 1 }, // a token the head did not rank: dropped
    };
    const b = try graft(gpa, trunk, &ps, 16);
    defer b.deinit(gpa);
    try std.testing.expectEqualSlices(u32, &.{ 7, 8, 12, 3, 9, 4 }, b.tokens);
    try std.testing.expectEqualSlices(i32, &.{ 1, 2, 0, 4, -1, 6 }, b.parents);
}

test "suffix candidates spill past the 64-match stack buffer identically and handle OOM cleanly" {
    const gpa = std.testing.allocator;
    // 70 occurrences of tail { 1, 2 } followed by distinct continuations force the ends stack->heap spill.
    var ctx: [70 * 3 + 2]u32 = undefined;
    for (0..70) |i| {
        ctx[i * 3] = 1;
        ctx[i * 3 + 1] = 2;
        ctx[i * 3 + 2] = @intCast(100 + i);
    }
    ctx[70 * 3] = 1;
    ctx[70 * 3 + 1] = 2;
    const got = try suffixCandidates(gpa, &ctx, 4, 2, 1, 70);
    defer freeProposals(gpa, got);
    try std.testing.expectEqual(@as(usize, 70), got.len);
    for (got, 0..) |p, idx| {
        try std.testing.expectEqual(@as(f64, 2), p.weight);
        try std.testing.expectEqualSlices(u32, &.{@as(u32, @intCast(169 - idx))}, p.tokens);
    }
    var no_remap = std.testing.FailingAllocator.init(gpa, .{ .resize_fail_index = 0 });
    try std.testing.checkAllAllocationFailures(no_remap.allocator(), struct {
        fn run(a: Allocator, c: []const u32) !void {
            const ps = try suffixCandidates(a, c, 4, 2, 2, 68);
            defer freeProposals(a, ps);
            const merged = try merge(a, ps[0..2], ps[1..4]);
            defer a.free(merged);
            const b_small = try graft(a, .{}, merged, 8);
            defer b_small.deinit(a);
            const b_large = try graft(a, .{}, ps, 72);
            defer b_large.deinit(a);
        }
    }.run, .{&ctx});
}

test "graft matches between stack fast path and >64 budget / >32 proposal heap fallback" {
    const gpa = std.testing.allocator;
    var toks: [40][2]u32 = undefined;
    var ps: [40]Proposal = undefined;
    for (&toks, &ps, 0..) |*tk, *p, i| {
        tk.* = .{ @intCast(10 + i), @intCast(200 + i) };
        p.* = .{ .tokens = tk, .weight = @floatFromInt(40 - i), .recalled = (i % 2) == 1 };
    }
    const zero = try graft(gpa, .{}, &ps, 0);
    defer zero.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), zero.tokens.len);

    const b64 = try graft(gpa, .{}, &ps, 64);
    defer b64.deinit(gpa);
    const b70 = try graft(gpa, .{}, &ps, 70);
    defer b70.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 64), b64.tokens.len);
    try std.testing.expectEqual(@as(usize, 70), b70.tokens.len);
    try std.testing.expectEqualSlices(u32, b64.tokens, b70.tokens[0..64]);
    try std.testing.expectEqualSlices(i32, b64.parents, b70.parents[0..64]);
    try std.testing.expectEqualSlices(bool, b64.recalled, b70.recalled[0..64]);
}
