import os
from bisect import bisect_right

# 0/1 knapsack, exact. Reads /input/<id>.in, writes /output/<id>.out.
# File I/O only: stdin is closed and stdout is not read by the grader.
# Python 3.13 stdlib only, no network.
#
# Every case meets one of four bounds (RULES.txt): n*W <= 2,000,000,
# n*total_value <= 2,000,000, n <= 30, or every usable item fits.
# Method per case, chosen by estimated work:
#   all-fit  -> sum of values
#   cheap DP (capacity or value, estimated ops <= 400k) -> that DP
#   n <= 30  -> Pareto frontier first, meet-in-the-middle on abort
#   otherwise -> Pareto frontier first (abort budget), cheapest DP on abort


class _AbortFrontier(Exception):
    pass


def _dp_cap(items, W):
    dp = [0] * (W + 1)
    for wt, v in items:
        for w in range(W, wt - 1, -1):
            nv = dp[w - wt] + v
            if nv > dp[w]:
                dp[w] = nv
    return dp[W]


def _dp_val(items, W, total_v):
    inf = W + 1
    dp = [inf] * (total_v + 1)
    dp[0] = 0
    for wt, v in items:
        for val in range(total_v, v - 1, -1):
            nw = dp[val - v] + wt
            if nw < dp[val]:
                dp[val] = nw
    for val in range(total_v, -1, -1):
        if dp[val] <= W:
            return val
    return 0


def _frontier(items, W, budget=250000):
    # Pareto frontier of (weight, value) pairs, weight ascending and
    # value strictly increasing. One pass per item, merging two sorted
    # lists and pruning dominated pairs. Aborts if the work grows
    # beyond budget, so a dense case falls back to a DP.
    fr = [(0, 0)]
    work = 0
    for wt, v in items:
        new = [(w + wt, val + v) for w, val in fr if w + wt <= W]
        if not new:
            continue
        work += len(fr) + len(new)
        if work > budget or len(fr) > 10000:
            raise _AbortFrontier()
        merged = []
        i = j = 0
        nf = len(fr)
        nn = len(new)
        prev = -1
        while i < nf or j < nn:
            if j >= nn or (i < nf and fr[i][0] < new[j][0]):
                w, val = fr[i]
                i += 1
            elif i >= nf or new[j][0] < fr[i][0]:
                w, val = new[j]
                j += 1
            else:
                w = fr[i][0]
                a = fr[i][1]
                b = new[j][1]
                val = a if a >= b else b
                i += 1
                j += 1
            if val > prev:
                merged.append((w, val))
                prev = val
        fr = merged
    return fr[-1][1]


def _mitm(items, W):
    n = len(items)
    half = n // 2

    def _enum(part):
        pairs = [(0, 0)]
        for wt, v in part:
            pairs += [(w + wt, val + v) for w, val in pairs if w + wt <= W]
        pairs.sort()
        pruned = []
        best = -1
        for w, val in pairs:
            if val > best:
                pruned.append((w, val))
                best = val
        return pruned

    left = _enum(items[:half])
    right = _enum(items[half:])
    rw = [w for w, _ in right]
    rv = [val for _, val in right]
    best = 0
    for w, val in left:
        i = bisect_right(rw, W - w) - 1
        if i >= 0:
            tot = val + rv[i]
            if tot > best:
                best = tot
    return best


def _solve_case(raw, W):
    usable = [(w, v) for w, v in raw if w <= W and v > 0]
    n = len(usable)
    if n == 0:
        return 0
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    # Estimated loop iterations of each DP (inner-loop length summed).
    cost_cap = n * (W + 1) - total_w if W <= 2000000 else None
    cost_val = n * (total_v + 1) - total_v if total_v <= 2000000 else None
    if n <= 30:
        try:
            return _frontier(usable, W)
        except _AbortFrontier:
            return _mitm(usable, W)
    if cost_cap is not None and cost_cap <= 400000:
        return _dp_cap(usable, W)
    if cost_val is not None and cost_val <= 400000:
        return _dp_val(usable, W, total_v)
    try:
        return _frontier(usable, W)
    except _AbortFrontier:
        pass
    if cost_cap is not None and (cost_val is None or cost_cap <= cost_val):
        return _dp_cap(usable, W)
    if cost_val is not None:
        return _dp_val(usable, W, total_v)
    return _mitm(usable, W)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = [name for name in os.listdir(in_dir) if name.endswith(".in")]
    names.sort()
    in_path = os.path.join(in_dir, names[0])
    with open(in_path, "rb") as fh:
        nums = list(map(int, fh.read().split()))
    t = nums[0]
    idx = 1
    answers = []
    for _ in range(t):
        n = nums[idx]
        W = nums[idx + 1]
        idx += 2
        raw = []
        for _ in range(n):
            raw.append((nums[idx], nums[idx + 1]))
            idx += 2
        answers.append(str(_solve_case(raw, W)))
    os.makedirs(out_dir, exist_ok=True)
    stem = names[0][:-3]
    out_path = os.path.join(out_dir, stem + ".out")
    with open(out_path, "w") as fh:
        fh.write("\n".join(answers))
        fh.write("\n")


if __name__ == "__main__":
    main()
