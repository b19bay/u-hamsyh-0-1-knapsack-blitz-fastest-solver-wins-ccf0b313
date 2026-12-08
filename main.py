"""0/1 Knapsack Blitz — exact solver, fastest per case.

Dispatches per case on the four bounds the rules guarantee:
  all-fit fast path -> SWAR-packed capacity DP -> SWAR-packed value DP
  -> meet-in-the-middle (n <= 30) -> branch-and-bound safety net.
Reads /input/<id>.in, writes /output/<id>.out. Stdlib only, no stdin/stdout.
"""

import os

LIMIT = 2000000


def cap_dp(items, W, bits=64):
    """Max value, capacity W, via SWAR-packed DP over capacities.

    dp is one big int: lane w (bits wide) holds the best value for
    capacity w. One big-int shift+add updates every lane at once; the
    lane-wise max uses the guard-bit SWAR compare. The caller picks
    bits = (2*tv).bit_length() + 1, so every lane value stays below
    2**(bits-1): dp lanes hold at most tv, and dp+val at most 2*tv.
    Smaller lanes mean proportionally smaller big ints, so every
    operation is faster; 48-bit lanes are the old fixed choice and
    64-bit lanes the fallback for out-of-spec huge totals.
    """
    lanes = W + 1
    lane_mask = (1 << bits) - 1
    mask = (1 << (lanes * bits)) - 1
    ones = mask // lane_mask
    h = ones << (bits - 1)
    dp = 0
    for wt, val in items:
        rep = val * ones
        cand = ((dp + rep) << (wt * bits)) & mask
        # Lane-wise max via guard bits. cand's guard bits are provably 0
        # (lane values stay below 2**(bits - 1)), so no & nmask is needed.
        t = (dp | h) - cand
        ge = (t & h) >> (bits - 1)
        m = (ge << bits) - ge
        dp = cand ^ ((dp ^ cand) & m)
    return (dp >> (W * bits)) & lane_mask


def val_dp(items, W, total_v, tw):
    """Max value, via SWAR-packed DP over values (min weight per value).

    dp is one big int: lane v (bits wide) holds the minimum weight achieving
    exactly value v (INF when unachievable). The answer is the
    highest lane whose weight is at most W, found with one SWAR compare.
    Lane width is chosen from the total weight tw: INF = 2**B with
    B = tw.bit_length() (so INF > tw >= any real lane weight), and
    bits = B + 2, so every lane value — a real weight (<= tw), or
    INF + one item weight — stays below 2**(bits-1) and the guard-bit
    compare is exact. Smaller lanes mean proportionally smaller big ints.
    """
    B = tw.bit_length()
    INF = 1 << B
    bits = B + 2
    lane_mask = (1 << bits) - 1
    lanes = total_v + 1
    mask = (1 << (lanes * bits)) - 1
    ones = mask // lane_mask
    h = ones << (bits - 1)
    inf_rep = INF * ones
    dp = inf_rep & ~lane_mask
    for wt, val in items:
        rep = wt * ones
        shifted = dp << (val * bits)
        fill = inf_rep & ((1 << (val * bits)) - 1)
        cand = ((shifted | fill) + rep) & mask
        # Lane-wise min via guard bits. cand's guard bits are provably 0
        # (lane weights stay below 2**(bits - 1)), so no & nmask is needed.
        t = (dp | h) - cand
        less = ((~t) & h) >> (bits - 1)
        m = (less << bits) - less
        dp = cand ^ ((dp ^ cand) & m)
    repw = (W + 1) * ones
    # repw's guard bits are 0 (W + 1 < 2**(bits - 1)), so no & nmask needed.
    t = (dp | h) - repw
    m = (~t) & h
    return (m.bit_length() - 1 - (bits - 1)) // bits


def mitm(items, W):
    """Meet in the middle for n <= 30: split, enumerate, sort + prefix max."""
    import bisect

    half = len(items) // 2
    right = items[half:]
    r = [(0, 0)]
    for wt, val in right:
        r += [(w + wt, v + val) for w, v in r if w + wt <= W]
    r.sort()
    rw = []
    rv = []
    best = -1
    for w, v in r:
        if v > best:
            best = v
            rw.append(w)
            rv.append(v)
    ans = 0
    left = items[:half]
    l = [(0, 0)]
    for wt, val in left:
        l += [(w + wt, v + val) for w, v in l if w + wt <= W]
    for w, v in l:
        i = bisect.bisect_right(rw, W - w) - 1
        if i >= 0:
            tot = v + rv[i]
            if tot > ans:
                ans = tot
    return ans


def branch_bound(items, W):
    """Safety net: exact branch and bound with a fractional upper bound.

    The rules guarantee every case meets a bound above, so this should
    never run; it is here so an out-of-spec case still gets an exact answer.
    The density sort and the fractional bound are both integer-exact, so
    the bound is a provable upper bound (no float error, and weight-0
    items sort first instead of dividing by zero).
    """
    from functools import cmp_to_key

    def _denser(a, b):
        # Negative when a sorts before b: a has the higher value density.
        return b[1] * a[0] - a[1] * b[0]

    items = sorted(items, key=cmp_to_key(_denser))
    n = len(items)
    best = [0]
    stack = [(0, 0, 0)]
    while stack:
        i, w, v = stack.pop()
        if v > best[0]:
            best[0] = v
        if i >= n:
            continue
        rem = W - w
        bound = v
        cap = rem
        for j in range(i, n):
            wj, vj = items[j]
            if wj <= cap:
                bound += vj
                cap -= wj
            else:
                bound += (vj * cap) // wj + 1
                break
        if bound <= best[0]:
            continue
        wt, val = items[i]
        if w + wt <= W:
            stack.append((i + 1, w + wt, v + val))
        stack.append((i + 1, w, v))
    return best[0]


def solve_case(items, W, tw, tv):
    if not items:
        return 0
    if tw <= W:
        return tv
    n = len(items)
    # Lane width follows the data, not a fixed constant: cap_dp lanes
    # need only (2*tv).bit_length() + 1 bits (dp <= tv, dp + val <= 2*tv,
    # both below 2**(bits-1)); in-spec tv is at most ~2e13, so bits is
    # at most 47 — never wider than the old fixed 48. val_dp sizes its
    # own lanes from tw (see val_dp). 64-bit lanes remain the fallback
    # only for out-of-spec huge totals (tv >= 2**46).
    bits = (2 * tv).bit_length() + 1 if tv > 0 else 8
    if bits > 48 and tv >= (1 << 46):
        bits = 64
    if n * W <= LIMIT and n * tv <= LIMIT:
        if W <= tv:
            return cap_dp(items, W, bits)
        return val_dp(items, W, tv, tw)
    if n * W <= LIMIT:
        return cap_dp(items, W, bits)
    if n * tv <= LIMIT:
        return val_dp(items, W, tv, tw)
    if n <= 30:
        return mitm(items, W)
    return branch_bound(items, W)


def main():
    # The harness mounts the input/output dirs at /input and /output inside
    # a container; outside one (the kit's process driver) it hands them over
    # as MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR instead. Read the env vars
    # with the container paths as fallback, exactly as the kit's reference
    # program does.
    input_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    output_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    names = sorted(x for x in os.listdir(input_dir) if x.endswith('.in'))
    name = names[0]
    with open(input_dir + '/' + name, 'rb') as f:
        data = f.read()
    nums = list(map(int, data.split()))
    t = nums[0]
    idx = 1
    out = []
    for _ in range(t):
        n = nums[idx]
        W = nums[idx + 1]
        idx += 2
        usable = []
        tw = 0
        tv = 0
        for _ in range(n):
            w = nums[idx]
            v = nums[idx + 1]
            idx += 2
            if w <= W and v > 0:
                usable.append((w, v))
                tw += w
                tv += v
        out.append(str(solve_case(usable, W, tw, tv)))
    outname = name[:-3] + '.out' if name.endswith('.in') else name + '.out'
    with open(output_dir + '/' + outname, 'w') as f:
        f.write('\n'.join(out) + '\n')


main()
