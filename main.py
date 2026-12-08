"""Exact 0/1 knapsack batch solver.

Reads the single batch file in /input and writes one answer per case to
the matching file in /output.  Per case it picks the cheapest exact
method for that case's shape:

* everything usable fits        -> sum of values
* small capacity                -> DP over capacities
* small total value             -> DP over values (min weight per value)
* few items                     -> meet in the middle
* otherwise                     -> Pareto frontier of (weight, value)

Both DPs pack one 64-bit field per cell into a Python big integer and
update every cell at once with SWAR (SIMD within a register) arithmetic,
which runs in C.  Field values stay below 2**60 (answers are at most
about 2e13; capped weights at most 1e18 + 1), so setting the top bit of
each field makes a parallel subtraction borrow-free and its top bits
give a per-field comparison mask.
"""

import os
from bisect import bisect_right

FIELD = 64
TOP = 1 << 63
ALLONES = (1 << 64) - 1


def _repunit(fields):
    """Integer with a 1 in the low bit of each of `fields` 64-bit fields."""
    if fields == 1:
        return 1
    # (2**(64*fields) - 1) // (2**64 - 1), computed by doubling.
    r = 1
    built = 1
    while built < fields:
        take = built if built * 2 <= fields else fields - built
        r |= r << (FIELD * take) if take == built else ((1 << (FIELD * take)) - 1) // ALLONES << (FIELD * built)
        built += take
    return r


def _capacity_dp(items, cap):
    fields = cap + 1
    rep = _repunit(fields)
    guard = rep << 63
    limit = (1 << (FIELD * fields)) - 1
    dp = 0
    for w, v in items:
        shift = FIELD * w
        cand = ((dp << shift) + v * rep) & limit & (-1 << shift)
        ge = ((dp | guard) - cand) & guard          # top bit set where dp >= cand
        mask = (ge >> 63) * ALLONES                  # expand to full fields
        dp = (dp & mask) | (cand & ~mask)
    return (dp >> (FIELD * cap)) & ALLONES


def _value_dp(items, cap, total_value):
    fields = total_value + 1
    rep = _repunit(fields)
    guard = rep << 63
    limit = (1 << (FIELD * fields)) - 1
    inf = cap + 1
    dp = inf * rep
    dp &= ~ALLONES                                   # dp[0] = 0
    for w, v in items:
        shift = FIELD * v
        cand = ((dp << shift) + w * rep) & limit
        ge = ((dp | guard) - cand) & guard          # top bit set where dp >= cand
        mask = (ge >> 63) * ALLONES & (-1 << shift)  # fields below v are invalid
        dp = (cand & mask) | (dp & ~mask)
    from array import array

    cells = array("Q")
    cells.frombytes(dp.to_bytes(8 * fields, "little"))
    for value in range(total_value, -1, -1):
        if cells[value] <= cap:
            return value
    return 0


def _meet_in_middle(items, cap):
    half = len(items) // 2
    left, right = items[:half], items[half:]

    def subsets(part):
        pairs = [(0, 0)]
        for w, v in part:
            pairs += [(pw + w, pv + v) for pw, pv in pairs if pw + w <= cap]
        return pairs

    right_pairs = subsets(right)
    right_pairs.sort(key=lambda p: (p[0], -p[1]))
    weights = []
    best_values = []
    best = -1
    for w, v in right_pairs:
        if v > best:
            best = v
            weights.append(w)
            best_values.append(v)
    answer = best if best > 0 else 0
    for w, v in subsets(left):
        idx = bisect_right(weights, cap - w) - 1
        if idx >= 0:
            total = v + best_values[idx]
            if total > answer:
                answer = total
    return answer


def _pareto(items, cap):
    frontier = [(0, 0)]                              # weight asc, value strictly asc
    for w, v in items:
        shifted = [(fw + w, fv + v) for fw, fv in frontier if fw + w <= cap]
        merged = []
        i = j = 0
        best = -1
        while i < len(frontier) or j < len(shifted):
            if j == len(shifted) or (i < len(frontier) and frontier[i][0] < shifted[j][0]):
                pair = frontier[i]
                i += 1
            elif i == len(frontier) or shifted[j][0] < frontier[i][0]:
                pair = shifted[j]
                j += 1
            else:
                pair = frontier[i] if frontier[i][1] >= shifted[j][1] else shifted[j]
                i += 1
                j += 1
            if pair[1] > best:
                best = pair[1]
                merged.append(pair)
        frontier = merged
    return frontier[-1][1]


def _prune_by_weight(items, cap):
    """For a small capacity keep, per weight, only as many of the most
    valuable items as could ever fit together."""
    groups = {}
    for w, v in items:
        groups.setdefault(w, []).append(v)
    kept = []
    for w, values in groups.items():
        room = cap // w
        if len(values) > room:
            values.sort(reverse=True)
            values = values[:room]
        kept.extend((w, v) for v in values)
    return kept


def solve_case(items, cap):
    usable = [(w, v) for w, v in items if w <= cap and v > 0]
    if not usable or cap == 0:
        return 0
    total_weight = 0
    total_value = 0
    for w, v in usable:
        total_weight += w
        total_value += v
    if total_weight <= cap:
        return total_value
    n = len(usable)
    cap_cost = n * (cap + 1)
    val_cost = n * (total_value + 1)
    if cap <= 4000 and n > 600:
        usable = _prune_by_weight(usable, cap)
        n = len(usable)
        cap_cost = n * (cap + 1)
        val_cost = n * (total_value + 1)
    if min(cap_cost, val_cost) <= 4_000_000:
        if cap_cost <= val_cost:
            return _capacity_dp(usable, cap)
        return _value_dp(usable, cap, total_value)
    if n <= 34:
        return _meet_in_middle(usable, cap)
    return _pareto(usable, cap)


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return b""
    pos = 1
    answers = []
    for _ in range(nums[0]):
        n, cap = nums[pos], nums[pos + 1]
        pos += 2
        items = [(nums[pos + 2 * i], nums[pos + 2 * i + 1]) for i in range(n)]
        pos += 2 * n
        answers.append(str(solve_case(items, cap)))
    return ("\n".join(answers) + "\n").encode()


def main():
    try:
        names = [name for name in os.listdir("/input") if name.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as handle:
            data = handle.read()
        os.makedirs("/output", exist_ok=True)
        with open("/output/" + name[:-3] + ".out", "wb") as handle:
            handle.write(solve(data))
    else:
        import sys

        sys.stdout.buffer.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
