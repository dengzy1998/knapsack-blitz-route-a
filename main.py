"""Exact 0/1 knapsack batch solver (make.fun Knapsack Blitz, route A).

Reads the only file in /input and writes the matching file in /output.
Per case an adaptive dispatcher picks the cheapest exact method:

* all usable items fit            -> plain sum
* branch-and-bound (density order, fractional-knapsack upper bound
  from prefix sums + bisect)      -> centrepiece; wins on most
                                     random / weakly correlated cases
* meet-in-the-middle              -> moderate n with huge weights/values
* DP over capacities / over values-> guaranteed fallback; the rules
                                     bound every case so at least one
                                     of these (or MITM / all-fit) is fast

Branch-and-bound runs under a node budget sized from the fallback
cost: if it does not finish inside the budget, the dispatcher falls
back to the cheapest guaranteed method, so exactness never depends
on the bound being strong for a particular instance.
"""

import os
from bisect import bisect_right
from functools import cmp_to_key
from itertools import accumulate


def solve_capacity_dp(pairs, capacity):
    """Classic DP over capacities; slice/map keeps the inner loop in C."""
    if capacity <= 256:
        # Small table: slice allocation costs more than a plain loop.
        dp = [0] * (capacity + 1)
        for weight, value in pairs:
            for room in range(capacity, weight - 1, -1):
                candidate = dp[room - weight] + value
                if candidate > dp[room]:
                    dp[room] = candidate
        return dp[capacity]
    dp = [0] * (capacity + 1)
    reached = 0  # largest weight reachable with the items seen so far
    for weight, value in pairs:
        top = reached + weight
        if top > capacity:
            top = capacity
        # One zip pass beats slice+map: dp[c] = max(dp[c], dp[c-weight]+value)
        dp[weight : top + 1] = [
            cell if cell >= before + value else before + value
            for cell, before in zip(dp[weight : top + 1], dp)
        ]
        if top > reached:
            # Capacities past the old reach were still 0; the best
            # value there is at least the best within the old reach.
            floor = dp[reached]
            dp[reached + 1 : top + 1] = [
                cell if cell >= floor else floor
                for cell in dp[reached + 1 : top + 1]
            ]
        reached = top
    return dp[capacity]


def solve_value_dp(pairs, capacity, total_value):
    """DP over values: dp[v] = lightest weight achieving value v."""
    if total_value <= 256:
        unreachable = capacity + 1
        dp = [unreachable] * (total_value + 1)
        dp[0] = 0
        for weight, value in pairs:
            for total in range(total_value, value - 1, -1):
                candidate = dp[total - value] + weight
                if candidate < dp[total]:
                    dp[total] = candidate
        for value in range(total_value, -1, -1):
            if dp[value] <= capacity:
                return value
        return 0
    unreachable = capacity + 1  # any weight above capacity is useless
    dp = [unreachable] * (total_value + 1)
    dp[0] = 0
    reached = 0
    for weight, value in pairs:
        top = reached + value
        dp[value : top + 1] = [
            cell if cell <= before + weight else before + weight
            for cell, before in zip(dp[value : top + 1], dp)
        ]
        reached = top
    for value in range(total_value, -1, -1):
        if dp[value] <= capacity:
            return value
    return 0


def _subset_sums(pairs):
    """All subset (weight, value) sums by iterative doubling, sorted."""
    subsets = [(0, 0)]
    for weight, value in pairs:
        subsets += [(w + weight, v + value) for w, v in subsets]
    subsets.sort()
    return subsets


def solve_meet_in_middle(pairs, capacity):
    """Split in half; combine via prefix-max values and bisect.

    The right half stays as sorted weights with prefix-max values
    (accumulate in C), so a bisect answers the best right value for
    any remaining room.  The left half is pruned to its Pareto
    frontier first, which is usually far smaller than 2^(n/2).
    """
    half = len(pairs) // 2
    left = _subset_sums(pairs[:half])
    right = _subset_sums(pairs[half:])
    right_weights = [weight for weight, _ in right]
    right_best = list(accumulate((value for _, value in right), max))

    left_best = list(accumulate((value for _, value in left), max))
    frontier = [
        (weight, best)
        for (weight, _), best, before in zip(
            left, left_best, [-1, *left_best[:-1]]
        )
        if best > before and weight <= capacity
    ]

    best = 0
    for weight, value in frontier:
        pos = bisect_right(right_weights, capacity - weight) - 1
        candidate = value + right_best[pos]
        if candidate > best:
            best = candidate
    return best


def _density_order(pairs):
    """Sort by value/weight descending, exactly.

    A float key is fast; afterwards adjacent pairs are checked with
    exact cross-multiplication and, if float rounding misordered any
    near-equal densities, the sort is redone with an exact comparator.
    Exact order matters: the fractional bound is only an upper bound
    when items are in true density order.
    """
    pairs.sort(key=lambda pair: pair[1] / pair[0], reverse=True)
    for i in range(len(pairs) - 1):
        w1, v1 = pairs[i]
        w2, v2 = pairs[i + 1]
        if v1 * w2 < v2 * w1:
            pairs.sort(
                key=cmp_to_key(
                    lambda a, b: (b[1] * a[0] > a[1] * b[0])
                    - (b[1] * a[0] < a[1] * b[0])
                )
            )
            break
    return pairs


def solve_branch_and_bound(pairs, capacity, node_budget, hint=0):
    """DFS branch-and-bound with a fractional-knapsack upper bound.

    Returns the exact optimum, or None if the node budget runs out
    (the caller then falls back to a guaranteed method).  `hint` is a
    proven lower bound on the optimum from a caller (core fixing).
    """
    ordered = _density_order(list(pairs))
    weights = [pair[0] for pair in ordered]
    values = [pair[1] for pair in ordered]
    n = len(ordered)
    prefix_weight = [0, *accumulate(weights)]
    prefix_value = [0, *accumulate(values)]

    # Incumbent: greedy by density, and the best single item that
    # fits (core recursion can hand us items heavier than capacity).
    best = max(
        (value for weight, value in ordered if weight <= capacity), default=0
    )
    if hint > best:
        best = hint
    greedy_weight = 0
    greedy_value = 0
    taken = [False] * n
    for index, (weight, value) in enumerate(ordered):
        if greedy_weight + weight <= capacity:
            greedy_weight += weight
            greedy_value += value
            taken[index] = True
    if greedy_value > best:
        best = greedy_value

    if n <= 1000:
        # Two more cheap greedies: lightest first (wins when value is
        # mostly a per-item bonus) and most valuable first.
        for ranking in (sorted(pairs), sorted(pairs, key=lambda p: -p[1])):
            room = capacity
            total = 0
            for weight, value in ranking:
                if weight <= room:
                    room -= weight
                    total += value
            if total > best:
                best = total
        # Drop-one-refill: remove each greedy item in turn and refill
        # the freed room from the items greedy skipped.  On correlated
        # instances this closes most of the greedy gap, which is what
        # makes the fractional bound prune hard.  Bounded work only.
        taken_count = sum(taken)
        if taken_count * (n - taken_count) <= 20000:
            skipped = [i for i in range(n) if not taken[i]]
            for drop in range(n):
                if not taken[drop]:
                    continue
                room = capacity - (greedy_weight - weights[drop])
                total = greedy_value - values[drop]
                for index in skipped:
                    if weights[index] <= room:
                        room -= weights[index]
                        total += values[index]
                if total > best:
                    best = total

    # Reduced-cost core fixing.  In the fractional (LP) optimum the
    # density-ordered prefix is taken whole and the break item is
    # split at density lambda.  Flipping any other item away from its
    # LP status lowers the LP bound by at least |value - lambda *
    # weight| (refilling freed room can earn at most lambda per unit
    # weight, and making room costs at least lambda per unit).  When
    # that penalty exceeds the gap between the LP bound and the
    # incumbent, no solution flipping the item can beat the incumbent,
    # so the item is fixed and only the remaining core is searched.
    # This collapses strongly correlated instances, where the plain
    # bound is weak but most items are far from the break density.
    reach = bisect_right(prefix_weight, capacity, 0, n + 1) - 1
    if reach < n:
        lam = values[reach] / weights[reach]
        upper = prefix_value[reach] + (capacity - prefix_weight[reach]) * lam
        slack = upper - best - 0.9  # margin absorbs float rounding
        if slack >= 0:
            core = []
            fixed_weight = 0
            fixed_value = 0
            for index in range(n):
                penalty = values[index] - lam * weights[index]
                if index < reach and penalty > slack:
                    fixed_weight += weights[index]
                    fixed_value += values[index]
                elif index > reach and -penalty > slack:
                    pass  # fixed out
                else:
                    core.append(ordered[index])
            if len(core) < n:
                if not core:
                    return fixed_value if fixed_value > best else best
                reduced = solve_branch_and_bound(
                    core,
                    capacity - fixed_weight,
                    node_budget,
                    hint=best - fixed_value,
                )
                if reduced is None:
                    return None
                return fixed_value + reduced

    # Stack of (next index, current weight, current value); the
    # include branch is pushed last so it is explored first.
    stack = [(0, 0, 0)]
    nodes = 0
    while stack:
        index, cur_weight, cur_value = stack.pop()
        nodes += 1
        if nodes > node_budget:
            return None
        room = capacity - cur_weight
        # Furthest reach of whole items from `index` within `room`.
        reach = bisect_right(prefix_weight, prefix_weight[index] + room, index, n + 1) - 1
        bound = cur_value + (prefix_value[reach] - prefix_value[index])
        if reach == n:
            if bound > best:
                best = bound
            continue
        leftover = room - (prefix_weight[reach] - prefix_weight[index])
        bound += leftover * values[reach] / weights[reach]
        # Integer optimum cannot beat `best` unless bound >= best + 1;
        # the small margin absorbs float rounding in the fraction.
        if bound < best + 0.999:
            continue
        stack.append((index + 1, cur_weight, cur_value))
        weight = weights[index]
        if weight <= room:
            stack.append((index + 1, cur_weight + weight, cur_value + values[index]))
    return best


def _trim_same_weight(pairs, capacity):
    """Keep only the most valuable copies of each weight.

    At most capacity // w items of weight w can ever be taken, so any
    further copies are dead weight for every exact method.  This
    collapses cases like N=20,000 with W=60 to a few hundred items.
    """
    by_weight = {}
    for weight, value in pairs:
        by_weight.setdefault(weight, []).append(value)
    trimmed = []
    for weight, group_values in by_weight.items():
        keep = capacity // weight
        if len(group_values) > keep:
            group_values.sort(reverse=True)
            del group_values[keep:]
        trimmed.extend((weight, value) for value in group_values)
    return trimmed


def solve_case(raw_weights, raw_values, capacity):
    # Fast path: everything fits (weights are >= 1, so a total weight
    # within capacity also means every item is individually usable).
    if sum(raw_weights) <= capacity:
        return sum(raw_values)

    pairs = []
    total_weight = 0
    total_value = 0
    for weight, value in zip(raw_weights, raw_values):
        if weight <= capacity and value > 0:
            pairs.append((weight, value))
            total_weight += weight
            total_value += value
    if not pairs:
        return 0
    if total_weight <= capacity:
        return total_value

    n = len(pairs)
    if capacity <= 20000 and n > 1000 and n * capacity > 500000:
        pairs = _trim_same_weight(pairs, capacity)
        n = len(pairs)
        total_value = sum(value for _, value in pairs)
        if sum(weight for weight, _ in pairs) <= capacity:
            return total_value

    # Cost estimates for the guaranteed methods (huge = not viable).
    huge = 1 << 62
    capacity_cells = n * (capacity + 1) if capacity <= 4000000 else huge
    value_cells = n * (total_value + 1) if total_value <= 4000000 else huge
    mitm_subsets = (1 << ((n + 1) // 2)) if n <= 34 else huge
    # One MITM subset costs roughly 48 DP cells (tuple building, sort,
    # frontier scan), so scale it into the same units for comparisons.
    fallback_cells = min(capacity_cells, value_cells, mitm_subsets * 48)

    # Tiny DP: just run it; sorting for branch-and-bound costs more.
    if min(capacity_cells, value_cells) <= 30000:
        if capacity_cells <= value_cells:
            return solve_capacity_dp(pairs, capacity)
        return solve_value_dp(pairs, capacity, total_value)

    # Centrepiece: branch-and-bound with a budget derived from the
    # fallback cost, so wasted work stays bounded if the bound is
    # weak.  This runs before meet-in-the-middle too: on uncorrelated
    # moderate-n cases it finishes in a handful of nodes, and the
    # small budget caps the loss on correlated ones where MITM wins.
    if n <= 4000:
        # A B&B node costs roughly eight DP cells, so this budget
        # bounds the waste at about the fallback's own cost.
        node_budget = fallback_cells // 8
        if node_budget < 8000:
            node_budget = 8000
        elif node_budget > 150000:
            node_budget = 150000
        answer = solve_branch_and_bound(pairs, capacity, node_budget)
        if answer is not None:
            return answer

    # Guaranteed fallback: cheapest of the bounded methods.
    if mitm_subsets * 48 <= min(capacity_cells, value_cells):
        return solve_meet_in_middle(pairs, capacity)
    if capacity_cells <= value_cells:
        return solve_capacity_dp(pairs, capacity)
    return solve_value_dp(pairs, capacity, total_value)


def solve_batch(data):
    numbers = list(map(int, data.split()))
    if not numbers:
        return b""
    cases = numbers[0]
    pos = 1
    answers = []
    for _ in range(cases):
        count = numbers[pos]
        capacity = numbers[pos + 1]
        pos += 2
        end = pos + 2 * count
        raw_weights = numbers[pos:end:2]
        raw_values = numbers[pos + 1 : end : 2]
        pos = end
        answers.append(str(solve_case(raw_weights, raw_values, capacity)))
    return ("\n".join(answers) + "\n").encode()


def main():
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as handle:
            data = handle.read()
        out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
        os.makedirs("/output", exist_ok=True)
        with open("/output/" + out_name, "wb") as handle:
            handle.write(solve_batch(data))
    else:
        # Local use only: the grader always mounts /input.
        import sys

        sys.stdout.buffer.write(solve_batch(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
