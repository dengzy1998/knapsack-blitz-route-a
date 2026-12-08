"""Local tests: brute-force correctness + hidden-test-shaped timings."""

import random
import time

from main import (
    solve_batch,
    solve_capacity_dp,
    solve_case,
    solve_meet_in_middle,
    solve_value_dp,
)


def brute(weights, values, capacity):
    best = 0
    for mask in range(1 << len(weights)):
        w = v = 0
        for i in range(len(weights)):
            if mask >> i & 1:
                w += weights[i]
                v += values[i]
        if w <= capacity and v > best:
            best = v
    return best


def check_random(trials, seed, style):
    rng = random.Random(seed)
    for trial in range(trials):
        n = rng.randint(0, 16)
        if style == "small":
            weights = [rng.randint(1, 40) for _ in range(n)]
            values = [rng.randint(0, 100) for _ in range(n)]
            capacity = rng.randint(0, 60)
        elif style == "huge":
            weights = [rng.randint(1, 10**12) for _ in range(n)]
            values = [rng.randint(0, 10**9) for _ in range(n)]
            capacity = rng.randint(0, 10**13)
        elif style == "correlated":
            weights = [rng.randint(1, 4000) for _ in range(n)]
            values = [w + 800 + rng.randint(-5, 5) for w in weights]
            capacity = rng.randint(0, 8000)
        elif style == "equal":
            weights = [rng.choice([3, 7]) for _ in range(n)]
            values = [rng.choice([0, 5, 5, 9]) for _ in range(n)]
            capacity = rng.randint(0, 30)
        else:  # tiny values, huge weights (value-DP regime)
            weights = [rng.randint(10**9, 10**12) for _ in range(n)]
            values = [rng.randint(1, 4) for _ in range(n)]
            capacity = int(sum(weights) * rng.choice([0.1, 0.3, 0.5, 0.9]))
        got = solve_case(weights, values, capacity)
        want = brute(weights, values, capacity)
        assert got == want, (style, trial, weights, values, capacity, got, want)
    print(f"random {style}: {trials} cases OK")


def batch_bytes(cases):
    lines = [str(len(cases))]
    for weights, values, capacity in cases:
        lines.append(f"{len(weights)} {capacity}")
        lines.extend(f"{w} {v}" for w, v in zip(weights, values))
    return ("\n".join(lines) + "\n").encode()


def timed(name, cases):
    data = batch_bytes(cases)
    start = time.perf_counter()
    out = solve_batch(data)
    elapsed = time.perf_counter() - start
    print(f"{name}: {elapsed*1000:.1f} ms  ({len(data)/1024:.0f} KiB in, "
          f"{len(out.splitlines())} answers)")
    return elapsed


def hidden_shaped():
    rng = random.Random(20261208)
    total = 0.0

    # 1500 small random
    cases = []
    for _ in range(1500):
        n = rng.randint(1, 12)
        cases.append(([rng.randint(1, 40) for _ in range(n)],
                      [rng.randint(0, 100) for _ in range(n)],
                      rng.randint(0, 60)))
    total += timed("1500 small", cases)

    # 3 x 15000 all fit
    cases = []
    for mode in range(3):
        weights = [rng.randint(1, 10**12) for _ in range(15000)]
        values = [rng.randint(0, 10**9) for _ in range(15000)]
        if mode == 0:
            cap = sum(weights)
        elif mode == 1:
            cap = 10**18
        else:
            cap = 9 * 10**11
            weights = weights[:10000] + [rng.randint(cap + 1, 10**12)
                                         for _ in range(5000)]
            # usable items must all fit: shrink usable weights
            weights = [min(w, 10**7) for w in weights[:10000]] + weights[10000:]
        cases.append((weights, values, cap))
    total += timed("3x15000 all-fit", cases)

    # N=20000 W=4000, 250 usable
    weights = [rng.randint(1, 4000) for _ in range(250)] + \
              [rng.randint(4001, 10**12) for _ in range(19750)]
    values = [rng.randint(0, 10**9) for _ in range(20000)]
    total += timed("20000/4000 sparse", [(weights, values, 4000)])

    # 40 mixed
    cases = []
    for _ in range(10):
        n = rng.randint(40, 80)
        cases.append(([rng.randint(1, 500) for _ in range(n)],
                      [rng.randint(0, 10**6) for _ in range(n)],
                      rng.randint(200, 500)))
    for _ in range(10):
        n = rng.randint(40, 80)
        cases.append(([rng.randint(10**8, 10**12) for _ in range(n)],
                      [rng.randint(0, 10) for _ in range(n)],
                      rng.randint(10**11, 10**13)))
    for _ in range(10):
        n = rng.randint(12, 26)
        weights = [rng.randint(10**10, 10**12) for _ in range(n)]
        cases.append((weights, [rng.randint(0, 10**9) for _ in range(n)],
                      int(sum(weights) * 0.5)))
    for _ in range(10):
        n = rng.randint(50, 300)
        weights = [rng.randint(1, 10**12) for _ in range(n)]
        cases.append((weights, [rng.randint(0, 10**9) for _ in range(n)],
                      10**18))
    total += timed("40 mixed", cases)

    # MITM 26/28/30, one value ~ weight/1000
    cases = []
    for n in (26, 28, 30):
        weights = [rng.randint(10**11, 10**12) for _ in range(n)]
        if n == 28:
            values = [w // 1000 + rng.randint(0, 10**6) for w in weights]
        else:
            values = [rng.randint(10**8, 10**9) for _ in range(n)]
        cases.append((weights, values, int(sum(weights) * rng.uniform(0.4, 0.6))))
    total += timed("MITM 26/28/30", cases)

    # N=150 W=8000 correlated
    weights = [rng.randint(1, 4000) for _ in range(150)]
    values = [w + 800 + rng.randint(-5, 5) for w in weights]
    total += timed("150 correlated", [(weights, values, 8000)])

    # N=20000 W=60
    weights = [rng.randint(1, 60) for _ in range(20000)]
    values = [rng.randint(0, 10**9) for _ in range(20000)]
    total += timed("20000 W=60", [(weights, values, 60)])

    # 20 cases N80-120 W500-800 (practice shape)
    cases = []
    for _ in range(20):
        n = rng.randint(80, 120)
        cap = rng.randint(500, 800)
        cases.append(([rng.randint(1, cap // 2) for _ in range(n)],
                      [rng.randint(0, 10**6) for _ in range(n)], cap))
    total += timed("20 practice-shape", cases)

    # 2 cases N=500 values 1-4
    cases = []
    for _ in range(2):
        weights = [rng.randint(10**9, 10**12) for _ in range(500)]
        values = [rng.randint(1, 4) for _ in range(500)]
        cases.append((weights, values, int(sum(weights) * 0.3)))
    total += timed("2x500 tiny values", cases)

    print(f"TOTAL synthetic hidden-shaped: {total*1000:.1f} ms")


def check_medium():
    """Cross-check the dispatcher against DP/MITM on medium cases.

    Small brute-force cases take the tiny-DP path and never exercise
    branch-and-bound core fixing; these shapes do.
    """
    rng = random.Random(424242)
    for trial in range(60):
        n = rng.randint(40, 130)
        cap = rng.randint(200, 900)
        weights = [rng.randint(1, cap) for _ in range(n)]
        values = [rng.randint(0, 10**6) for _ in range(n)]
        pairs = [(w, v) for w, v in zip(weights, values) if v > 0]
        assert solve_case(weights, values, cap) == solve_capacity_dp(pairs, cap), trial
    for trial in range(30):
        n = rng.randint(80, 160)
        weights = [rng.randint(1, 4000) for _ in range(n)]
        values = [w + 800 + rng.randint(-5, 5) for w in weights]
        pairs = list(zip(weights, values))
        assert solve_case(weights, values, 8000) == solve_capacity_dp(pairs, 8000), trial
    for trial in range(20):
        n = rng.randint(24, 30)
        weights = [rng.randint(10**11, 10**12) for _ in range(n)]
        if trial % 2:
            values = [w // 1000 + rng.randint(0, 10**6) for w in weights]
        else:
            values = [rng.randint(10**8, 10**9) for _ in range(n)]
        cap = int(sum(weights) * rng.uniform(0.35, 0.65))
        pairs = list(zip(weights, values))
        assert solve_case(weights, values, cap) == solve_meet_in_middle(pairs, cap), trial
    for trial in range(20):
        n = rng.randint(100, 500)
        weights = [rng.randint(10**9, 10**12) for _ in range(n)]
        values = [rng.randint(1, 4) for _ in range(n)]
        cap = int(sum(weights) * 0.3)
        pairs = list(zip(weights, values))
        assert solve_case(weights, values, cap) == solve_value_dp(
            pairs, cap, sum(values)
        ), trial
    print("medium cross-checks: 130 cases OK")


if __name__ == "__main__":
    for style in ("small", "huge", "correlated", "equal", "tiny-values"):
        check_random(300, hash(style) & 0xFFFF, style)
    check_medium()
    hidden_shaped()
