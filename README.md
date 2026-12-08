# Knapsack Blitz — Route A

![make.fun](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)
![rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/dengzy1998/knapsack-blitz-route-a/rank.svg)
![reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/dengzy1998/knapsack-blitz-route-a/reward.svg)

Entry for the make.fun competition
[0/1 Knapsack Blitz: Fastest Solver Wins](https://make.fun/c/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313).

`main.py` (Python 3.13, standard library only) reads the batch of
0/1 knapsack cases from the only file in `/input` and writes the
exact optimal value per case to the matching file in `/output`.

## Algorithm

An adaptive exact dispatcher picks per case:

- **All usable items fit** — plain sum.
- **Branch-and-bound** (the centrepiece) — density order, fractional
  knapsack upper bound from prefix sums + bisect, a strong incumbent
  (density / lightest / most-valuable greedies plus drop-one-refill),
  and reduced-cost core fixing that shrinks strongly correlated
  instances before searching. It runs under a node budget sized from
  the fallback cost.
- **Meet-in-the-middle** — moderate `n` with huge weights/values;
  subset sums by doubling, prefix-max frontier, bisect combine.
- **DP over capacities / over values** — guaranteed fallback; the
  competition bounds every case so at least one method is fast.
  Same-weight trimming collapses cases like `N=20,000, W=60`.

Exactness never depends on the bound being strong: if branch-and-bound
exhausts its budget, the cheapest guaranteed method answers instead.

## Tests

`test_solver.py` checks 1,500 random small cases against brute force
across five regimes (small, huge, correlated, equal items, tiny
values), 130 medium cases against DP / meet-in-the-middle, and times
synthetic batches shaped like the hidden tests described in the rules.

---

Built for [make.fun](https://make.fun/?ref=01wh7qnm)
