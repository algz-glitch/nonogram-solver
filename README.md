# nonogram-solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/algz-glitch/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/algz-glitch/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram solver in TypeScript (Node 22, no dependencies), built for the
make.fun bounty **nonogram-solver-01-run-20261202**. `main.ts` answers a
whole set of 10 puzzles in one run: it reads each `puzzle.txt` under
`MAKEFUN_INPUT_DIR` and writes `solution.txt` under `MAKEFUN_OUTPUT_DIR`.

How it solves:

- Exact line deduction by dynamic programming: for every row and column, a
  forward and a backward feasibility table over block placements decides,
  for each cell, whether any consistent placement fills it and whether any
  leaves it empty. (Verified against brute-force placement enumeration on
  thousands of random lines.)
- Constraint propagation between rows and columns to a fixed point, seeded
  incrementally from the cells a search step changed.
- Depth-first search that branches on the line with the fewest consistent
  placements (counted exactly by a second DP), trying whole-line
  placements when there are few, and otherwise branching on the most
  informative cell of that line, majority value first.
- Deterministic by construction: the search is bounded by a fixed node
  budget (900 nodes per puzzle), never by a clock, and every tie is broken
  by scan order — two runs on the same input write byte-identical output.

Local result on the kit's practice set (own validator, every output grid
checked against every row and column clue): 5 of 10 puzzles solved — all
four small/medium ones and one of the 40–50 tier — in about 50 seconds of
wall time for the whole set. The largest random instances (60–70 a side)
are the known bottleneck: line propagation alone decides almost nothing on
them, and the remaining puzzles exhaust the node budget and fall back to a
format-valid partial grid.
