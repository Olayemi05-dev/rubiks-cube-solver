# Rubik's Cube Solver

A six-view two-phase Rubik's Cube solver (Node 22, standard library only).

Built for a make.fun bounty: "Build the best Rubik's Cube solver, 6 December
2026". Practice score **647,940 / 1,000,000** — all 10 practice cubes solved
in 19–21 moves, beating the house baseline two-phase solver (585,405).

## Run it

Each `/input/<id>/cube.txt` holds a 54-letter facelet string (Kociemba order,
faces U, R, F, D, L, B). The program writes `/output/<id>/solution.txt` with
a whitespace-separated move string.

```sh
MAKEFUN_INPUT_DIR=<input-dir> MAKEFUN_OUTPUT_DIR=<output-dir> node main.ts
```

## Method

Phase 1 reaches the subgroup G1 = <U,D,R2,L2,F2,B2> using exact BFS pruning
tables (corner twist x edge flip, E-slice combination). Phase 2 solves inside
G1 with the ten moves U, D (any power) and R2, L2, F2, B2, again with exact
BFS pruning tables. Both phases use iterative-deepening depth-first search
(IDA*). The same cube is solved from six whole-cube rotations and the best
total over all views is kept, with moves mapped back to the original
orientation. All budgets are node counts, never the wall clock, so two
executions produce byte-identical output.
