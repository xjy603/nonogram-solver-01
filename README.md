# Nonogram solver

A nonogram (paint-by-numbers) solver written for make.fun's
"Build the best nonogram solver" bounty. `main.ts` is the whole entry:
it reads every instance under `/input/<id>/puzzle.txt` and writes
`/output/<id>/solution.txt`.

## How it works

- **Exact line deduction by DP.** For each row and column, a dynamic
  program over block placements (forward/backward reachability) decides
  which cells are filled or empty in every consistent placement of the
  line's clue. Deductions propagate across rows and columns to a fixed
  point.
- **Probing.** When propagation stalls, unknown cells are tested: if
  assuming a value leads to a contradiction, the opposite is forced.
- **Search.** Depth-first search with propagation at every node,
  branching on the most constrained unknown cell (fewest other unknowns
  in its row plus column), with probing near the root.
- **Deterministic budgets.** All effort is budgeted in search nodes and
  probe trials — never wall-clock time — and one node pool is shared by
  the whole set of instances, split in proportion to area. Two runs on
  the same input therefore write byte-identical outputs, and the total
  effort is bounded in advance.

## Local run

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=<dir with i001..i010/puzzle.txt> MAKEFUN_OUTPUT_DIR=out node main.ts
```

Node 22, no dependencies.
