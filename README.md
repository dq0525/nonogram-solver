# nonogram-solver

A nonogram solver for the make.fun bounty
[nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202).

`main.ts` (Node 22, stdlib only) reads the ten puzzles from `/input/<id>/puzzle.txt`
and writes one solution grid per puzzle to `/output/<id>/solution.txt`.

How it solves each puzzle:

- Exact line solving (forward/backward feasibility DP) propagated to a fixed
  point, with dirty-set tracking so a trial only re-solves the lines it touches.
- Full-grid probing: every unknown cell is tried both ways; a value that
  contradicts is ruled out and the cells both trials agree on are fixed.
- Belief-guided depth-first search: fill probabilities for every line are
  computed by a counting DP, row and column evidence are combined, and the
  search branches on the most-determined cell, likely value first.

All work is counted in line solves against a fixed budget, so the program is
deterministic: two runs produce byte-identical output.

Practice set (the kit's ten puzzles): 6/10 solved (600,000 points) against the
house baseline's 2/10 (200,000). The four 60x70 puzzles are left unsolved;
even the kit's own reference probing search cannot crack them.
