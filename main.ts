// Nonogram solver: exact line solving (DP) to a fixed point, bounded probing on the
// most constrained line, then depth-first search with propagation. Deterministic:
// every budget is counted in line solves, never in wall-clock time, so two runs
// on the same set write the same bytes. Node 22, standard library only.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------- line solver
// solveLine(line, clue, out): deduce every cell the clue forces on this line.
// Returns false when no placement of the blocks fits the known cells.
// Standard forward/backward feasibility DP over block placements.
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  // Prefix counts of EMPTY / FILLED cells, for O(1) segment tests.
  const preE = new Int32Array(L + 1);
  const preF = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => preE[b] - preE[a] === 0;
  const noFilled = (a, b) => preF[b] - preF[a] === 0;

  // fwd[j * (L + 1) + i]: blocks 0..j-1 fit inside [0, i).
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  // bwd[j * (L + 2) + i]: blocks j..k-1 fit inside [i, L).
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  // A cell can be empty when some split of the blocks leaves it out; it can be
  // filled when some block placement covers it. Both/neither decide the output.
  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  const canFill = new Uint8Array(L);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      for (let c = s; c < e; c++) canFill[c] = 1;
    }
  }
  for (let c = 0; c < L; c++) {
    if (!canFill[c] && !canEmpty[c]) return false;
    out[c] = canFill[c] && canEmpty[c] ? UNKNOWN : canFill[c] ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------- propagation
// propagate(p, grid, state): run the line solver over dirty lines until nothing
// moves. Returns 'solved' | 'stuck' | 'contradiction'. state carries the dirty
// sets and the work counter so callers can resume cheaply after a single guess.
function propagate(p, grid, st) {
  const W = p.width;
  const H = p.height;
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (;;) {
    let moved = false;
    for (let y = 0; y < H; y++) {
      if (!st.rowDirty[y]) continue;
      st.rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === UNKNOWN) unk++; }
      if (unk === 0) {
        // A fully known line must match its clue exactly; otherwise this
        // branch is dead even though other lines still have unknowns.
        if (!sameClue(lineClue(rowBuf), p.rows[y])) return 'contradiction';
        continue;
      }
      if (++st.work > st.budget) return 'stuck';
      if (!solveLine(rowBuf, p.rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          st.colDirty[x] = 1;
          moved = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!st.colDirty[x]) continue;
      st.colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === UNKNOWN) unk++; }
      if (unk === 0) {
        if (!sameClue(lineClue(colBuf), p.cols[x])) return 'contradiction';
        continue;
      }
      if (++st.work > st.budget) return 'stuck';
      if (!solveLine(colBuf, p.cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          st.rowDirty[y] = 1;
          moved = true;
        }
      }
    }
    if (!moved) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

function freshState(p, budget, rowDirty, colDirty) {
  return {
    budget,
    work: 0,
    rowDirty: rowDirty ?? new Uint8Array(p.height).fill(1),
    colDirty: colDirty ?? new Uint8Array(p.width).fill(1),
  };
}

// A state for a trial that changed exactly one cell: only that cell's row
// and column can have become inconsistent, so only they start dirty. This
// makes a trial cost a few line solves instead of re-solving every line,
// which is what makes probing affordable.
function trialState(p, budget, cell) {
  const rowDirty = new Uint8Array(p.height);
  const colDirty = new Uint8Array(p.width);
  rowDirty[(cell / p.width) | 0] = 1;
  colDirty[cell % p.width] = 1;
  return freshState(p, budget, rowDirty, colDirty);
}

function sameClue(a, b) {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(p, grid) {
  const W = p.width;
  const H = p.height;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), p.rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = new Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(lineClue(col), p.cols[x])) return false;
  }
  return true;
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// ---------------------------------------------------------------- beliefs
// lineFillProbs(line, clue): the probability each cell is filled, over all
// placements of the blocks consistent with the known cells. Counting DP:
// forward counts of ways to place the first j blocks, backward counts for the
// rest; a cell's probability is the share of placements covering it. Returns
// null when no placement fits (a contradiction). Counts fit in a float64
// here (at most ~1e20 ways a line), so no cap is needed.
function lineFillProbs(line, clue) {
  const L = line.length;
  const k = clue.length;
  const preE = new Int32Array(L + 1);
  const preF = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => preE[b] - preE[a] === 0;
  const noFilled = (a, b) => preF[b] - preF[a] === 0;
  const W1 = L + 1;
  const fwd = new Float64Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = fwd[j * W1 + i - 1] * (line[i - 1] !== FILLED ? 1 : 0);
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += fwd[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += fwd[(j - 1) * W1 + s - 1];
      }
      fwd[j * W1 + i] = v;
    }
  }
  const total = fwd[k * W1 + L];
  if (total === 0) return null;
  const W2 = L + 2;
  const bwd = new Float64Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = bwd[j * W2 + i + 1] * (line[i] !== FILLED ? 1 : 0);
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) v += bwd[k * W2 + e];
        else if (e < L && line[e] !== FILLED) v += bwd[(j + 1) * W2 + e + 1];
      }
      bwd[j * W2 + i] = v;
    }
  }
  const probs = new Float64Array(L);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? (noFilled(0, s) ? 1 : 0) : s >= 1 && line[s - 1] !== FILLED ? fwd[j * W1 + s - 1] : 0;
      if (left === 0) continue;
      const e = s + len;
      const right = j === k - 1 ? (noFilled(e, L) ? 1 : 0) : e < L && line[e] !== FILLED ? bwd[(j + 1) * W2 + e + 1] : 0;
      if (right === 0) continue;
      const w = (left * right) / total;
      for (let c = s; c < e; c++) probs[c] += w;
    }
  }
  return probs;
}

// The unknown cells sorted by how strongly the row and column clues together
// pin them down: combine the row and column fill probabilities as independent
// evidence, farthest from 50/50 first. Returns the sorted list of
// {cell, value, score}, 'contradiction' when some line has no placement, or
// null when no unknown cell is left.
function beliefList(p, grid, st) {
  const W = p.width;
  const H = p.height;
  const rowP = new Array(H);
  const colP = new Array(W);
  for (let y = 0; y < H; y++) {
    const line = new Int8Array(W);
    let unk = false;
    for (let x = 0; x < W; x++) { line[x] = grid[y * W + x]; if (line[x] === UNKNOWN) unk = true; }
    if (!unk) continue;
    rowP[y] = lineFillProbs(line, p.rows[y]);
    st.work += 1;
    if (rowP[y] === null) return 'contradiction';
  }
  for (let x = 0; x < W; x++) {
    const line = new Int8Array(H);
    let unk = false;
    for (let y = 0; y < H; y++) { line[y] = grid[y * W + x]; if (line[y] === UNKNOWN) unk = true; }
    if (!unk) continue;
    colP[x] = lineFillProbs(line, p.cols[x]);
    st.work += 1;
    if (colP[x] === null) return 'contradiction';
  }
  const list = [];
  for (let y = 0; y < H; y++) {
    if (!rowP[y]) continue;
    for (let x = 0; x < W; x++) {
      const cell = y * W + x;
      if (grid[cell] !== UNKNOWN || !colP[x]) continue;
      const pr = rowP[y][x];
      const pc = colP[x][y];
      const both = pr * pc;
      const neither = (1 - pr) * (1 - pc);
      const belief = both + neither === 0 ? 0.5 : both / (both + neither);
      list.push({ cell, value: belief >= 0.5 ? FILLED : EMPTY, score: Math.abs(belief - 0.5) });
    }
  }
  list.sort((a, b) => b.score - a.score);
  return list;
}

// ---------------------------------------------------------------- probing
// Probe every unknown cell, both values, with a propagation on a copy. A
// value that contradicts is ruled out; cells both trials agree on are fixed.
// Sweeps the whole grid until a pass fixes nothing. Returns 'solved' |
// 'stuck' | 'contradiction'. Each trial is cheap (dirty-set propagation), so
// a full sweep costs roughly two propagations per unknown cell.
function probeAll(p, grid, st, probeBudget) {
  const startWork = st.work;
  for (let round = 0; round < 8; round++) {
    const before = countUnknown(grid);
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (st.work - startWork > probeBudget || st.work > st.budget) return 'stuck';
      const results = [];
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[cell] = v;
        const s2 = trialState(p, st.budget - st.work, cell);
        const r = propagate(p, g, s2);
        st.work += s2.work;
        if (st.work > st.budget) return 'stuck';
        results.push({ status: r, grid: g });
      }
      const [a, b] = results;
      if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
      if (b.status === 'solved') { grid.set(b.grid); return 'solved'; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'contradiction') { grid.set(b.grid); moved = true; }
      else if (b.status === 'contradiction') { grid.set(a.grid); moved = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            moved = true;
          }
        }
      }
    }
    const s3 = freshState(p, st.budget - st.work);
    const r = propagate(p, grid, s3);
    st.work += s3.work;
    if (r === 'solved') return 'solved';
    if (r === 'contradiction') return 'contradiction';
    // Stop probing when a round barely moves the grid: further sweeps cost
    // work without progress (the big puzzles stall this way).
    if (before - countUnknown(grid) < Math.max(5, 0.005 * before)) return 'stuck';
    if (!moved) return 'stuck';
  }
  return 'stuck';
}

// ---------------------------------------------------------------- search
// Iterative depth-first search guided by beliefs: at each node, propagate,
// then branch on the unknown cell the row and column clues pin down the most,
// trying its likely value first. Work is counted in line solves against the
// shared budget, so the whole search is deterministic.
function search(p, grid, st) {
  if (verify(p, grid)) return grid;
  const first = beliefList(p, grid, st);
  if (first === 'contradiction' || first === null || first.length === 0) return null;
  const stack = [{ grid, cell: first[0].cell, value: first[0].value, next: 0 }];
  while (stack.length > 0) {
    const f = stack[stack.length - 1];
    if (f.next >= 2 || st.work > st.budget) { stack.pop(); continue; }
    const v = f.next++ === 0 ? f.value : (f.value === FILLED ? EMPTY : FILLED);
    const g = f.grid.slice();
    g[f.cell] = v;
    const s2 = trialState(p, st.budget - st.work, f.cell);
    const r = propagate(p, g, s2);
    st.work += s2.work;
    if (r === 'contradiction' || st.work > st.budget) continue;
    if (r === 'solved') return g;
    const next = beliefList(p, g, st);
    if (next === 'contradiction' || next === null || next.length === 0) continue;
    stack.push({ grid: g, cell: next[0].cell, value: next[0].value, next: 0 });
  }
  return null;
}

// ---------------------------------------------------------------- one puzzle
function solvePuzzle(p, budget) {
  const dbg = process.env.NONO_DEBUG === '1';
  const grid = new Int8Array(p.width * p.height);
  const st = freshState(p, budget);
  let r = propagate(p, grid, st);
  if (dbg) console.error('  after propagate:', r, 'work=' + st.work, 'unknown=' + countUnknown(grid));
  if (r === 'solved') return { grid, solved: true, work: st.work };
  if (r === 'contradiction') return { grid, solved: false, work: st.work };
  // Full-grid probing: rule out values that contradict, fix cells both
  // trials agree on. This is what cracks puzzles where line solving stalls.
  const pr = probeAll(p, grid, st, 80000);
  if (dbg) console.error('  probeAll:', pr, 'work=' + st.work + ' unknown=' + countUnknown(grid));
  if (pr === 'solved') return { grid, solved: true, work: st.work };
  if (pr === 'contradiction') return { grid, solved: false, work: st.work };
  // If decimation and probing barely moved the grid, the puzzle is not
  // yielding to deduction; give the search only a short budget instead of
  // burning the whole cap on it.
  if (countUnknown(grid) > 0.85 * p.width * p.height) {
    st.budget = Math.min(st.budget, st.work + 15000);
  }
  const found = search(p, grid, st);
  if (found !== null) return { grid: found, solved: true, work: st.work };
  return { grid, solved: false, work: st.work };
}

// ---------------------------------------------------------------- driver
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

function gridText(p, grid) {
  const out = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// Work budget per puzzle, scaled by size: small puzzles need little, the big
// 60-70 ones get the most. The whole set shares TOTAL_WORK; leftover budget
// rolls forward to later (larger) puzzles.
const TOTAL_WORK = 800000;
const PER_PUZZLE_CAP = (cells) => 40000 + 20 * cells;

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
let remaining = TOTAL_WORK;
for (const id of readdirSync(I).sort()) {
  const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const cells = p.width * p.height;
  const budget = Math.min(remaining, PER_PUZZLE_CAP(cells));
  const { grid, solved, work } = solvePuzzle(p, budget);
  remaining -= work;
  if (remaining < 0) remaining = 0;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
  console.error(id, p.width + 'x' + p.height, solved ? 'solved' : 'unsolved', 'work=' + work);
}
