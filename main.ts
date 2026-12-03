// Nonogram solver for make.fun's nonogram-solver-01 bounty.
//
// Approach: exact line deduction by dynamic programming over block
// placements (forward/backward reachability decides, for every cell,
// whether some consistent placement fills it and whether some leaves it
// empty), iterated to a fixed point across rows and columns. When plain
// propagation stalls, probing (try a value, propagate, learn from a
// contradiction) and depth-first search with propagation finish the job.
// All budgets are counted in search nodes and probe trials, never in
// wall-clock time, so two runs on the same input write identical bytes.
// One global node budget is shared by the whole set, so the run's total
// effort is bounded no matter which instances are drawn.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number) as [number, number];
  const clue = (s: string | undefined): number[] => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(' ').map(Number);
  };
  const rows: number[][] = [];
  for (let r = 0; r < height; r++) rows.push(clue(lines[1 + r]));
  const cols: number[][] = [];
  for (let c = 0; c < width; c++) cols.push(clue(lines[1 + height + c]));
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// Scratch buffers, allocated once per puzzle and reused by every line
// deduction, so the hot loop performs no allocation. Sized for the
// largest line and clue the puzzle holds.
// ---------------------------------------------------------------------------
interface Scratch {
  canFill: Uint8Array;
  canEmpty: Uint8Array;
  badEmpty: Int32Array;
  badFill: Int32Array;
  canMemo: Int8Array;
  reach: Uint8Array;
  fillPoss: Uint8Array;
  emptyPoss: Uint8Array;
  ded: Int8Array;
  queue: Int32Array;
  inQueue: Uint8Array;
}

function makeScratch(p: Puzzle): Scratch {
  const n = Math.max(p.width, p.height);
  let k = 0;
  for (const clue of [...p.rows, ...p.cols]) k = Math.max(k, clue.length);
  const states = (n + 1) * (k + 1);
  return {
    canFill: new Uint8Array(n),
    canEmpty: new Uint8Array(n),
    badEmpty: new Int32Array(n + 1),
    badFill: new Int32Array(n + 1),
    canMemo: new Int8Array(states),
    reach: new Uint8Array(states),
    fillPoss: new Uint8Array(n),
    emptyPoss: new Uint8Array(n),
    ded: new Int8Array(n),
    // The queue logs pushes: a line is pushed again each time one of its
    // cells changes, so it needs room for one push per cell change.
    queue: new Int32Array(p.width * p.height + p.width + p.height + 5),
    inQueue: new Uint8Array(p.width + p.height),
  };
}

// ---------------------------------------------------------------------------
// Line deduction.
//
// For one line of n cells (read through off/stride from the grid) and its
// clue, decide for each position whether it is filled in every consistent
// placement, empty in every consistent placement, or genuinely free.
// can(pos, j)  : the suffix starting at pos can be completed with blocks
//                j..k-1 (memoised recursion).
// reach(pos, j): the prefix ending just before pos can be built with
//                blocks 0..j-1, pos being a block boundary.
// A block placement (pos, j) is viable when reach(pos, j), the block fits
// the known cells, and can(next, j + 1) all hold.
// Returns -1 on contradiction, otherwise the number of cells deduced,
// writing deduced values into scratch.ded (UNKNOWN where nothing forced).
// ---------------------------------------------------------------------------
function lineDeduce(
  sc: Scratch, grid: Int8Array, off: number, stride: number, n: number,
  clue: number[],
): number {
  const k = clue.length;
  const { canFill, canEmpty, badEmpty, badFill } = sc;
  for (let i = 0; i < n; i++) {
    const v = grid[off + i * stride]!;
    canFill[i] = v === UNKNOWN || v === FILLED ? 1 : 0;
    canEmpty[i] = v === UNKNOWN || v === EMPTY ? 1 : 0;
  }
  badEmpty[0] = 0;
  badFill[0] = 0;
  for (let i = 0; i < n; i++) {
    badEmpty[i + 1] = badEmpty[i]! + (canEmpty[i] ? 0 : 1);
    badFill[i + 1] = badFill[i]! + (canFill[i] ? 0 : 1);
  }
  const fits = (pos: number, len: number): boolean => {
    if (pos + len > n) return false;
    if (badFill[pos + len]! - badFill[pos]! !== 0) return false;
    if (pos + len < n && !canEmpty[pos + len]) return false;
    return true;
  };
  const nextAfter = (pos: number, len: number): number =>
    pos + len < n ? pos + len + 1 : n;

  const canMemo = sc.canMemo;
  const strideK = k + 1;
  canMemo.fill(-1, 0, (n + 1) * strideK);
  const can = (pos: number, j: number): boolean => {
    const idx = pos * strideK + j;
    const memo = canMemo[idx]!;
    if (memo !== -1) return memo === 1;
    let ok = false;
    if (j === k) {
      ok = badEmpty[n]! - badEmpty[pos]! === 0;
    } else if (pos < n) {
      if (canEmpty[pos] && can(pos + 1, j)) ok = true;
      if (!ok && fits(pos, clue[j]!)) ok = can(nextAfter(pos, clue[j]!), j + 1);
    }
    canMemo[idx] = ok ? 1 : 0;
    return ok;
  };

  if (!can(0, 0)) return -1;

  const reach = sc.reach;
  reach.fill(0, 0, (n + 1) * strideK);
  reach[0] = 1;
  for (let pos = 0; pos <= n; pos++) {
    for (let j = 0; j <= k; j++) {
      if (!reach[pos * strideK + j]) continue;
      if (pos < n && canEmpty[pos]) reach[(pos + 1) * strideK + j] = 1;
      if (j < k && fits(pos, clue[j]!)) {
        reach[nextAfter(pos, clue[j]!) * strideK + j + 1] = 1;
      }
    }
  }

  const { fillPoss, emptyPoss, ded } = sc;
  fillPoss.fill(0, 0, n);
  emptyPoss.fill(0, 0, n);
  for (let i = 0; i < n; i++) {
    if (!canEmpty[i]) continue;
    for (let j = 0; j <= k; j++) {
      if (reach[i * strideK + j] && can(i + 1, j)) { emptyPoss[i] = 1; break; }
    }
  }
  for (let pos = 0; pos < n; pos++) {
    for (let j = 0; j < k; j++) {
      if (!reach[pos * strideK + j]) continue;
      const len = clue[j]!;
      if (!fits(pos, len)) continue;
      if (!can(nextAfter(pos, len), j + 1)) continue;
      for (let i = pos; i < pos + len; i++) fillPoss[i] = 1;
      if (pos + len < n) emptyPoss[pos + len] = 1;
    }
  }

  let deduced = 0;
  for (let i = 0; i < n; i++) {
    const cur = grid[off + i * stride]!;
    if (cur !== UNKNOWN) { ded[i] = cur; continue; }
    if (fillPoss[i] && !emptyPoss[i]) { ded[i] = FILLED; deduced++; }
    else if (emptyPoss[i] && !fillPoss[i]) { ded[i] = EMPTY; deduced++; }
    else if (!fillPoss[i] && !emptyPoss[i]) return -1;
    else ded[i] = UNKNOWN;
  }
  return deduced;
}

// ---------------------------------------------------------------------------
// Propagation: run line deduction over rows and columns until a fixed
// point. Lines are numbered 0..h-1 (rows) then h..h+w-1 (columns); the
// seeds say where the grid just changed (null seeds every line).
// Returns false on contradiction.
// ---------------------------------------------------------------------------
function propagate(
  sc: Scratch, p: Puzzle, grid: Int8Array, seeds: number[] | null,
): boolean {
  const { width: w, height: h } = p;
  const { ded, queue, inQueue } = sc;
  let head = 0;
  let tail = 0;
  const push = (line: number): void => {
    if (!inQueue[line]) { inQueue[line] = 1; queue[tail++] = line; }
  };
  if (seeds === null) {
    for (let i = 0; i < w + h; i++) push(i);
  } else {
    for (const s of seeds) push(s);
  }
  while (head < tail) {
    const line = queue[head++]!;
    inQueue[line] = 0;
    if (line < h) {
      const r = line;
      if (lineDeduce(sc, grid, r * w, 1, w, p.rows[r]!) === -1) {
        for (let i = head; i < tail; i++) inQueue[queue[i]!] = 0;
        return false;
      }
      for (let c = 0; c < w; c++) {
        if (ded[c] !== UNKNOWN && grid[r * w + c] === UNKNOWN) {
          grid[r * w + c] = ded[c]!;
          push(h + c);
        }
      }
    } else {
      const c = line - h;
      if (lineDeduce(sc, grid, c, w, h, p.cols[c]!) === -1) {
        for (let i = head; i < tail; i++) inQueue[queue[i]!] = 0;
        return false;
      }
      for (let r = 0; r < h; r++) {
        if (ded[r] !== UNKNOWN && grid[r * w + c] === UNKNOWN) {
          grid[r * w + c] = ded[r]!;
          push(r);
        }
      }
    }
  }
  return true;
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// ---------------------------------------------------------------------------
// Probing: when propagation stalls, test unknown cells in turn. If
// assuming a value makes propagation contradict itself, the opposite
// value is forced. One pass may unlock more propagation, so repeat while
// progress is made, bounded by a budget counted in trial cells.
// Returns false on contradiction of the grid itself.
// ---------------------------------------------------------------------------
function probe(
  sc: Scratch, p: Puzzle, grid: Int8Array, budget: { trials: number },
): boolean {
  const { width: w, height: h } = p;
  let progressed = true;
  while (progressed && budget.trials > 0) {
    progressed = false;
    for (let idx = 0; idx < grid.length && budget.trials > 0; idx++) {
      if (grid[idx] !== UNKNOWN) continue;
      const r = Math.floor(idx / w);
      const c = idx % w;
      let forced = UNKNOWN;
      for (const trial of [FILLED, EMPTY]) {
        if (budget.trials <= 0) break;
        budget.trials--;
        const copy = grid.slice();
        copy[idx] = trial;
        const ok = propagate(sc, p, copy, [r, h + c]);
        if (!ok) { forced = trial === FILLED ? EMPTY : FILLED; break; }
      }
      if (forced !== UNKNOWN) {
        grid[idx] = forced;
        if (!propagate(sc, p, grid, [r, h + c])) return false;
        progressed = true;
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Search: depth-first with propagation at every node and probing near
// the root. The grid handed in is already propagated; each child is
// propagated from the two lines its guessed cell touches before the
// recursion continues. The branching cell is the unknown cell whose row
// and column hold the fewest other unknowns (the most constrained
// crossing). `nodes` is the shared work budget: every recursive call
// spends one, so the effort a puzzle gets is fixed in advance and
// identical between runs.
// ---------------------------------------------------------------------------
function solveRec(
  sc: Scratch, p: Puzzle, grid: Int8Array,
  budget: { nodes: number }, depth: number,
): Int8Array | null {
  if (budget.nodes <= 0) return null;
  budget.nodes--;
  if (countUnknown(grid) === 0) return grid;

  if (depth < 2) {
    const probeBudget = { trials: 250 };
    if (!probe(sc, p, grid, probeBudget)) return null;
    // Probing spends effort too: charge every two trials as one node.
    budget.nodes -= Math.ceil((250 - probeBudget.trials) / 2);
    if (countUnknown(grid) === 0) return grid;
    if (budget.nodes <= 0) return null;
  }

  const { width: w, height: h } = p;
  const rowUnk = new Int32Array(h);
  const colUnk = new Int32Array(w);
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      if (grid[r * w + c] === UNKNOWN) { rowUnk[r]!++; colUnk[c]!++; }
    }
  }
  let best = -1;
  let bestScore = Infinity;
  for (let idx = 0; idx < grid.length; idx++) {
    if (grid[idx] !== UNKNOWN) continue;
    const r = Math.floor(idx / w);
    const c = idx % w;
    const score = rowUnk[r]! + colUnk[c]!;
    if (score < bestScore) { bestScore = score; best = idx; }
  }
  if (best === -1) return grid; // nothing unknown (defensive)

  const r = Math.floor(best / w);
  const c = best % w;
  for (const value of [FILLED, EMPTY]) {
    if (budget.nodes <= 0) return null;
    const child = grid.slice();
    child[best] = value;
    if (!propagate(sc, p, child, [r, h + c])) continue;
    const solved = solveRec(sc, p, child, budget, depth + 1);
    if (solved) return solved;
  }
  return null;
}

// Solve one puzzle, spending from the shared node pool: it may use at
// most `cap` nodes of the pool. On success the returned grid is
// complete; on budget exhaustion it is the best knowledge propagation
// and probing reached, unknowns left empty, so the answer is
// format-valid either way.
function solve(
  sc: Scratch, p: Puzzle, pool: { nodes: number }, cap: number,
): Int8Array {
  const grid = new Int8Array(p.width * p.height);
  if (!propagate(sc, p, grid, null)) return grid;
  if (countUnknown(grid) > 0) {
    const budget = { nodes: Math.min(cap, pool.nodes) };
    const before = budget.nodes;
    const solved = solveRec(sc, p, grid, budget, 0);
    pool.nodes -= before - budget.nodes;
    if (solved) return solved;
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) grid[i] = EMPTY;
  }
  return grid;
}

// ---------------------------------------------------------------------------
// Driver: answer every instance under the input directory, in sorted
// order, writing /output/<id>/solution.txt in the checker's format:
// one line per row, '#' filled, '.' empty, a newline after each line.
// The set shares one node budget, split between instances in
// proportion to their areas (with a floor), so a single hard instance
// cannot starve the rest and the whole run's effort is bounded in
// advance, identically on every execution.
// ---------------------------------------------------------------------------
const TOTAL_NODES = 12000;

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  const puzzles = ids.map((id) =>
    parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8')));
  const totalArea = puzzles.reduce((s, p) => s + p.width * p.height, 0);
  const pool = { nodes: TOTAL_NODES };
  for (let n = 0; n < ids.length; n++) {
    const id = ids[n]!;
    const puzzle = puzzles[n]!;
    const cap = Math.max(400,
      Math.floor(TOTAL_NODES * (puzzle.width * puzzle.height) / totalArea));
    const scratch = makeScratch(puzzle);
    const grid = solve(scratch, puzzle, pool, cap);
    const lines: string[] = [];
    for (let r = 0; r < puzzle.height; r++) {
      let line = '';
      for (let c = 0; c < puzzle.width; c++) {
        line += grid[r * puzzle.width + c] === FILLED ? '#' : '.';
      }
      lines.push(line);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

main();
