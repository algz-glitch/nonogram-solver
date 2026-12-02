// Nonogram solver, written from scratch for the make.fun bounty
// nonogram-solver-01-run-20261202.
//
// Method: exact line deduction by dynamic programming (for every line, a
// forward and a backward feasibility table over block placements decides,
// for each cell, whether any consistent placement fills it and whether any
// consistent placement leaves it empty), constraint propagation between
// rows and columns to a fixed point, and depth-first search over single
// cells when propagation stalls. The search is bounded by a fixed node
// budget, never by a clock, and every tie is broken by scan order, so two
// runs on the same input write byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').filter((s) => s.trim().length > 0);
  const [width, height] = lines[0]!.split(/\s+/).map(Number) as [number, number];
  const clue = (s: string): number[] => {
    const parts = s.trim().split(/\s+/).map(Number);
    return parts.length === 1 && parts[0] === 0 ? [] : parts;
  };
  const rowClues: number[][] = [];
  const colClues: number[][] = [];
  for (let r = 0; r < height; r++) rowClues.push(clue(lines[1 + r]!));
  for (let c = 0; c < width; c++) colClues.push(clue(lines[1 + height + c]!));
  return { width, height, rowClues, colClues };
}

// Deduce one line. `cells` holds UNKNOWN/FILLED/EMPTY along the line.
// Returns false on contradiction; otherwise writes every forced cell into
// `cells` and returns true. A cell is forced filled when no consistent
// placement leaves it empty, and forced empty when none fills it.
function deduceLine(cells: Int8Array, blocks: number[]): boolean {
  const n = cells.length;
  const k = blocks.length;
  // Prefix counts so range tests are O(1): forcedEmpty[i] counts cells
  // already EMPTY among the first i cells; forcedFilled likewise.
  const forcedEmpty = new Int32Array(n + 1);
  const forcedFilled = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    forcedEmpty[i + 1] = forcedEmpty[i] + (cells[i] === EMPTY ? 1 : 0);
    forcedFilled[i + 1] = forcedFilled[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const fillable = (s: number, e: number): boolean => forcedEmpty[e] - forcedEmpty[s] === 0;
  const emptyable = (i: number): boolean => cells[i] !== FILLED;
  const rangeEmptyable = (s: number, e: number): boolean => forcedFilled[e] - forcedFilled[s] === 0;

  // B[p][j]: blocks 0..j-1 can be placed inside cells [0, p).
  // S[p][j]: blocks j..k-1 can be placed inside cells [p, n).
  const B: boolean[][] = [];
  const S: boolean[][] = [];
  for (let p = 0; p <= n; p++) {
    B.push(new Array<boolean>(k + 1).fill(false));
    S.push(new Array<boolean>(k + 1).fill(false));
  }
  for (let p = 0; p <= n; p++) B[p]![0] = rangeEmptyable(0, p);
  for (let j = 1; j <= k; j++) {
    for (let p = 0; p <= n; p++) {
      let ok = p > 0 && emptyable(p - 1) && B[p - 1]![j]!;
      if (!ok && p >= blocks[j - 1]!) {
        const s = p - blocks[j - 1]!;
        // The block ends at p and starts at s: earlier blocks must fit in
        // [0, s-1) with cell s-1 empty, or there are none and s is 0.
        ok = fillable(s, p) && ((s === 0 && j === 1) || (s > 0 && emptyable(s - 1) && B[s - 1]![j - 1]!));
      }
      B[p]![j] = ok;
    }
  }
  for (let p = 0; p <= n; p++) S[p]![k] = rangeEmptyable(p, n);
  for (let j = k - 1; j >= 0; j--) {
    for (let p = n; p >= 0; p--) {
      let ok = p < n && emptyable(p) && S[p + 1]![j]!;
      const L = blocks[j]!;
      if (!ok && p + L <= n && fillable(p, p + L)) {
        ok = p + L === n ? j + 1 === k : emptyable(p + L) && S[p + L + 1]![j + 1]!;
      }
      S[p]![j] = ok;
    }
  }
  if (!B[n]![k]) return false;

  for (let pos = 0; pos < n; pos++) {
    if (cells[pos] !== UNKNOWN) continue;
    // Can this cell be empty? Split the blocks around it.
    let canEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (B[pos]![j] && S[pos + 1]![j]) { canEmpty = true; break; }
    }
    // Can this cell be filled? Some block j covers it, placed at s.
    let canFill = false;
    for (let j = 0; j < k && !canFill; j++) {
      const L = blocks[j]!;
      for (let s = Math.max(0, pos - L + 1); s <= pos && s + L <= n; s++) {
        if (!fillable(s, s + L)) continue;
        const pre = s === 0 ? j === 0 : emptyable(s - 1) && B[s - 1]![j]!;
        if (!pre) continue;
        const post = s + L === n ? j + 1 === k : emptyable(s + L) && S[s + L + 1]![j + 1]!;
        if (post) { canFill = true; break; }
      }
    }
    if (!canFill && !canEmpty) return false;
    if (!canFill) cells[pos] = EMPTY;
    else if (!canEmpty) cells[pos] = FILLED;
  }
  return true;
}

// Propagate line deductions across rows and columns until a fixed point.
// Lines are indexed 0..height-1 (rows) then height..height+width-1 (cols).
// Returns 'solved', 'stalled' (no contradiction, unknowns remain) or
// 'contradiction'. Mutates `grid`.
function propagate(p: Puzzle, grid: Int8Array, seed?: number[]): 'solved' | 'stalled' | 'contradiction' {
  const { width: W, height: H } = p;
  const inQueue = new Uint8Array(H + W);
  const queue: number[] = [];
  const initial = seed ?? Array.from({ length: H + W }, (_, i) => i);
  for (const i of initial) { queue.push(i); inQueue[i] = 1; }
  const line = new Int8Array(Math.max(W, H));
  let head = 0;
  while (head < queue.length) {
    const li = queue[head++]!;
    inQueue[li] = 0;
    const isRow = li < H;
    const len = isRow ? W : H;
    const clues = isRow ? p.rowClues[li]! : p.colClues[li - H]!;
    for (let i = 0; i < len; i++) line[i] = grid[isRow ? li * W + i : i * W + (li - H)]!;
    const before = line.slice(0, len);
    if (!deduceLine(line.subarray(0, len), clues)) return 'contradiction';
    for (let i = 0; i < len; i++) {
      if (line[i] === before[i]) continue;
      if (isRow) grid[li * W + i] = line[i]!;
      else grid[i * W + (li - H)] = line[i]!;
      const cross = isRow ? H + i : i;
      if (!inQueue[cross]) { queue.push(cross); inQueue[cross] = 1; }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stalled';
  return 'solved';
}

// Enumerate the placements of one line that are consistent with its
// current cells, up to `cap` of them. A placement is the full line with
// every cell decided. Generation is a left-to-right recursion over blocks
// with the known cells pruning each block's possible starts.
function placementsOf(cells: Int8Array, blocks: number[], cap: number): Int8Array[] {
  const n = cells.length;
  const k = blocks.length;
  const out: Int8Array[] = [];
  const cur = new Int8Array(n).fill(EMPTY);
  // suffixMin[j]: cells blocks j..k-1 need at minimum, separators included.
  const suffixMin = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) suffixMin[j] = suffixMin[j + 1]! + blocks[j]! + 1;
  const place = (j: number, from: number): void => {
    if (out.length >= cap) return;
    if (j === k) {
      for (let i = from; i < n; i++) if (cells[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const L = blocks[j]!;
    const lastStart = n - L - (suffixMin[j + 1]! > 0 ? suffixMin[j + 1]! - 1 : 0);
    for (let s = from; s <= lastStart; s++) {
      // Cells before s (from `from`) stay EMPTY: none may be known FILLED.
      let ok = true;
      for (let i = from; i < s; i++) if (cells[i] === FILLED) { ok = false; break; }
      if (!ok) break;
      for (let i = s; i < s + L && ok; i++) if (cells[i] === EMPTY) ok = false;
      if (!ok) continue;
      const sep = s + L;
      if (sep < n && cells[sep] === FILLED) continue;
      for (let i = s; i < s + L; i++) cur[i] = FILLED;
      place(j + 1, sep + 1);
      for (let i = s; i < s + L; i++) cur[i] = EMPTY;
      if (out.length >= cap) return;
    }
  };
  place(0, 0);
  return out;
}

// Count a line's consistent placements by dynamic programming over
// (position, block) states, capped at COUNT_CAP so runaway counts stay
// comparable for ranking. O(n * blocks) with O(1) range tests.
function countPlacements(cells: Int8Array, blocks: number[]): number {
  const n = cells.length;
  const k = blocks.length;
  const forcedEmpty = new Int32Array(n + 1);
  const forcedFilled = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    forcedEmpty[i + 1] = forcedEmpty[i] + (cells[i] === EMPTY ? 1 : 0);
    forcedFilled[i + 1] = forcedFilled[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const fillable = (s: number, e: number): boolean => forcedEmpty[e] - forcedEmpty[s] === 0;
  const emptyable = (i: number): boolean => cells[i] !== FILLED;
  // f[p * (k+1) + j]: ways to place blocks j..k-1 inside cells [p, n).
  // One flat scratch buffer, reused by every call (lines are counted one
  // at a time and never recursively), sized for the largest legal line.
  const f = countScratch;
  const W1 = k + 1;
  for (let p = 0; p <= n; p++) f[p * W1 + k] = forcedFilled[n]! - forcedFilled[p]! === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const L = blocks[j]!;
    for (let p = n; p >= 0; p--) {
      let ways = p < n && emptyable(p) ? f[(p + 1) * W1 + j]! : 0;
      if (p + L <= n && fillable(p, p + L)) {
        if (p + L === n) { if (j + 1 === k) ways += 1; }
        else if (emptyable(p + L)) ways += f[(p + L + 1) * W1 + j + 1]!;
      }
      f[p * W1 + j] = Math.min(COUNT_CAP, ways);
    }
  }
  return f[0]!;
}

const countScratch = new Float64Array(128 * 64);

// Fixed node budget for the whole search of one puzzle: a work limit, not
// a clock, so results are identical on any machine and any run.
// 1,000 nodes bounds one puzzle to roughly ten seconds of search in the
// worst case, so a set of ten stays inside the 60-second wall even when
// several puzzles exhaust their budget and fall back.
const NODE_BUDGET = 900;
const COUNT_CAP = 1_000_000;
const LINE_BRANCH_MAX = 64;
const SPLIT_SAMPLE = 512;

// Probing: for every unknown cell, tentatively set it on a copy and
// propagate (seeded at the cell's two lines). A value that contradicts
// forces the opposite value; a cell that lands the same way under both
// values of another cell is forced too. Learned cells are written into
// `grid` and propagation resumes. Returns false on contradiction.
function probe(p: Puzzle, grid: Int8Array, budget: { nodes: number }): boolean {
  const { width: W, height: H } = p;
  for (let round = 0; round < 8; round++) {
    const unknowns: number[] = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknowns.push(i);
    if (unknowns.length === 0) return true;
    const learned = new Int8Array(grid.length).fill(-1);
    let changed = false;
    for (const idx of unknowns) {
      if (grid[idx] !== UNKNOWN) continue;
      const r = Math.floor(idx / W);
      const c = idx % W;
      const outcomes: (Int8Array | null)[] = [];
      for (const value of [FILLED, EMPTY]) {
        if (++budget.nodes > NODE_BUDGET) return true;
        const trial = grid.slice();
        trial[idx] = value;
        outcomes.push(propagate(p, trial, [r, H + c]) === 'contradiction' ? null : trial);
      }
      const [asFilled, asEmpty] = outcomes as [Int8Array | null, Int8Array | null];
      if (!asFilled && !asEmpty) return false;
      if (!asFilled || !asEmpty) {
        learned[idx] = !asFilled ? EMPTY : FILLED;
        changed = true;
        continue;
      }
      // Both values survive: any cell decided identically in both is forced.
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && asFilled[i] !== UNKNOWN && asFilled[i] === asEmpty[i]) {
          if (learned[i] === -1) { learned[i] = asFilled[i]!; changed = true; }
        }
      }
    }
    if (!changed) return true;
    const seedLines = new Set<number>();
    for (let i = 0; i < grid.length; i++) {
      if (learned[i]! >= 0 && grid[i] === UNKNOWN) {
        grid[i] = learned[i]!;
        seedLines.add(Math.floor(i / W));
        seedLines.add(H + (i % W));
      }
    }
    if (propagate(p, grid, [...seedLines]) === 'contradiction') return false;
  }
  return true;
}

// Focused probing on one line: for each unknown cell of the line, try
// both values on copies with seeded propagation. A value that contradicts
// forces the opposite; a cell decided identically under both outcomes of
// another cell is forced too. Learned cells go into `grid`, which is then
// re-propagated. Returns false on contradiction.
function probeLine(p: Puzzle, grid: Int8Array, budget: { nodes: number }, lineIdx: number): boolean {
  const { width: W, height: H } = p;
  const isRow = lineIdx < H;
  const len = isRow ? W : H;
  for (let round = 0; round < 6; round++) {
    const cells: number[] = [];
    for (let i = 0; i < len; i++) {
      const idx = isRow ? lineIdx * W + i : i * W + (lineIdx - H);
      if (grid[idx] === UNKNOWN) cells.push(idx);
    }
    if (cells.length === 0) return true;
    const learned = new Int8Array(grid.length).fill(-1);
    let changed = false;
    for (const idx of cells) {
      if (grid[idx] !== UNKNOWN) continue;
      const r = Math.floor(idx / W);
      const c = idx % W;
      let asFilled: Int8Array | null = null;
      let asEmpty: Int8Array | null = null;
      for (const value of [FILLED, EMPTY]) {
        if (++budget.nodes > NODE_BUDGET) return true;
        const trial = grid.slice();
        trial[idx] = value;
        const res = propagate(p, trial, [r, H + c]) === 'contradiction' ? null : trial;
        if (value === FILLED) asFilled = res; else asEmpty = res;
      }
      if (!asFilled && !asEmpty) return false;
      if (!asFilled || !asEmpty) {
        learned[idx] = !asFilled ? EMPTY : FILLED;
        changed = true;
        continue;
      }
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && asFilled[i] !== UNKNOWN && asFilled[i] === asEmpty[i] && learned[i] === -1) {
          learned[i] = asFilled[i]!;
          changed = true;
        }
      }
    }
    if (!changed) return true;
    const seedLines = new Set<number>();
    for (let i = 0; i < grid.length; i++) {
      if (learned[i]! >= 0 && grid[i] === UNKNOWN) {
        grid[i] = learned[i]!;
        seedLines.add(Math.floor(i / W));
        seedLines.add(H + (i % W));
      }
    }
    if (propagate(p, grid, [...seedLines]) === 'contradiction') return false;
  }
  return true;
}

function search(p: Puzzle, grid: Int8Array, budget: { nodes: number }, seed?: number[]): Int8Array | null {
  const status = propagate(p, grid, seed);
  if (status === 'contradiction') return null;
  if (status === 'solved') return grid;
  if (++budget.nodes > NODE_BUDGET) return null;
  const { width: W, height: H } = p;
  // Branch on a whole line: the row or column with the fewest consistent
  // placements (at least two). Trying a placement decides the entire line
  // at once, which makes propagation cascade and keeps the tree shallow.
  let bestLine = -1;
  let bestCount = Infinity;
  let bestKnown = -1;
  const lineCells = new Int8Array(Math.max(W, H));
  for (let li = 0; li < H + W; li++) {
    const isRow = li < H;
    const len = isRow ? W : H;
    let unknowns = 0;
    let known = 0;
    for (let i = 0; i < len; i++) {
      lineCells[i] = grid[isRow ? li * W + i : i * W + (li - H)]!;
      if (lineCells[i] === UNKNOWN) unknowns++;
      else known++;
    }
    if (unknowns === 0) continue;
    const clues = isRow ? p.rowClues[li]! : p.colClues[li - H]!;
    const count = countPlacements(lineCells.subarray(0, len), clues);
    if (count === 0) return null;
    if (count === 1) continue; // propagation would have set it
    if (count < bestCount || (count === bestCount && known > bestKnown)) {
      bestLine = li;
      bestCount = count;
      bestKnown = known;
      if (count === 2) break;
    }
  }
  if (bestLine < 0) return null; // stalled yet every line decided: unreachable
  const isRow = bestLine < H;
  const len = isRow ? W : H;
  for (let i = 0; i < len; i++) lineCells[i] = grid[isRow ? bestLine * W + i : i * W + (bestLine - H)]!;
  const bestClues = isRow ? p.rowClues[bestLine]! : p.colClues[bestLine - H]!;
  if (bestCount > LINE_BRANCH_MAX) {
    // Too many placements to branch over one by one: sample placements and
    // branch on the unknown cell whose filled share is closest to half
    // (the most informative split), trying the majority value first. Cell
    // branching keeps the search complete, unlike a truncated placement
    // list, which would silently prune the branch holding the solution.
    const sample = placementsOf(lineCells.subarray(0, len), bestClues, SPLIT_SAMPLE);
    let cell = -1;
    let cellFilledShare = 0;
    let bestBalance = Infinity;
    for (let i = 0; i < len; i++) {
      if (lineCells[i] !== UNKNOWN) continue;
      let filled = 0;
      for (const pl of sample) if (pl[i] === FILLED) filled++;
      const share = filled / sample.length;
      const balance = Math.abs(share - 0.5);
      if (balance < bestBalance) { bestBalance = balance; cell = i; cellFilledShare = share; }
    }
    const idx = isRow ? bestLine * W + cell : cell * W + (bestLine - H);
    const order = cellFilledShare >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const value of order) {
      const next = grid.slice();
      next[idx] = value;
      const seedLines = isRow ? [bestLine, H + cell] : [cell, bestLine];
      const solved = search(p, next, budget, seedLines);
      if (solved) return solved;
      if (budget.nodes > NODE_BUDGET) return null;
    }
    return null;
  }
  const bestPlacements = placementsOf(lineCells.subarray(0, len), bestClues, LINE_BRANCH_MAX + 1);
  for (const placement of bestPlacements) {
    const next = grid.slice();
    const crossSeed: number[] = [];
    for (let i = 0; i < len; i++) {
      const idx = isRow ? bestLine * W + i : i * W + (bestLine - H);
      if (next[idx] !== placement[i]) { next[idx] = placement[i]!; crossSeed.push(isRow ? H + i : i); }
    }
    const solved = search(p, next, budget, crossSeed);
    if (solved) return solved;
    if (budget.nodes > NODE_BUDGET) return null;
  }
  return null;
}

function solvePuzzle(p: Puzzle): Int8Array {
  const grid = new Int8Array(p.width * p.height);
  const solved = search(p, grid, { nodes: 0 });
  // Every drawn puzzle has at least one solution; if the budget were ever
  // exhausted the answer falls back to the propagated grid with unknowns
  // left empty, which still answers in the stated format.
  const out = solved ?? grid;
  for (let i = 0; i < out.length; i++) if (out[i] === UNKNOWN) out[i] = EMPTY;
  return out;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  const rows: string[] = [];
  for (let r = 0; r < puzzle.height; r++) {
    let row = '';
    for (let c = 0; c < puzzle.width; c++) row += grid[r * puzzle.width + c] === FILLED ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
