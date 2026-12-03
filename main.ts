// Nonogram solver v3 — written for make.fun nonogram-solver-01-run-20261202.
//
// Design goals, in priority order:
//   1. Always finish. Every puzzle gets a deterministic work budget counted
//      in line-DP steps (never the wall clock). When the budget runs out the
//      search stops and the best partial grid found so far is written, so all
//      ten instances are answered and the whole set always completes.
//   2. Solve as many as possible. Exact line deduction by automaton DP
//      (forward/backward reachability plus capped completion counting),
//      queue-driven propagation, singleton probing (root probing over
//      skewed cells, plus branch-line probing at shallow search nodes),
//      and depth-first search that branches on the line with the fewest
//      completions left — by whole-line patterns when there are few
//      enough, otherwise by its most balanced cell. A recursion-depth cap
//      hands deep subtrees to an iterative sequential builder so the
//      process stack can never overflow.
//   3. Determinism. No clock reads, no randomness; the same input always
//      produces byte-identical output.

import { readdirSync, readFileSync, existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR || '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || '/output';

const UNK = 0;
const BLK = 1;
const WHT = 2;

const BUDGET_OUT = { tag: 'budget-out' };
const COUNT_CAP = 1e15; // completion counts are capped; only used for ranking lines
const PATTERN_CAP = 1024; // lines with at most this many completions branch by pattern
const PROBE_DEPTH = 8;    // search nodes at most this deep probe their branch line

// ---------------------------------------------------------------------------
// Line automaton
//
// For a clue list c[0..k-1] the automaton states are:
//   gap i   (id i, 0..k)          -- between blocks, last cell white or start
//   run r of block i (1..c[i])    -- id k+1 + prefix[i] + (r-1)
// nextB/nextW give the state after a black/white cell, or -1 when impossible.
// ---------------------------------------------------------------------------

function buildLine(n, clues) {
  const k = clues.length;
  const pref = new Int32Array(k + 1);
  for (let i = 0; i < k; i++) pref[i + 1] = pref[i] + clues[i];
  const S = (k + 1) + pref[k];
  const nextB = new Int32Array(S).fill(-1);
  const nextW = new Int32Array(S).fill(-1);
  for (let i = 0; i <= k; i++) {
    nextW[i] = i;
    if (i < k) nextB[i] = k + 1 + pref[i];
  }
  for (let i = 0; i < k; i++) {
    const base = k + 1 + pref[i];
    for (let r = 1; r <= clues[i]; r++) {
      const s = base + r - 1;
      if (r < clues[i]) nextB[s] = s + 1;
      else nextW[s] = i + 1;
    }
  }
  const accept = new Uint8Array(S);
  accept[k] = 1;
  if (k > 0) accept[k + pref[k]] = 1;
  // canF[s * (n+1) + rem]: from state s, some string of exactly rem further
  // cells ends in an accepting state. Used by the sequential builder.
  const canF = new Uint8Array(S * (n + 1));
  for (let s = 0; s < S; s++) canF[s * (n + 1)] = accept[s];
  for (let rem = 1; rem <= n; rem++) {
    for (let s = 0; s < S; s++) {
      let ok = 0;
      const tb = nextB[s];
      if (tb >= 0 && canF[tb * (n + 1) + rem - 1]) ok = 1;
      if (ok === 0) {
        const tw = nextW[s];
        if (tw >= 0 && canF[tw * (n + 1) + rem - 1]) ok = 1;
      }
      canF[s * (n + 1) + rem] = ok;
    }
  }
  // blacks[s]: filled cells consumed to reach state s (gap i -> pref[i],
  // run r of block i -> pref[i] + r). Lets the builder order its guesses.
  const blacks = new Int32Array(S);
  for (let i = 0; i <= k; i++) blacks[i] = pref[i];
  for (let i = 0; i < k; i++) {
    const base = k + 1 + pref[i];
    for (let r = 1; r <= clues[i]; r++) blacks[base + r - 1] = pref[i] + r;
  }
  return { n, k, S, nextB, nextW, accept, canF, blacks, totalBlack: pref[k] };
}

// Scratch buffers shared by every line deduction (max line 128, max states 260;
// the competition's largest line is 70 with far fewer states).
const MAXN = 128;
const MAXS = 260;
const sF = new Uint8Array((MAXN + 1) * MAXS);
const sB = new Uint8Array((MAXN + 1) * MAXS);
const sFC = new Float64Array((MAXN + 1) * MAXS);
const sBC = new Float64Array((MAXN + 1) * MAXS);
const sBlk = new Float64Array(MAXN);
const sCanB = new Uint8Array(MAXN);
const sCanW = new Uint8Array(MAXN);

// Exact deduction for one line. cells: Int8Array of UNK/BLK/WHT, length L.n.
// Fills sCanB/sCanW for positions 0..n-1 and returns the (capped) number of
// completions consistent with the cells, or -1 on contradiction. When
// wantMarginals is set, also fills sBlk[p] with the (capped) number of
// completions in which cell p is black.
function deduceLine(L, cells, work, wantMarginals) {
  const n = L.n;
  const S = L.S;
  const nextB = L.nextB;
  const nextW = L.nextW;
  work.used += n * S;
  if (work.armed && work.used > work.cap) throw BUDGET_OUT;
  const total = (n + 1) * S;
  sF.fill(0, 0, total);
  sB.fill(0, 0, total);
  sFC.fill(0, 0, total);
  sF[0] = 1;
  sFC[0] = 1;
  for (let p = 0; p < n; p++) {
    const a = cells[p];
    const off = p * S;
    const noff = off + S;
    if (a !== WHT) {
      for (let s = 0; s < S; s++) {
        if (sF[off + s]) {
          const t = nextB[s];
          if (t >= 0) sF[noff + t] = 1;
        }
        const v = sFC[off + s];
        if (v !== 0) {
          const t = nextB[s];
          if (t >= 0) {
            const nv = sFC[noff + t] + v;
            sFC[noff + t] = nv > COUNT_CAP ? COUNT_CAP : nv;
          }
        }
      }
    }
    if (a !== BLK) {
      for (let s = 0; s < S; s++) {
        if (sF[off + s]) {
          const t = nextW[s];
          if (t >= 0) sF[noff + t] = 1;
        }
        const v = sFC[off + s];
        if (v !== 0) {
          const t = nextW[s];
          if (t >= 0) {
            const nv = sFC[noff + t] + v;
            sFC[noff + t] = nv > COUNT_CAP ? COUNT_CAP : nv;
          }
        }
      }
    }
  }
  const lastOff = n * S;
  for (let s = 0; s < S; s++) if (L.accept[s]) sB[lastOff + s] = 1;
  for (let p = n - 1; p >= 0; p--) {
    const a = cells[p];
    const off = p * S;
    const noff = off + S;
    for (let s = 0; s < S; s++) {
      let ok = 0;
      if (a !== WHT) {
        const t = nextB[s];
        if (t >= 0 && sB[noff + t]) ok = 1;
      }
      if (ok === 0 && a !== BLK) {
        const t = nextW[s];
        if (t >= 0 && sB[noff + t]) ok = 1;
      }
      sB[off + s] = ok;
    }
  }
  if (sB[0] === 0) return -1;
  let count = 0;
  for (let s = 0; s < S; s++) if (L.accept[s]) count += sFC[lastOff + s];
  if (count > COUNT_CAP) count = COUNT_CAP;
  if (wantMarginals) {
    // Backward completion counts, then per-cell black marginals:
    // sBlk[p] = sum over states of (ways to reach the state at p) times
    // (ways to finish from the state after a black cell at p).
    sBC.fill(0, 0, total);
    for (let s = 0; s < S; s++) if (L.accept[s]) sBC[lastOff + s] = 1;
    for (let p = n - 1; p >= 0; p--) {
      const a = cells[p];
      const off = p * S;
      const noff = off + S;
      for (let s = 0; s < S; s++) {
        let v = 0;
        if (a !== WHT) {
          const t = nextB[s];
          if (t >= 0) v += sBC[noff + t];
        }
        if (a !== BLK) {
          const t = nextW[s];
          if (t >= 0) v += sBC[noff + t];
        }
        sBC[off + s] = v > COUNT_CAP ? COUNT_CAP : v;
      }
    }
    for (let p = 0; p < n; p++) {
      let blk = 0;
      if (cells[p] !== WHT) {
        const off = p * S;
        const noff = off + S;
        for (let s = 0; s < S; s++) {
          const f = sFC[off + s];
          if (f !== 0) {
            const t = nextB[s];
            if (t >= 0) blk += f * sBC[noff + t];
          }
        }
      }
      sBlk[p] = blk > COUNT_CAP ? COUNT_CAP : blk;
    }
  }
  for (let p = 0; p < n; p++) {
    const a = cells[p];
    const off = p * S;
    const noff = off + S;
    let cb = 0;
    let cw = 0;
    if (a !== WHT) {
      for (let s = 0; s < S; s++) {
        if (sF[off + s]) {
          const t = nextB[s];
          if (t >= 0 && sB[noff + t]) { cb = 1; break; }
        }
      }
    }
    if (a !== BLK) {
      for (let s = 0; s < S; s++) {
        if (sF[off + s]) {
          const t = nextW[s];
          if (t >= 0 && sB[noff + t]) { cw = 1; break; }
        }
      }
    }
    sCanB[p] = cb;
    sCanW[p] = cw;
    if (cb === 0 && cw === 0) return -1;
  }
  return count;
}

// Enumerate up to `cap` completions of a line. Must be called immediately
// after deduceLine for the same line and cells (uses the sF/sB scratch).
// Patterns come out in a fixed order (black before white at each cell).
function enumerateLine(L, cells, cap, work) {
  const n = L.n;
  const S = L.S;
  const nextB = L.nextB;
  const nextW = L.nextW;
  const pats = [];
  const cur = new Int8Array(n);
  function walk(p, s) {
    if (pats.length >= cap) return;
    if (p === n) {
      if (L.accept[s]) pats.push(Int8Array.from(cur));
      return;
    }
    const a = cells[p];
    if (a !== WHT) {
      const t = nextB[s];
      if (t >= 0 && sB[(p + 1) * S + t]) {
        cur[p] = BLK;
        walk(p + 1, t);
      }
    }
    if (pats.length >= cap) return;
    if (a !== BLK) {
      const t = nextW[s];
      if (t >= 0 && sB[(p + 1) * S + t]) {
        cur[p] = WHT;
        walk(p + 1, t);
      }
    }
  }
  walk(0, 0);
  work.used += pats.length * n;
  return pats;
}

// ---------------------------------------------------------------------------
// Puzzle state: grid plus propagation bookkeeping. Every cell write goes
// through setCell, which dirties the cross lines for the propagation queue.
// ---------------------------------------------------------------------------

function makeState(W, H, rowClues, colClues) {
  const st = {
    W,
    H,
    grid: new Uint8Array(W * H),
    unknown: W * H,
    rowLines: rowClues.map((c) => buildLine(W, c)),
    colLines: colClues.map((c) => buildLine(H, c)),
    rowCount: new Float64Array(H).fill(-1),
    colCount: new Float64Array(W).fill(-1),
    rowDirty: new Uint8Array(H),
    colDirty: new Uint8Array(W),
    queue: new Int32Array(W + H),
    qTop: 0,
    trail: [],
    scratchLine: new Int8Array(Math.max(W, H)),
    cellRow: new Int32Array(W * H),
    cellCol: new Int32Array(W * H),
  };
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      st.cellRow[r * W + c] = r;
      st.cellCol[r * W + c] = c;
    }
  }
  for (let r = 0; r < H; r++) {
    st.rowDirty[r] = 1;
    st.queue[st.qTop++] = r;
  }
  for (let c = 0; c < W; c++) {
    st.colDirty[c] = 1;
    st.queue[st.qTop++] = H + c;
  }
  return st;
}

function setCell(st, idx, v) {
  const old = st.grid[idx];
  if (old === v) return;
  if (old === UNK) st.unknown--;
  st.grid[idx] = v;
  const r = st.cellRow[idx];
  const c = st.cellCol[idx];
  if (!st.rowDirty[r]) {
    st.rowDirty[r] = 1;
    st.queue[st.qTop++] = r;
  }
  if (!st.colDirty[c]) {
    st.colDirty[c] = 1;
    st.queue[st.qTop++] = st.H + c;
  }
}

// Run line deduction over every dirty line until the queue drains.
// Returns false on contradiction.
function propagate(st, work) {
  const W = st.W;
  const H = st.H;
  const cells = st.scratchLine;
  while (st.qTop > 0) {
    const code = st.queue[--st.qTop];
    if (code < H) {
      const r = code;
      st.rowDirty[r] = 0;
      const base = r * W;
      for (let c = 0; c < W; c++) cells[c] = st.grid[base + c];
      const cnt = deduceLine(st.rowLines[r], cells, work);
      if (cnt < 0) return false;
      st.rowCount[r] = cnt;
      for (let c = 0; c < W; c++) {
        if (cells[c] === UNK) {
          if (sCanB[c] === 1 && sCanW[c] === 0) setCell(st, base + c, BLK);
          else if (sCanW[c] === 1 && sCanB[c] === 0) setCell(st, base + c, WHT);
        }
      }
    } else {
      const c = code - H;
      st.colDirty[c] = 0;
      for (let r = 0; r < H; r++) cells[r] = st.grid[r * W + c];
      const cnt = deduceLine(st.colLines[c], cells, work);
      if (cnt < 0) return false;
      st.colCount[c] = cnt;
      for (let r = 0; r < H; r++) {
        if (cells[r] === UNK) {
          if (sCanB[r] === 1 && sCanW[r] === 0) setCell(st, r * W + c, BLK);
          else if (sCanW[r] === 1 && sCanB[r] === 0) setCell(st, r * W + c, WHT);
        }
      }
    }
  }
  return true;
}

// Depth-first search. Assumes nothing about the queue; propagates first.
const DEPTH_MAX = 200;

function dfs(st, work) {
  work.depth++;
  try {
    return dfsBody(st, work);
  } finally {
    work.depth--;
  }
}

function dfsBody(st, work) {
  if (!propagate(st, work)) return false;
  if (st.unknown === 0) return true;
  if (work.used > work.cap) throw BUDGET_OUT;

  if (work.depth >= DEPTH_MAX) {
    // Too deep to recurse safely (single-cell branches can descend a long
    // way before meeting a contradiction, and the runner gives this
    // process a default-size stack): hand the subtree to the iterative
    // builder, which is stack-free, then rebuild the counts with a wave.
    const snap = st.grid.slice();
    if (!buildSearch(st, work, snap, rowMajorOrder(st.W, st.H))) return false;
    st.qTop = 0;
    st.rowDirty.fill(0);
    st.colDirty.fill(0);
    for (let r = 0; r < st.H; r++) {
      st.rowDirty[r] = 1;
      st.queue[st.qTop++] = r;
    }
    for (let c = 0; c < st.W; c++) {
      st.colDirty[c] = 1;
      st.queue[st.qTop++] = st.H + c;
    }
    if (!propagate(st, work)) return false;
    return st.unknown === 0;
  }

  // Branch on the line with the fewest completions left (count >= 2).
  // Sticky focus first: while the line the parent branched on still has
  // completions left, keep branching on it — its count collapses as its
  // cells are fixed, which keeps decisions relevant instead of hopping
  // between unrelated lines.
  let bestCode = -1;
  let bestCount = Infinity;
  if (work.focus >= 0) {
    const fc = work.focus;
    const fcnt = fc < st.H ? st.rowCount[fc] : st.colCount[fc - st.H];
    if (fcnt >= 2) {
      bestCode = fc;
      bestCount = fcnt;
    }
  }
  for (let r = 0; bestCode < 0 && r < st.H; r++) {
    const cnt = st.rowCount[r];
    if (cnt >= 2 && cnt < bestCount) {
      bestCount = cnt;
      bestCode = r;
    }
  }
  for (let c = 0; bestCode < 0 && c < st.W; c++) {
    const cnt = st.colCount[c];
    if (cnt >= 2 && cnt < bestCount) {
      bestCount = cnt;
      bestCode = st.H + c;
    }
  }
  if (bestCode < 0) return false; // unknowns remain but no line can branch

  const isRow = bestCode < st.H;
  const L = isRow ? st.rowLines[bestCode] : st.colLines[bestCode - st.H];
  const n = L.n;
  const cells = st.scratchLine;
  if (isRow) {
    const base = bestCode * st.W;
    for (let c = 0; c < n; c++) cells[c] = st.grid[base + c];
  } else {
    const c = bestCode - st.H;
    for (let r = 0; r < n; r++) cells[r] = st.grid[r * st.W + c];
  }
  const cnt = deduceLine(L, cells, work, true);
  if (cnt < 0) return false;

  // Shallow nodes probe the branch line's cells (minority value first):
  // a refuted minority forces the majority value without spending a
  // branch, and each forcing tightens the whole board through the wave.
  if (work.depth <= PROBE_DEPTH) {
    const forced = probeLineCells(st, work, bestCode, L, cells, cnt);
    if (forced < 0) return false;
    if (forced > 0) return dfs(st, work);
  }

  // Build the branch list. When the line has few enough completions, branch
  // over all of them, most marginal-likely first (each pattern's score is
  // the sum of log completion counts of its cell values in this line).
  // Otherwise branch on the unknown cell whose black/white split of the
  // line's completions is closest to even, majority value first.
  let branches;
  if (cnt >= 2 && cnt <= PATTERN_CAP) {
    const pats = enumerateLine(L, cells, PATTERN_CAP, work);
    const scored = pats.map((p) => {
      let s = 0;
      for (let i = 0; i < n; i++) {
        if (cells[i] === UNK) {
          const v = p[i] === BLK ? sBlk[i] : cnt - sBlk[i];
          s += Math.log(v > 0 ? v : 1);
        }
      }
      return { s, p };
    });
    scored.sort((a, b) => b.s - a.s);
    branches = scored.map(({ p }) => ({ pat: p, cell: -1, val: 0 }));
  } else {
    let pick = -1;
    let pickScore = -1;
    for (let i = 0; i < n; i++) {
      if (cells[i] !== UNK) continue;
      const blk = sBlk[i];
      const score = Math.min(blk, cnt - blk);
      if (score > pickScore) {
        pickScore = score;
        pick = i;
      }
    }
    if (pick < 0) return false;
    const firstVal = sBlk[pick] >= cnt - sBlk[pick] ? BLK : WHT;
    branches = [
      { pat: null, cell: pick, val: firstVal },
      { pat: null, cell: pick, val: firstVal === BLK ? WHT : BLK },
    ];
  }

  // Node invariant: propagate() drains the dirty queue, so on entry to the
  // branch loop the queue is empty and every line count matches the grid.
  // A branch is therefore undone by restoring plain snapshots of the grid
  // and the counts — no re-deduction of lines the branch never touched.
  const prevFocus = work.focus;
  work.focus = bestCode;
  for (const br of branches) {
    const savedGrid = st.grid.slice();
    const savedRowCount = st.rowCount.slice();
    const savedColCount = st.colCount.slice();
    const savedUnknown = st.unknown;
    if (br.pat) {
      if (isRow) {
        const base = bestCode * st.W;
        for (let c = 0; c < n; c++) if (br.pat[c] !== cells[c]) setCell(st, base + c, br.pat[c]);
      } else {
        const c = bestCode - st.H;
        for (let r = 0; r < n; r++) if (br.pat[r] !== cells[r]) setCell(st, r * st.W + c, br.pat[r]);
      }
    } else {
      const idx = isRow ? bestCode * st.W + br.cell : br.cell * st.W + (bestCode - st.H);
      setCell(st, idx, br.val);
    }
    let ok = false;
    try {
      ok = dfs(st, work);
    } catch (e) {
      st.grid.set(savedGrid);
      st.rowCount.set(savedRowCount);
      st.colCount.set(savedColCount);
      st.unknown = savedUnknown;
      st.qTop = 0;
      st.rowDirty.fill(0);
      st.colDirty.fill(0);
      throw e;
    }
    if (ok) {
      work.focus = prevFocus;
      return true;
    }
    st.grid.set(savedGrid);
    st.rowCount.set(savedRowCount);
    st.colCount.set(savedColCount);
    st.unknown = savedUnknown;
  }
  work.focus = prevFocus;
  return false;
}

// ---------------------------------------------------------------------------
// Probing (singleton consistency): tentatively set each unknown cell to
// each value and propagate; a value that contradicts refutes itself, so
// the opposite value is forced. One wrong cell in a random puzzle usually
// contradicts within a short wave, which makes probing far stronger than
// plain line propagation on the weakly constrained large instances. Probe
// waves spend from the same work budget through a sub-cap: when the share
// runs out, probing stops cleanly with the grid in a consistent state.
// Returns false when the grid itself is contradictory.
// ---------------------------------------------------------------------------

function probeAll(st, work, subCap) {
  const cells = st.scratchLine;
  let changed = true;
  while (changed) {
    changed = false;
    // Most constrained lines first: their skewed cells refute earliest.
    const order = [];
    for (let r = 0; r < st.H; r++) order.push(r);
    for (let c = 0; c < st.W; c++) order.push(st.H + c);
    order.sort((a, b) => {
      const ca = a < st.H ? st.rowCount[a] : st.colCount[a - st.H];
      const cb = b < st.H ? st.rowCount[b] : st.colCount[b - st.H];
      return ca < cb ? -1 : ca > cb ? 1 : a - b;
    });
    for (const code of order) {
      const isRow = code < st.H;
      const L = isRow ? st.rowLines[code] : st.colLines[code - st.H];
      if (isRow) {
        const base = code * st.W;
        for (let c = 0; c < L.n; c++) cells[c] = st.grid[base + c];
      } else {
        const c = code - st.H;
        for (let r = 0; r < L.n; r++) cells[r] = st.grid[r * st.W + c];
      }
      let hasUnknown = false;
      for (let i = 0; i < L.n; i++) if (cells[i] === UNK) { hasUnknown = true; break; }
      if (!hasUnknown) continue;
      const cnt = deduceLine(L, cells, work, true);
      if (cnt < 0) return false;
      if (cnt >= 1e12) continue; // marginals too loose to trust skew ratios
      for (let i = 0; i < L.n; i++) {
        if (cells[i] !== UNK) continue;
        const blk = sBlk[i];
        if (blk === 0 || blk === cnt) continue;
        const minority = blk <= cnt - blk ? BLK : WHT;
        if (Math.min(blk, cnt - blk) * 4 >= cnt) continue; // not skewed enough
        const idx = isRow ? code * st.W + i : i * st.W + (code - st.H);
        const savedGrid = st.grid.slice();
        const savedRowCount = st.rowCount.slice();
        const savedColCount = st.colCount.slice();
        const savedUnknown = st.unknown;
        setCell(st, idx, minority);
        let ok;
        try {
          ok = propagate(st, work);
        } catch (e) {
          st.grid.set(savedGrid);
          st.rowCount.set(savedRowCount);
          st.colCount.set(savedColCount);
          st.unknown = savedUnknown;
          st.qTop = 0;
          st.rowDirty.fill(0);
          st.colDirty.fill(0);
          if (e !== BUDGET_OUT) throw e;
          return true; // probing share exhausted; grid is consistent
        }
        st.grid.set(savedGrid);
        st.rowCount.set(savedRowCount);
        st.colCount.set(savedColCount);
        st.unknown = savedUnknown;
        st.qTop = 0;
        st.rowDirty.fill(0);
        st.colDirty.fill(0);
        if (work.used > subCap) return true;
        if (!ok) {
          setCell(st, idx, minority === BLK ? WHT : BLK);
          let okForce;
          try {
            okForce = propagate(st, work);
          } catch (e) {
            if (e !== BUDGET_OUT) throw e;
            return true;
          }
          if (!okForce) return false;
          changed = true;
          if (st.unknown === 0) return true;
          break; // grid changed: restart the round with fresh counts
        }
      }
      if (changed) break;
    }
  }
  return true;
}

// Probe the unknown cells of one line: for each cell, tentatively set the
// value its line completions use less (the minority value from the sBlk
// marginals of the deduce that produced `cnt`); if propagation refutes it,
// the majority value is forced for real. Returns the number of forced
// cells, or -1 when a forcing contradicts (the node is unsatisfiable).
function probeLineCells(st, work, code, L, cells, cnt) {
  const isRow = code < st.H;
  let forced = 0;
  for (let i = 0; i < L.n; i++) {
    if (cells[i] !== UNK) continue;
    const blk = sBlk[i];
    if (blk === 0 || blk === cnt) continue; // the line itself already forces it
    const minority = blk <= cnt - blk ? BLK : WHT;
    const idx = isRow ? code * st.W + i : i * st.W + (code - st.H);
    const savedGrid = st.grid.slice();
    const savedRowCount = st.rowCount.slice();
    const savedColCount = st.colCount.slice();
    const savedUnknown = st.unknown;
    setCell(st, idx, minority);
    let ok;
    try {
      ok = propagate(st, work);
    } catch (e) {
      st.grid.set(savedGrid);
      st.rowCount.set(savedRowCount);
      st.colCount.set(savedColCount);
      st.unknown = savedUnknown;
      st.qTop = 0;
      st.rowDirty.fill(0);
      st.colDirty.fill(0);
      throw e;
    }
    st.grid.set(savedGrid);
    st.rowCount.set(savedRowCount);
    st.colCount.set(savedColCount);
    st.unknown = savedUnknown;
    st.qTop = 0;
    st.rowDirty.fill(0);
    st.colDirty.fill(0);
    if (!ok) {
      setCell(st, idx, minority === BLK ? WHT : BLK);
      if (!propagate(st, work)) return -1;
      forced++;
      if (isRow) {
        const base = code * st.W;
        for (let c = 0; c < L.n; c++) cells[c] = st.grid[base + c];
      } else {
        const c = code - st.H;
        for (let r = 0; r < L.n; r++) cells[r] = st.grid[r * st.W + c];
      }
    }
  }
  return forced;
}

// ---------------------------------------------------------------------------
// Sequential builder: an iterative (stack-free) finisher used when the
// propagation search reaches the recursion-depth cap. It consumes the
// cells in a given order, keeping only the automaton state of the current
// row and of every column; a value is feasible when both automata can
// still finish their line in the cells that remain (the canF tables).
// Cells already fixed are consumed as forced steps. Chronological
// backtracking; every step is charged to the same deterministic work
// budget, and on budget-out the grid is left for the caller to restore.
// Stage per step: 0 fresh, 1 consumed preset (no alternative), 2 choice.
// ---------------------------------------------------------------------------

const STEP_CHARGE = 8;

// `order` maps each step to a grid index in consumption order (row-major or
// column-major); the two orders search differently enough that a column-major
// retry is a cheap second attempt when the row-major one thrashes.
function buildSearch(st, work, snapshot, order) {
  const W = st.W;
  const H = st.H;
  const grid = st.grid;
  const total = W * H;
  const rowState = new Int32Array(H);
  const colState = new Int32Array(W);
  const rsB = new Int32Array(total);
  const csB = new Int32Array(total);
  const tried = new Uint8Array(total);
  const firstV = new Uint8Array(total);
  const stage = new Uint8Array(total);
  let steps = 0;
  let p = 0;
  while (p >= 0 && p < total) {
    steps++;
    if ((steps & 2047) === 0) {
      work.used += 2048 * STEP_CHARGE;
      if (work.armed && work.used > work.cap) throw BUDGET_OUT;
    }
    const idx = order[p];
    const r = st.cellRow[idx];
    const c = st.cellCol[idx];
    const RL = st.rowLines[r];
    const CL = st.colLines[c];
    if (stage[p] === 0) {
      rsB[p] = rowState[r];
      csB[p] = colState[c];
      if (snapshot[idx] !== UNK) {
        const v = snapshot[idx];
        const rs2 = v === BLK ? RL.nextB[rsB[p]] : RL.nextW[rsB[p]];
        const cs2 = v === BLK ? CL.nextB[csB[p]] : CL.nextW[csB[p]];
        if (
          rs2 < 0 || cs2 < 0 ||
          !RL.canF[rs2 * (RL.n + 1) + (RL.n - c - 1)] ||
          !CL.canF[cs2 * (CL.n + 1) + (CL.n - r - 1)]
        ) {
          p--; // forced cell cannot be consumed: dead end (defensive)
          continue;
        }
        rowState[r] = rs2;
        colState[c] = cs2;
        stage[p] = 1;
        p++;
        continue;
      }
      const needBlk = RL.totalBlack - RL.blacks[rsB[p]];
      firstV[p] = needBlk * 2 >= RL.n - c ? BLK : WHT;
      tried[p] = 0;
      stage[p] = 2;
    }
    if (stage[p] === 1) {
      // Backtracked onto a preset step: unconsume it and keep going back.
      rowState[r] = rsB[p];
      colState[c] = csB[p];
      stage[p] = 0;
      p--;
      continue;
    }
    // Stage 2: try the next untried value for this cell.
    let advanced = false;
    while (tried[p] < 2) {
      const v = tried[p] === 0 ? firstV[p] : firstV[p] === BLK ? WHT : BLK;
      tried[p]++;
      const rs2 = v === BLK ? RL.nextB[rsB[p]] : RL.nextW[rsB[p]];
      const cs2 = v === BLK ? CL.nextB[csB[p]] : CL.nextW[csB[p]];
      if (
        rs2 >= 0 && cs2 >= 0 &&
        RL.canF[rs2 * (RL.n + 1) + (RL.n - c - 1)] &&
        CL.canF[cs2 * (CL.n + 1) + (CL.n - r - 1)]
      ) {
        grid[idx] = v;
        rowState[r] = rs2;
        colState[c] = cs2;
        advanced = true;
        break;
      }
    }
    if (advanced) {
      p++;
    } else {
      grid[idx] = snapshot[idx];
      rowState[r] = rsB[p];
      colState[c] = csB[p];
      stage[p] = 0;
      p--;
    }
  }
  if (p === total) {
    st.unknown = 0;
    return true;
  }
  return false;
}

// Per-puzzle deterministic work budget, by the larger side. One work unit is
// roughly one cell-state visit of a line DP; the caps bound the total search
// effort no matter how hard an unseen instance turns out to be.
function budgetFor(maxDim) {
  if (maxDim <= 30) return 30_000_000;
  if (maxDim <= 50) return 110_000_000;
  return 85_000_000;
}

// Total work pool shared by the whole set, so early puzzles cannot starve
// the later ones and the set's total effort stays bounded.
const SET_POOL = 500_000_000;

function solvePuzzle(W, H, rowClues, colClues, pool) {
  const st = makeState(W, H, rowClues, colClues);
  const tier = budgetFor(Math.max(W, H));
  const work = { used: 0, cap: Math.min(tier, Math.max(pool.left, 3_000_000)), armed: false, depth: 0, focus: -1 };
  let solved = false;
  let snapshot;
  try {
    const okRoot = propagate(st, work);
    snapshot = st.grid.slice();
    if (okRoot && st.unknown > 0) {
      work.armed = true;
      if (Math.max(W, H) > 30) {
        // Probing phase: spend a share of the budget refuting single cells
        // before any tree search; on large random instances this forces
        // far more cells than propagation alone. The biggest instances
        // get a smaller share — at their root almost nothing refutes, and
        // the budget earns more inside the search, where probing runs at
        // every shallow node on the branch line.
        const share = Math.max(W, H) <= 50 ? 0.45 : 0.25;
        const probeCap = work.used + Math.floor((work.cap - work.used) * share);
        if (probeAll(st, work, probeCap) && resync(st, work)) {
          snapshot = st.grid.slice();
          if (st.unknown === 0) solved = true;
        } else {
          st.grid.set(snapshot);
          st.unknown = countUnknown(snapshot);
          resync(st, work);
        }
      }
      if (!solved) {
        solved = dfs(st, work);
      }
    } else if (okRoot) {
      solved = true; // propagation alone finished it
    }
  } catch (e) {
    if (e !== BUDGET_OUT) throw e;
  }
  pool.left -= work.used;
  const g = solved ? st.grid : snapshot;
  const rows = [];
  for (let r = 0; r < H; r++) {
    let line = '';
    const base = r * W;
    for (let c = 0; c < W; c++) line += g[base + c] === BLK ? '#' : '.';
    rows.push(line);
  }
  return rows.join('\n') + '\n';
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNK) n++;
  return n;
}

// Rebuild every line count from the current grid with one full wave. Used
// after phases that write the grid without maintaining counts (builder,
// probing), so the search always starts from a consistent state.
function resync(st, work) {
  st.qTop = 0;
  st.rowDirty.fill(0);
  st.colDirty.fill(0);
  for (let r = 0; r < st.H; r++) {
    st.rowDirty[r] = 1;
    st.queue[st.qTop++] = r;
  }
  for (let c = 0; c < st.W; c++) {
    st.colDirty[c] = 1;
    st.queue[st.qTop++] = st.H + c;
  }
  return propagate(st, work);
}

function rowMajorOrder(W, H) {
  const order = new Int32Array(W * H);
  for (let i = 0; i < order.length; i++) order[i] = i;
  return order;
}

function parsePuzzle(text) {
  const lines = text.split('\n').map((s) => s.trim()).filter((s) => s.length > 0);
  const [W, H] = lines[0].split(/\s+/).map(Number);
  const clue = (s) => {
    const a = s.split(/\s+/).map(Number);
    return a.length === 1 && a[0] === 0 ? [] : a;
  };
  const rowClues = [];
  for (let r = 0; r < H; r++) rowClues.push(clue(lines[1 + r]));
  const colClues = [];
  for (let c = 0; c < W; c++) colClues.push(clue(lines[1 + H + c]));
  return { W, H, rowClues, colClues };
}

function main() {
  if (!existsSync(IN_DIR)) return;
  const pool = { left: SET_POOL };
  const ids = readdirSync(IN_DIR).sort();
  for (const id of ids) {
    const pfile = join(IN_DIR, id, 'puzzle.txt');
    if (!existsSync(pfile)) continue;
    const { W, H, rowClues, colClues } = parsePuzzle(readFileSync(pfile, 'utf8'));
    const out = solvePuzzle(W, H, rowClues, colClues, pool);
    mkdirSync(join(OUT_DIR, id), { recursive: true });
    writeFileSync(join(OUT_DIR, id, 'solution.txt'), out);
  }
}

main();
