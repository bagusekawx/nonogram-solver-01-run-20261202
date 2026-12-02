// Nonogram solver: DP line propagation plus deterministic cell search. Cells: -1 unknown, 0 empty, 1 filled.
// No clocks, no randomness: the same input always yields the same bytes.
// Effort is capped by fixed probe/node budgets per puzzle, never wall time.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Deterministic work budget: one unit per line-DP pass. When it runs out,
// solving stops and the best grid so far is written. Count-based, so two
// runs always produce the same bytes regardless of machine speed.
let workLeft = 0;
const BUDGET_OUT = { budget: true };

// Line DP over (block, run) states, code = block * 128 + run, where run is
// the filled length inside `block` so far (0 = between blocks).
function lineStep(clues: number[], state: number, v: number): number {
  const b = (state / 128) | 0; const r = state % 128;
  if (v === 0) {
    if (r === 0) return state;
    return r === clues[b] ? (b + 1) * 128 : -1;
  }
  if (b >= clues.length) return -1;
  if (r === 0) return b * 128 + 1;
  return r < clues[b] ? state + 1 : -1;
}

function acceptsAt(clues: number[], state: number): boolean {
  const b = (state / 128) | 0; const r = state % 128;
  return (b === clues.length && r === 0) || (clues.length > 0 && b === clues.length - 1 && r === clues[b]);
}

// Forward reachable state lists per position; null on contradiction.
function lineForward(clues: number[], cells: Int8Array): number[][] | null {
  if (--workLeft < 0) throw BUDGET_OUT;
  const n = cells.length;
  const seen = new Uint8Array((clues.length + 1) * 128);
  let stamp = 1;
  const fwd: number[][] = [[0]];
  for (let i = 0; i < n; i++) {
    const next: number[] = [];
    stamp++;
    for (const s of fwd[i]) {
      if (cells[i] !== 1) { const t = lineStep(clues, s, 0); if (t >= 0 && seen[t] !== stamp) { seen[t] = stamp; next.push(t); } }
      if (cells[i] !== 0) { const t = lineStep(clues, s, 1); if (t >= 0 && seen[t] !== stamp) { seen[t] = stamp; next.push(t); } }
    }
    if (next.length === 0) return null;
    fwd.push(next);
  }
  return fwd;
}

// Good state lists per position (can still reach an accept); null if none.
function lineGood(clues: number[], cells: Int8Array, fwd: number[][]): number[][] | null {
  if (--workLeft < 0) throw BUDGET_OUT;
  const n = cells.length;
  const inNext = new Uint8Array((clues.length + 1) * 128);
  const good: number[][] = new Array(n + 1);
  good[n] = fwd[n].filter((s) => acceptsAt(clues, s));
  if (good[n].length === 0) return null;
  for (const s of good[n]) inNext[s] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const keep: number[] = [];
    for (const s of fwd[i]) {
      let ok = false;
      if (cells[i] !== 1) { const t = lineStep(clues, s, 0); if (t >= 0 && inNext[t]) ok = true; }
      if (!ok && cells[i] !== 0) { const t = lineStep(clues, s, 1); if (t >= 0 && inNext[t]) ok = true; }
      if (ok) keep.push(s);
    }
    for (const s of good[i + 1]) inNext[s] = 0;
    for (const s of keep) inNext[s] = 1;
    good[i] = keep;
  }
  return good;
}

// Force every cell that all completions of the line agree on.
// Returns -1 contradiction, 0 no change, 1 changed.
function squeezeLine(clues: number[], cells: Int8Array): number {
  const fwd = lineForward(clues, cells);
  if (!fwd) return -1;
  const good = lineGood(clues, cells, fwd);
  if (!good) return -1;
  const inNext = new Uint8Array((clues.length + 1) * 128);
  let changed = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] !== -1) continue;
    for (const s of good[i + 1]) inNext[s] = 1;
    let canEmpty = false; let canFill = false;
    for (const s of good[i]) {
      const t0 = lineStep(clues, s, 0); if (t0 >= 0 && inNext[t0]) canEmpty = true;
      const t1 = lineStep(clues, s, 1); if (t1 >= 0 && inNext[t1]) canFill = true;
      if (canEmpty && canFill) break;
    }
    for (const s of good[i + 1]) inNext[s] = 0;
    if (canEmpty !== canFill) { cells[i] = canFill ? 1 : 0; changed = 1; }
  }
  return changed;
}

interface Puzzle { w: number; h: number; rowClues: number[][]; colClues: number[][] }

function readPuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const parseClue = (s: string): number[] => {
    const nums = (s ?? '').trim().split(/\s+/).filter((t) => t.length > 0).map(Number);
    return nums.length === 1 && nums[0] === 0 ? [] : nums;
  };
  const rowClues: number[][] = [];
  const colClues: number[][] = [];
  for (let y = 0; y < h; y++) rowClues.push(parseClue(lines[1 + y]));
  for (let x = 0; x < w; x++) colClues.push(parseClue(lines[1 + h + x]));
  return { w, h, rowClues, colClues };
}

function propagate(p: Puzzle, grid: Int8Array, dirtyRows: Set<number>, dirtyCols: Set<number>): boolean {
  const rowBuf = new Int8Array(p.w);
  const colBuf = new Int8Array(p.h);
  while (dirtyRows.size > 0 || dirtyCols.size > 0) {
    for (const y of [...dirtyRows]) {
      dirtyRows.delete(y);
      let hasUnknown = false;
      for (let x = 0; x < p.w; x++) { rowBuf[x] = grid[y * p.w + x]; if (rowBuf[x] === -1) hasUnknown = true; }
      if (!hasUnknown) continue;
      const before = Int8Array.from(rowBuf);
      const r = squeezeLine(p.rowClues[y], rowBuf);
      if (r < 0) return false;
      if (r > 0) for (let x = 0; x < p.w; x++) if (rowBuf[x] !== before[x]) { grid[y * p.w + x] = rowBuf[x]; dirtyCols.add(x); }
    }
    for (const x of [...dirtyCols]) {
      dirtyCols.delete(x);
      let hasUnknown = false;
      for (let y = 0; y < p.h; y++) { colBuf[y] = grid[y * p.w + x]; if (colBuf[y] === -1) hasUnknown = true; }
      if (!hasUnknown) continue;
      const before = Int8Array.from(colBuf);
      const r = squeezeLine(p.colClues[x], colBuf);
      if (r < 0) return false;
      if (r > 0) for (let y = 0; y < p.h; y++) if (colBuf[y] !== before[y]) { grid[y * p.w + x] = colBuf[y]; dirtyRows.add(y); }
    }
  }
  return true;
}

function solvePuzzle(p: Puzzle, nodeBudget: number, workBudget: number): Int8Array {
  workLeft = workBudget;
  const grid = new Int8Array(p.w * p.h).fill(-1);
  const allRows = new Set<number>(); const allCols = new Set<number>();
  for (let y = 0; y < p.h; y++) allRows.add(y);
  for (let x = 0; x < p.w; x++) allCols.add(x);
  try {
    if (!propagate(p, grid, allRows, allCols)) return grid;
  } catch (e) {
    if (e === BUDGET_OUT) return grid;
    throw e;
  }
  const best = Int8Array.from(grid);
  let nodes = 0;
  const search = (g: Int8Array): Int8Array | null => {
    // Branch on the unknown cell whose row+col hold the fewest unknowns.
    const rowUnknown = new Int32Array(p.h);
    const colUnknown = new Int32Array(p.w);
    for (let y = 0; y < p.h; y++) for (let x = 0; x < p.w; x++) if (g[y * p.w + x] === -1) { rowUnknown[y]++; colUnknown[x]++; }
    let bestIdx = -1; let bestScore = Infinity;
    for (let i = 0; i < g.length; i++) {
      if (g[i] !== -1) continue;
      const score = rowUnknown[(i / p.w) | 0] + colUnknown[i % p.w];
      if (score < bestScore) { bestScore = score; bestIdx = i; }
    }
    if (bestIdx === -1) return g;
    if (++nodes > nodeBudget) return null;
    const bx = bestIdx % p.w; const by = (bestIdx / p.w) | 0;
    for (const val of [1, 0]) {
      const next = Int8Array.from(g);
      next[bestIdx] = val;
      if (propagate(p, next, new Set([by]), new Set([bx]))) {
        const done = search(next);
        if (done) return done;
      }
      if (nodes > nodeBudget) return null;
    }
    return null;
  };
  try {
    return search(grid) ?? best;
  } catch (e) {
    if (e === BUDGET_OUT) return best;
    throw e;
  }
}

for (const id of readdirSync(IN_DIR).sort()) {
  const puzzle = readPuzzle(readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8'));
  const side = Math.max(puzzle.w, puzzle.h);
  const nodes = 100000;
  const work = side <= 30 ? 30000 : side <= 50 ? 80000 : 80000;
  const solved = solvePuzzle(puzzle, nodes, work);
  const rows: string[] = [];
  for (let y = 0; y < puzzle.h; y++) {
    let line = '';
    for (let x = 0; x < puzzle.w; x++) line += solved[y * puzzle.w + x] === 1 ? '#' : '.';
    rows.push(line);
  }
  mkdirSync(join(OUT_DIR, id), { recursive: true });
  writeFileSync(join(OUT_DIR, id, 'solution.txt'), rows.join('\n') + '\n');
}
