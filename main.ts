// Nonogram solver: exact line DP + propagation + probing + DFS, with randomized
// restarts on the largest puzzles. All budgets count line solves (never the clock),
// so two executions write identical bytes.
// Cells: 0 unknown, 1 filled, 2 empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;

// ---------- exact line solver (boolean DP over block placements) ----------
let sE = new Int32Array(0), sF = new Int32Array(0), sFwd = new Uint8Array(0), sBwd = new Uint8Array(0), sDiff = new Int32Array(0);
function ensureScratch(n) {
  if (sE.length < n) {
    sE = new Int32Array(n); sF = new Int32Array(n); sDiff = new Int32Array(n + 2);
    sFwd = new Uint8Array(n * n); sBwd = new Uint8Array(n * n);
  }
}
function solveLine(line, clue, out, L) {
  const k = clue.length;
  ensureScratch(Math.max(L + 2, 80));
  const E = sE, F = sF;
  E[0] = 0; F[0] = 0;
  for (let i = 0; i < L; i++) {
    const c = line[i];
    E[i + 1] = E[i] + (c === EMPTY ? 1 : 0);
    F[i + 1] = F[i] + (c === FILLED ? 1 : 0);
  }
  if (k === 0) {
    if (F[L] > 0) return false;
    for (let i = 0; i < L; i++) out[i] = EMPTY;
    return true;
  }
  const W1 = L + 1, W2 = L + 2;
  const fwd = sFwd, bwd = sBwd;
  for (let i = 0; i <= L; i++) fwd[i] = F[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && E[i] - E[s] === 0) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const kb = k * W2;
  for (let i = 0; i <= L; i++) bwd[kb + i] = F[L] - F[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2, next = (j + 1) * W2;
    bwd[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && E[e] - E[i] === 0) {
          if (j === k - 1) ok = bwd[kb + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  const diff = sDiff;
  for (let i = 0; i <= L; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j], self = j * W1, next = (j + 1) * W2;
    for (let s = 0; s + len <= L; s++) {
      if (E[s + len] - E[s] !== 0) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[self + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[kb + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      if (!right) continue;
      diff[s]++; diff[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    const canF = run > 0;
    let canE = false;
    if (line[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canE = true; break; }
      }
    }
    if (!canF && !canE) return false;
    out[c] = canF && canE ? UNKNOWN : canF ? FILLED : EMPTY;
  }
  return true;
}

// ---------- propagation to fixpoint (dirty-line queue) ----------
const lineBuf = new Int8Array(128), lineOut = new Int8Array(128);
function propagate(P, grid, budget, dirtyR, dirtyC) {
  const { W, H, rows, cols } = P;
  const dR = dirtyR ?? new Uint8Array(H).fill(1);
  const dC = dirtyC ?? new Uint8Array(W).fill(1);
  const stackR = [], stackC = [];
  for (let y = 0; y < H; y++) if (dR[y]) stackR.push(y);
  for (let x = 0; x < W; x++) if (dC[x]) stackC.push(x);
  while (stackR.length || stackC.length) {
    while (stackR.length) {
      const y = stackR.pop();
      if (!dR[y]) continue;
      dR[y] = 0;
      let unk = 0;
      const base = y * W;
      for (let x = 0; x < W; x++) { const v = grid[base + x]; lineBuf[x] = v; if (v === UNKNOWN) unk++; }
      if (unk === 0) continue;
      if (++budget.used > budget.limit) return 'budget';
      if (!solveLine(lineBuf, rows[y], lineOut, W)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (lineOut[x] !== lineBuf[x]) {
          grid[base + x] = lineOut[x];
          if (!dC[x]) { dC[x] = 1; stackC.push(x); }
        }
      }
    }
    while (stackC.length) {
      const x = stackC.pop();
      if (!dC[x]) continue;
      dC[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { const v = grid[y * W + x]; lineBuf[y] = v; if (v === UNKNOWN) unk++; }
      if (unk === 0) continue;
      if (++budget.used > budget.limit) return 'budget';
      if (!solveLine(lineBuf, cols[x], lineOut, H)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (lineOut[y] !== lineBuf[y]) {
          grid[y * W + x] = lineOut[y];
          if (!dR[y]) { dR[y] = 1; stackR.push(y); }
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(P, grid) ? 'solved' : 'contradiction';
}

function verify(P, grid) {
  const { W, H, rows, cols } = P;
  const eq = (get, n, clue) => {
    let run = 0, j = 0;
    for (let i = 0; i < n; i++) {
      if (get(i) === FILLED) run++;
      else if (run > 0) { if (clue[j++] !== run) return false; run = 0; }
    }
    if (run > 0) { if (clue[j++] !== run) return false; }
    return j === clue.length;
  };
  for (let y = 0; y < H; y++) if (!eq((x) => grid[y * W + x], W, rows[y])) return false;
  for (let x = 0; x < W; x++) if (!eq((y) => grid[y * W + x], H, cols[x])) return false;
  return true;
}

// ---------- probing (singleton consistency, one pass set until fixpoint) ----------
function trial(P, grid, cell, value, budget) {
  const g = grid.slice();
  g[cell] = value;
  const dR = new Uint8Array(P.H), dC = new Uint8Array(P.W);
  dR[(cell / P.W) | 0] = 1; dC[cell % P.W] = 1;
  const status = propagate(P, g, budget, dR, dC);
  return { grid: g, status };
}
function probe(P, grid, budget) {
  let status = propagate(P, grid, budget, null, null);
  if (status !== 'stuck') return status;
  for (let moved = true; moved;) {
    moved = false;
    // candidate cells: unknowns ordered by (row unknowns + col unknowns), most constrained first
    const { ru, cu } = lineUnknowns(P, grid);
    const cells = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) cells.push(i);
    cells.sort((a, b) => {
      const sa = ru[(a / P.W) | 0] + cu[a % P.W], sb = ru[(b / P.W) | 0] + cu[b % P.W];
      return sa - sb || a - b;
    });
    for (const cell of cells) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(P, grid, cell, FILLED, budget);
      if (a.status === 'budget') return 'budget';
      if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
      const b = trial(P, grid, cell, EMPTY, budget);
      if (b.status === 'budget') return 'budget';
      if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return 'solved'; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
      else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) { grid[i] = a.grid[i]; changed = true; }
        }
        if (changed) {
          status = propagate(P, grid, budget, null, null);
          if (status !== 'stuck') return status;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// ---------- branching ----------
function lineUnknowns(P, grid) {
  const { W, H } = P;
  const ru = new Int32Array(H), cu = new Int32Array(W);
  for (let y = 0; y < H; y++) { let n = 0; const b = y * W; for (let x = 0; x < W; x++) if (grid[b + x] === UNKNOWN) n++; ru[y] = n; }
  for (let x = 0; x < W; x++) { let n = 0; for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++; cu[x] = n; }
  return { ru, cu };
}
function branchCellMin(P, grid) {
  const { W } = P;
  const { ru, cu } = lineUnknowns(P, grid);
  let best = -1, bestScore = Infinity;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const s = ru[(i / W) | 0] + cu[i % W];
    if (s < bestScore) { bestScore = s; best = i; }
  }
  return best;
}

// ---------- deterministic DFS (probing at the root only) ----------
function solveDeterministic(P, limit) {
  const budget = { used: 0, limit };
  let solution = null;
  const visit = (grid, dR, dC, depth) => {
    if (solution || budget.used > budget.limit) return;
    const status = depth === 0 ? probe(P, grid, budget) : propagate(P, grid, budget, dR, dC);
    if (status === 'solved') { solution = grid; return; }
    if (status !== 'stuck') return;
    const cell = branchCellMin(P, grid);
    if (cell < 0) return;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const ndR = new Uint8Array(P.H), ndC = new Uint8Array(P.W);
      ndR[(cell / P.W) | 0] = 1; ndC[cell % P.W] = 1;
      visit(g, ndR, ndC, depth + 1);
      if (solution || budget.used > budget.limit) return;
    }
  };
  visit(new Int8Array(P.W * P.H), null, null, 0);
  return { grid: solution, solved: !!solution, work: budget.used };
}

// ---------- randomized-restart DFS (deterministic PRNG from puzzle + salt) ----------
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function puzzleSeed(P) {
  let h = 2166136261;
  const mix = (n) => { h ^= n + 1; h = Math.imul(h, 16777619); };
  mix(P.W); mix(P.H);
  for (const clue of P.rows) { for (const b of clue) mix(b); mix(0); }
  for (const clue of P.cols) { for (const b of clue) mix(b); mix(0); }
  return h >>> 0;
}
function solveRandomized(P, limit, restartWork, salt) {
  const total = { used: 0, limit };
  const rng = mulberry32(puzzleSeed(P) ^ salt);
  let solution = null;
  while (!solution && total.used < total.limit) {
    const budget = { used: 0, limit: Math.min(restartWork, total.limit - total.used) };
    const baseUsed = total.used;
    const visit = (grid, dR, dC) => {
      if (solution || budget.used > budget.limit) return;
      const status = propagate(P, grid, budget, dR, dC);
      if (status === 'solved') { solution = grid; return; }
      if (status !== 'stuck') return;
      // branch: random unknown cell of a fewest-unknowns line
      const { W, H } = P;
      let bestCount = Infinity, cells = null;
      for (let y = 0; y < H; y++) {
        let n = 0; const cs = [];
        const b = y * W;
        for (let x = 0; x < W; x++) if (grid[b + x] === UNKNOWN) { n++; cs.push(b + x); }
        if (n > 0 && n < bestCount) { bestCount = n; cells = cs; }
      }
      for (let x = 0; x < W; x++) {
        let n = 0; const cs = [];
        for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; cs.push(y * W + x); }
        if (n > 0 && n < bestCount) { bestCount = n; cells = cs; }
      }
      if (!cells) return;
      const cell = cells[(rng() * cells.length) | 0];
      const first = rng() < 0.5 ? FILLED : EMPTY;
      for (const v of [first, first === FILLED ? EMPTY : FILLED]) {
        const g = grid.slice();
        g[cell] = v;
        const ndR = new Uint8Array(H), ndC = new Uint8Array(W);
        ndR[(cell / W) | 0] = 1; ndC[cell % W] = 1;
        visit(g, ndR, ndC);
        if (solution || budget.used > budget.limit) return;
      }
    };
    visit(new Int8Array(P.W * P.H), null, null);
    total.used = baseUsed + budget.used;
    salt = (salt * 1103515245 + 12345) | 0;
  }
  return { grid: solution, solved: !!solution, work: total.used };
}

// ---------- driver ----------
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { W, H, rows: lines.slice(1, 1 + H).map(clue), cols: lines.slice(1 + H, 1 + H + W).map(clue) };
}
function gridText(P, grid) {
  const out = [];
  for (let y = 0; y < P.H; y++) {
    let row = '';
    for (let x = 0; x < P.W; x++) row += grid[y * P.W + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).filter((d) => /^i\d+$/.test(d)).sort();
// Global work budget (line solves) for the whole set: sized so the slowest drawn set
// stays well inside the 60 s wall on a slow shared CPU. Small puzzles use a fraction
// of their caps, leaving the rest for the four large ones.
const GLOBAL_BUDGET = 550000;
let globalUsed = 0;
for (const id of ids) {
  const P = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const area = P.W * P.H;
  const hard = area >= 1500;
  const remaining = GLOBAL_BUDGET - globalUsed;
  const left = ids.length - ids.indexOf(id);
  let cap = Math.max(hard ? 90000 : 60000, Math.floor(remaining / left));
  cap = Math.min(cap, remaining);
  let result = null;
  const a = solveDeterministic(P, Math.min(cap, hard ? 70000 : 40000));
  globalUsed += a.work;
  if (a.solved) result = a;
  else if (cap - a.work > 5000) {
    const b = solveRandomized(P, cap - a.work, 25000, 7919);
    globalUsed += b.work;
    if (b.solved) result = b;
  }
  let grid;
  if (result && result.solved) grid = result.grid;
  else {
    // best-effort partial grid (valid format; unknown cells written empty)
    grid = new Int8Array(area);
    const b = { used: 0, limit: 10000 };
    propagate(P, grid, b, null, null);
    globalUsed += b.used;
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(P, grid));
}
