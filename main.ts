// Nonogram solver, two phases. Phase A: exact line DP + root probing + DFS with
// randomized restarts (fast on small/medium puzzles). Phase B (for puzzles phase A
// leaves unsolved): pbnsolve-style probing DFS — singleton-consistency probing at
// every search node, kit branching — with deterministic variant rotation
// (value order / branch position) under a shared work pool. Line solves are
// memoized per puzzle (exact cache; results identical, only faster). All budgets
// count line solves (never the clock), so two executions write identical bytes.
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

// ---------- memoized line solver (exact; cleared per puzzle, deterministic) ----------
const lineCache = new Map();
const scratchOut = new Int8Array(128);
// Hash-keyed cache: two 32-bit FNV-style hashes over (lineIdx, pattern) form
// one exact double key; entries verify the pattern bytes, so a hash collision
// costs a recompute, never a wrong result. Keys are per-puzzle (line index +
// pattern): the cache is cleared whenever the puzzle changes.
function solveLineM(line, clue, out, L, keyIdx) {
  let h1 = (2166136261 ^ Math.imul(keyIdx + 1, 16777619)) | 0;
  let h2 = (1234567891 ^ Math.imul(keyIdx + 1, 1103515245)) | 0;
  for (let i = 0; i < L; i++) {
    const v = line[i] + 1;
    h1 = Math.imul(h1 ^ v, 16777619);
    h2 = Math.imul(h2 ^ (v + i), 1103515245);
  }
  const k2 = (h1 >>> 0) * 4294967296 + (h2 >>> 0);
  const hit = lineCache.get(k2);
  if (hit !== undefined) {
    const p = hit.pat;
    let same = p.length === L;
    for (let i = 0; same && i < L; i++) if (p[i] !== line[i]) same = false;
    if (same) {
      if (hit.res === null) return false;
      out.set(hit.res);
      return true;
    }
  }
  const ok = solveLine(line, clue, scratchOut, L);
  if (lineCache.size > 300000) lineCache.clear();
  lineCache.set(k2, { pat: line.slice(0, L), res: ok ? scratchOut.slice(0, L) : null });
  if (!ok) return false;
  out.set(scratchOut.subarray(0, L));
  return true;
}

// ---------- propagation to fixpoint (dirty-line queue) ----------
const lineBuf = new Int8Array(128), lineOut = new Int8Array(128);
function propagate(P, grid, budget, dirtyR, dirtyC, trail) {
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
      if (!solveLineM(lineBuf, rows[y], lineOut, W, y)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (lineOut[x] !== lineBuf[x]) {
          grid[base + x] = lineOut[x];
          if (trail) trail.push(base + x);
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
      if (!solveLineM(lineBuf, cols[x], lineOut, H, H + x)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (lineOut[y] !== lineBuf[y]) {
          grid[y * W + x] = lineOut[y];
          if (trail) trail.push(y * W + x);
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
// Undo-trials: a trial sets the cell on the shared grid, propagates while
// recording every set cell in a trail, captures the values, then undoes.
// Applying (trail, vals) reproduces the trial's grid exactly; no grid copies.
function trialA(P, grid, cell, value, budget) {
  grid[cell] = value;
  const trail = [cell];
  const dR = new Uint8Array(P.H), dC = new Uint8Array(P.W);
  dR[(cell / P.W) | 0] = 1; dC[cell % P.W] = 1;
  const status = propagate(P, grid, budget, dR, dC, trail);
  const vals = new Int8Array(trail.length);
  for (let j = 0; j < trail.length; j++) vals[j] = grid[trail[j]];
  for (const i of trail) grid[i] = UNKNOWN;
  return { status, trail, vals };
}
function probe(P, grid, budget) {
  let status = propagate(P, grid, budget, null, null);
  if (status !== 'stuck') return status;
  const applyTrail = (t) => { for (let j = 0; j < t.trail.length; j++) grid[t.trail[j]] = t.vals[j]; };
  for (let moved = true; moved;) {
    moved = false;
    const { ru, cu } = lineUnknowns(P, grid);
    const cells = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) cells.push(i);
    cells.sort((a, b) => {
      const sa = ru[(a / P.W) | 0] + cu[a % P.W], sb = ru[(b / P.W) | 0] + cu[b % P.W];
      return sa - sb || a - b;
    });
    for (const cell of cells) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trialA(P, grid, cell, FILLED, budget);
      if (a.status === 'budget') return 'budget';
      if (a.status === 'solved') { applyTrail(a); return 'solved'; }
      const b = trialA(P, grid, cell, EMPTY, budget);
      if (b.status === 'budget') return 'budget';
      if (b.status === 'solved' && a.status === 'contradiction') { applyTrail(b); return 'solved'; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction' || b.status === 'contradiction') {
        applyTrail(a.status === 'contradiction' ? b : a);
        changed = true;
      } else {
        const inB = new Map();
        for (let j = 0; j < b.trail.length; j++) inB.set(b.trail[j], b.vals[j]);
        const dR = new Uint8Array(P.H), dC = new Uint8Array(P.W);
        for (let j = 0; j < a.trail.length; j++) {
          const i = a.trail[j];
          if (inB.get(i) === a.vals[j] && grid[i] === UNKNOWN) {
            grid[i] = a.vals[j];
            dR[(i / P.W) | 0] = 1; dC[i % P.W] = 1;
            changed = true;
          }
        }
        if (changed) {
          status = propagate(P, grid, budget, dR, dC);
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

// ---------- phase A: deterministic DFS (probing at the root only) ----------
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

// ---------- phase A: randomized-restart DFS (deterministic PRNG) ----------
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

// ---------- phase B: probing DFS (probing at every node, incremental) ----------
// Propagation that also reports changed lines and threads the unknown count.
function propagateX(P, grid, budget, dirtyR, dirtyC, unkIn, trail) {
  const { W, H, rows, cols } = P;
  const dR = dirtyR ?? new Uint8Array(H).fill(1);
  const dC = dirtyC ?? new Uint8Array(W).fill(1);
  const chR = new Uint8Array(H), chC = new Uint8Array(W);
  const stackR = [], stackC = [];
  for (let y = 0; y < H; y++) if (dR[y]) stackR.push(y);
  for (let x = 0; x < W; x++) if (dC[x]) stackC.push(x);
  let unk = unkIn;
  while (stackR.length || stackC.length) {
    while (stackR.length) {
      const y = stackR.pop();
      if (!dR[y]) continue;
      dR[y] = 0;
      let lu = 0;
      const base = y * W;
      for (let x = 0; x < W; x++) { const v = grid[base + x]; lineBuf[x] = v; if (v === UNKNOWN) lu++; }
      if (lu === 0) continue;
      if (++budget.used > budget.limit) return { status: 'budget', chR, chC, unk };
      if (!solveLineM(lineBuf, rows[y], lineOut, W, y)) return { status: 'contradiction', chR, chC, unk };
      for (let x = 0; x < W; x++) {
        if (lineOut[x] !== lineBuf[x]) {
          grid[base + x] = lineOut[x];
          if (trail) trail.push(base + x);
          unk--; chR[y] = 1; chC[x] = 1;
          if (!dC[x]) { dC[x] = 1; stackC.push(x); }
        }
      }
    }
    while (stackC.length) {
      const x = stackC.pop();
      if (!dC[x]) continue;
      dC[x] = 0;
      let lu = 0;
      for (let y = 0; y < H; y++) { const v = grid[y * W + x]; lineBuf[y] = v; if (v === UNKNOWN) lu++; }
      if (lu === 0) continue;
      if (++budget.used > budget.limit) return { status: 'budget', chR, chC, unk };
      if (!solveLineM(lineBuf, cols[x], lineOut, H, H + x)) return { status: 'contradiction', chR, chC, unk };
      for (let y = 0; y < H; y++) {
        if (lineOut[y] !== lineBuf[y]) {
          grid[y * W + x] = lineOut[y];
          if (trail) trail.push(y * W + x);
          unk--; chC[x] = 1; chR[y] = 1;
          if (!dR[y]) { dR[y] = 1; stackR.push(y); }
        }
      }
    }
  }
  if (unk > 0) return { status: 'stuck', chR, chC, unk };
  return { status: verify(P, grid) ? 'solved' : 'contradiction', chR, chC, unk };
}
// Undo-trial (see trialA): returns {status, trail, vals}; applying (trail,
// vals) to the grid reproduces the trial's grid exactly.
function trialU(P, grid, cell, value, budget, unk) {
  grid[cell] = value;
  const trail = [cell];
  const dR = new Uint8Array(P.H), dC = new Uint8Array(P.W);
  dR[(cell / P.W) | 0] = 1; dC[cell % P.W] = 1;
  const r = propagateX(P, grid, budget, dR, dC, unk - 1, trail);
  const vals = new Int8Array(trail.length);
  for (let j = 0; j < trail.length; j++) vals[j] = grid[trail[j]];
  for (const i of trail) grid[i] = UNKNOWN;
  return { status: r.status, trail, vals };
}
// Probing restricted to cells in active lines (lines changed since the parent
// grid was probed). Restricted probing is sound: trials only set forced cells
// or detect real contradictions; probing fewer cells just learns less.
function probeX(P, grid, budget, seedR, seedC, unkIn) {
  const { W, H } = P;
  const actR = seedR ? seedR.slice() : new Uint8Array(H).fill(1);
  const actC = seedC ? seedC.slice() : new Uint8Array(W).fill(1);
  let r = propagateX(P, grid, budget, seedR, seedC, unkIn);
  let unk = r.unk;
  if (r.status !== 'stuck') return { status: r.status, unk };
  for (let y = 0; y < H; y++) if (r.chR[y]) actR[y] = 1;
  for (let x = 0; x < W; x++) if (r.chC[x]) actC[x] = 1;
  for (let moved = true; moved;) {
    moved = false;
    const { ru, cu } = lineUnknowns(P, grid);
    const cells = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      if (actR[(i / W) | 0] || actC[i % W]) cells.push(i);
    }
    cells.sort((a, b) => {
      const sa = ru[(a / W) | 0] + cu[a % W], sb = ru[(b / W) | 0] + cu[b % W];
      return sa - sb || a - b;
    });
    const applyTrail = (t) => {
      for (let j = 0; j < t.trail.length; j++) {
        const i = t.trail[j];
        grid[i] = t.vals[j];
        actR[(i / W) | 0] = 1; actC[i % W] = 1;
      }
      unk -= t.trail.length;
    };
    for (const cell of cells) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trialU(P, grid, cell, FILLED, budget, unk);
      if (a.status === 'budget') return { status: 'budget', unk };
      if (a.status === 'solved') { applyTrail(a); return { status: 'solved', unk: 0 }; }
      const b = trialU(P, grid, cell, EMPTY, budget, unk);
      if (b.status === 'budget') return { status: 'budget', unk };
      if (b.status === 'solved' && a.status === 'contradiction') { applyTrail(b); return { status: 'solved', unk: 0 }; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', unk };
      let changed = false;
      if (a.status === 'contradiction' || b.status === 'contradiction') {
        // the surviving trial's grid is forced (already a fixpoint)
        applyTrail(a.status === 'contradiction' ? b : a);
        changed = true;
      } else {
        const inB = new Map();
        for (let j = 0; j < b.trail.length; j++) inB.set(b.trail[j], b.vals[j]);
        const dR = new Uint8Array(H), dC = new Uint8Array(W);
        for (let j = 0; j < a.trail.length; j++) {
          const i = a.trail[j];
          if (inB.get(i) === a.vals[j] && grid[i] === UNKNOWN) {
            grid[i] = a.vals[j]; unk--;
            const y = (i / W) | 0, x = i % W;
            actR[y] = 1; actC[x] = 1; dR[y] = 1; dC[x] = 1;
            changed = true;
          }
        }
        if (changed) {
          r = propagateX(P, grid, budget, dR, dC, unk);
          unk = r.unk;
          if (r.status !== 'stuck') return { status: r.status, unk };
          for (let y = 0; y < H; y++) if (r.chR[y]) actR[y] = 1;
          for (let x = 0; x < W; x++) if (r.chC[x]) actC[x] = 1;
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', unk };
}
// Branch target: an unknown cell of the fewest-unknowns line (rows before cols);
// branchPos 'first' picks its first unknown cell, 'last' its last.
function branchCellB(P, grid, branchPos) {
  const { W, H } = P;
  let best = -1, bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1, last = -1;
    const b = y * W;
    for (let x = 0; x < W; x++) if (grid[b + x] === UNKNOWN) { n++; if (first < 0) first = b + x; last = b + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = branchPos === 'last' ? last : first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0, first = -1, last = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; last = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = branchPos === 'last' ? last : first; }
  }
  return best;
}
function solveProbe(P, limit, valueOrder, branchPos) {
  lineCache.clear(); // cache keys are per-puzzle (line index + pattern): never share across puzzles
  const budget = { used: 0, limit };
  let solution = null;
  const order = valueOrder === 'EF' ? [EMPTY, FILLED] : [FILLED, EMPTY];
  const visit = (grid, seedR, seedC, unk, depth) => {
    if (solution || budget.used > budget.limit) return;
    const r = probeX(P, grid, budget, seedR, seedC, unk);
    if (r.status === 'solved') { solution = grid; return; }
    if (r.status !== 'stuck') return;
    const cell = branchCellB(P, grid, branchPos);
    if (cell < 0) return;
    for (const v of order) {
      const g = grid.slice();
      g[cell] = v;
      const sR = new Uint8Array(P.H), sC = new Uint8Array(P.W);
      sR[(cell / P.W) | 0] = 1; sC[cell % P.W] = 1;
      visit(g, sR, sC, r.unk - 1, depth + 1);
      if (solution || budget.used > budget.limit) return;
    }
  };
  visit(new Int8Array(P.W * P.H), null, null, P.W * P.H, 0);
  return { grid: solution, solved: !!solution, work: budget.used };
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
const GLOBAL_BUDGET = 550000;
let globalUsed = 0;
const puzzles = ids.map((id) => ({ id, P: readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')), solved: false, grid: null }));

// Phase A: fast engine per puzzle (same budgets as before; memoized lines).
for (const z of puzzles) {
  const { P } = z;
  lineCache.clear();
  const area = P.W * P.H;
  const hard = area >= 1500;
  const remaining = GLOBAL_BUDGET - globalUsed;
  const left = puzzles.length - puzzles.indexOf(z);
  let cap = Math.max(hard ? 90000 : 60000, Math.floor(remaining / left));
  cap = Math.min(cap, remaining);
  let result = null;
  const a = solveDeterministic(P, Math.min(cap, hard ? 70000 : 40000));
  globalUsed += a.work;
  if (a.solved) result = a;
  else if (!hard && cap - a.work > 5000) {
    const b = solveRandomized(P, cap - a.work, 25000, 7919);
    globalUsed += b.work;
    if (b.solved) result = b;
  }
  if (result && result.solved) {
    z.solved = true;
    z.grid = result.grid;
  } else {
    const grid = new Int8Array(area);
    const b = { used: 0, limit: 10000 };
    propagate(P, grid, b, null, null);
    globalUsed += b.used;
    z.grid = grid;
  }
}

// Phase B: probing-DFS rotation over the puzzles phase A left unsolved.
// Deterministic schedule: hard puzzles by (area, id); escalating round-robin —
// every unsolved puzzle gets a shallow attempt (450k, FE/first) before any
// gets a deeper one (900k EF/first, then 1.4M FE/last and EF/last), with a
// per-puzzle spend limit, all drawn from one shared work pool. (v3: this
// allocation replaced v2's puzzle-major order, which starved later puzzles;
// measured +200k over v2 across the 10 validation sets, zero regressions.)
const PHASE_B_POOL = 3500000;
const ATTEMPT_CAP = 1050000;
const PER_PUZZLE_LIMIT = 2600000;
let pool = PHASE_B_POOL;
const hardList = puzzles
  .filter((z) => !z.solved && z.P.W * z.P.H >= 1500)
  .sort((a, b) => (a.P.W * a.P.H - b.P.W * b.P.H) || (a.id < b.id ? -1 : 1));
const rounds = [['FE', 'first', 450000], ['EF', 'first', 900000], ['FE', 'last', 1400000], ['EF', 'last', 1400000]];
const spentB = new Map(hardList.map((z) => [z, 0]));
for (const [vo, bp, acap] of rounds) {
  if (pool < 150000) break;
  for (const z of hardList) {
    if (z.solved || pool < 150000) continue;
    const spent = spentB.get(z);
    const cap = Math.min(acap, PER_PUZZLE_LIMIT - spent, pool);
    if (cap < 150000) continue;
    const r = solveProbe(z.P, cap, vo, bp);
    pool -= r.work;
    spentB.set(z, spent + r.work);
    if (r.solved) {
      z.solved = true;
      z.grid = r.grid;
    }
  }
}

for (const z of puzzles) {
  mkdirSync(join(O, z.id), { recursive: true });
  writeFileSync(join(O, z.id, 'solution.txt'), gridText(z.P, z.grid));
}
