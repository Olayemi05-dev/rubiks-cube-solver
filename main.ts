// main.ts — Rubik's Cube solver for the make.fun bounty
// "Build the best Rubik's Cube solver, 6 December 2026".
//
// Two-phase solver, written fresh in this session from the solver's own
// design. One run answers 10 instances: each /input/<id>/cube.txt holds a
// 54-letter facelet string (Kociemba order, faces U, R, F, D, L, B); the
// program writes /output/<id>/solution.txt with a whitespace-separated
// move string. Scoring is in the half-turn metric, so short solutions win.
//
// Method:
//   Phase 1 reaches the subgroup G1 = <U,D,R2,L2,F2,B2>: every corner and
//   edge correctly oriented and the four middle-layer (E-slice) edges back
//   in the middle layer. Coordinates: corner twist (3^7 = 2187), edge flip
//   (2^11 = 2048) and the E-slice combination (C(12,4) = 495). Pruning
//   tables are exact breadth-first distances: a combined twist x flip
//   table and a slice-combination table.
//   Phase 2 solves inside G1 with the ten moves U,D (any power) and R2,
//   L2, F2, B2. Coordinates: corner permutation (8!), permutation of the
//   eight U/D edges (8!) and permutation of the four slice edges (4!).
//   Pruning tables are exact BFS distances for (corner perm x slice perm)
//   and (edge perm x slice perm).
//   Both phases are searched with iterative-deepening depth-first search
//   (IDA*), which is exact for the depth it is run at. Several phase-1
//   solutions at the minimal depth are tried, and for each the shortest
//   phase-2 finish is found, keeping the best total. The same cube is
//   solved from six whole-cube rotations (each face on top in turn) and
//   the best total over all views is kept; moves are mapped back to the
//   original orientation. Moves straddling the phase boundary on the same
//   face are merged.
//   All budgets are node counts, never the wall clock, so two executions
//   produce byte-identical output.

import * as fs from 'node:fs';
import * as path from 'node:path';

export const FACES = 'URFDLB';

// Opposite face of each face (U<->D, R<->L, F<->B).
const OPP = [3, 4, 5, 0, 1, 2];

// ---------------------------------------------------------------------------
// The cube model. A face turn is stored destination-indexed: for a move,
// cp[to] is the corner position whose cubie moves to position `to`, and
// co[to] is the orientation twist added at `to` (and likewise ep/eo for
// edges). Applying a move m to a state: newCp[to] = cp[m.cp[to]],
// newCo[to] = (co[m.cp[to]] + m.co[to]) % 3, and the same for edges mod 2.
// ---------------------------------------------------------------------------

// The six face turns, corners URF UFL ULB UBR DFR DLF DBL DRB and edges
// UR UF UL UB DR DF DL DB FR FL BL BR.
const BASIC_CP = [
  [3, 0, 1, 2, 4, 5, 6, 7],
  [4, 1, 2, 0, 7, 5, 6, 3],
  [1, 5, 2, 3, 0, 4, 6, 7],
  [0, 1, 2, 3, 5, 6, 7, 4],
  [0, 2, 6, 3, 4, 1, 5, 7],
  [0, 1, 3, 7, 4, 5, 2, 6],
];
const BASIC_CO = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [2, 0, 0, 1, 1, 0, 0, 2],
  [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 0, 0, 2, 1, 0],
  [0, 0, 1, 2, 0, 0, 2, 1],
];
const BASIC_EP = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11],
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0],
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11],
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11],
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11],
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7],
];
const BASIC_EO = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];

// Compose move A followed by move B into one move.
function composeMove(A, B) {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let to = 0; to < 8; to++) {
    const from = B.cp[to];
    cp[to] = A.cp[from];
    co[to] = (A.co[from] + B.co[to]) % 3;
  }
  for (let to = 0; to < 12; to++) {
    const from = B.ep[to];
    ep[to] = A.ep[from];
    eo[to] = (A.eo[from] + B.eo[to]) % 2;
  }
  return { cp, co, ep, eo };
}

// The 18 moves: move m = face * 3 + power, power 0 = quarter turn,
// 1 = half turn, 2 = counter-quarter. Flat arrays, destination-indexed.
const MCp = new Int8Array(18 * 8);
const MCo = new Int8Array(18 * 8);
const MEp = new Int8Array(18 * 12);
const MEo = new Int8Array(18 * 12);
for (let f = 0; f < 6; f++) {
  let cur = {
    cp: BASIC_CP[f].slice(),
    co: BASIC_CO[f].slice(),
    ep: BASIC_EP[f].slice(),
    eo: BASIC_EO[f].slice(),
  };
  for (let p = 0; p < 3; p++) {
    const m = f * 3 + p;
    for (let i = 0; i < 8; i++) {
      MCp[m * 8 + i] = cur.cp[i];
      MCo[m * 8 + i] = cur.co[i];
    }
    for (let i = 0; i < 12; i++) {
      MEp[m * 12 + i] = cur.ep[i];
      MEo[m * 12 + i] = cur.eo[i];
    }
    const base = {
      cp: BASIC_CP[f].slice(),
      co: BASIC_CO[f].slice(),
      ep: BASIC_EP[f].slice(),
      eo: BASIC_EO[f].slice(),
    };
    cur = composeMove(cur, base);
  }
}

export function moveName(m) {
  return FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];
}

// A cube state: cp/co (8 corners), ep/eo (12 edges), plain arrays.
export function solvedCube() {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7],
    co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
}

export function cloneCube(c) {
  return { cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() };
}

export function applyMove(c, m) {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  const b8 = m * 8;
  const b12 = m * 12;
  for (let to = 0; to < 8; to++) {
    const from = MCp[b8 + to];
    cp[to] = c.cp[from];
    co[to] = (c.co[from] + MCo[b8 + to]) % 3;
  }
  for (let to = 0; to < 12; to++) {
    const from = MEp[b12 + to];
    ep[to] = c.ep[from];
    eo[to] = (c.eo[from] + MEo[b12 + to]) % 2;
  }
  c.cp = cp;
  c.co = co;
  c.ep = ep;
  c.eo = eo;
  return c;
}

export function applyMoves(c, moves) {
  for (let i = 0; i < moves.length; i++) applyMove(c, moves[i]);
  return c;
}

export function isSolved(c) {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

// ---------------------------------------------------------------------------
// Facelets. The 54-letter string is Kociemba order: faces U, R, F, D, L, B,
// nine facelets each, read row by row as seen from outside with U up.
// ---------------------------------------------------------------------------

const CF = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EF = [
  [5, 10], [7, 19], [3, 37], [1, 46],
  [32, 16], [28, 25], [30, 43], [34, 52],
  [23, 12], [21, 41], [50, 39], [48, 14],
];
const CCOL = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const ECOL = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

export function fromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const c = solvedCube();
  const seenC = new Set();
  const seenE = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CF[i][ori]] !== 'U' && s[CF[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const a = s[CF[i][ori]];
    const b = s[CF[i][(ori + 1) % 3]];
    const d = s[CF[i][(ori + 2) % 3]];
    let j = -1;
    for (let k = 0; k < 8; k++) {
      if (CCOL[k][0] === a && CCOL[k][1] === b && CCOL[k][2] === d) { j = k; break; }
    }
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    c.cp[i] = j;
    c.co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EF[i][0]];
    const b = s[EF[i][1]];
    let j = -1;
    let o = 0;
    for (let k = 0; k < 12; k++) {
      if (ECOL[k][0] === a && ECOL[k][1] === b) { j = k; o = 0; break; }
    }
    if (j < 0) {
      for (let k = 0; k < 12; k++) {
        if (ECOL[k][0] === b && ECOL[k][1] === a) { j = k; o = 1; break; }
      }
    }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    c.ep[i] = j;
    c.eo[i] = o;
  }
  return c;
}

export function toFacelets(c) {
  const out = new Array(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) {
    for (let n = 0; n < 3; n++) {
      out[CF[i][(n + c.co[i]) % 3]] = CCOL[c.cp[i]][n];
    }
  }
  for (let i = 0; i < 12; i++) {
    for (let n = 0; n < 2; n++) {
      out[EF[i][(n + c.eo[i]) % 2]] = ECOL[c.ep[i]][n];
    }
  }
  return out.join('');
}

// ---------------------------------------------------------------------------
// Coordinates: factorials, powers, binomials, permutation ranking.
// ---------------------------------------------------------------------------

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const POW3 = [1, 3, 9, 27, 81, 243, 729, 2187];
const POW2 = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048];
const CNK = [];
for (let n = 0; n <= 12; n++) {
  CNK.push(new Array(13).fill(0));
  CNK[n][0] = 1;
  for (let k = 1; k <= n; k++) CNK[n][k] = CNK[n - 1][k - 1] + CNK[n - 1][k];
}
function cnk(n, k) {
  if (k < 0 || k > n || n < 0) return 0;
  return CNK[n][k];
}

// Factorial-number-system rank of a permutation of 0..n-1.
export function permRank(a) {
  const n = a.length;
  let r = 0;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (a[j] < a[i]) c++;
    r += c * FACT[n - 1 - i];
  }
  return r;
}

export function permUnrank(r, n) {
  const a = new Array(n);
  const used = new Array(n).fill(false);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    let c = (r / f) | 0;
    r -= c * f;
    let v = -1;
    for (let k = 0; k < n; k++) {
      if (!used[k]) {
        if (c === 0) { v = k; break; }
        c--;
      }
    }
    a[i] = v;
    used[v] = true;
  }
  return a;
}

// Corner twist: base-3 number of co[0..6]; co[7] follows from the sum.
export function twistFromCo(co) {
  let t = 0;
  for (let i = 0; i < 7; i++) t += co[i] * POW3[6 - i];
  return t;
}
export function coFromTwist(t) {
  const co = new Array(8);
  let sum = 0;
  for (let i = 0; i < 7; i++) {
    co[i] = (t / POW3[6 - i]) | 0;
    t -= co[i] * POW3[6 - i];
    sum += co[i];
  }
  co[7] = (3 - (sum % 3)) % 3;
  return co;
}

// Edge flip: base-2 number of eo[0..10]; eo[11] follows from parity.
export function flipFromEo(eo) {
  let f = 0;
  for (let i = 0; i < 11; i++) f += eo[i] * POW2[10 - i];
  return f;
}
export function eoFromFlip(f) {
  const eo = new Array(12);
  let sum = 0;
  for (let i = 0; i < 11; i++) {
    eo[i] = (f / POW2[10 - i]) | 0;
    f -= eo[i] * POW2[10 - i];
    sum += eo[i];
  }
  eo[11] = sum % 2;
  return eo;
}

// E-slice combination: rank of the sorted positions of the four slice
// edges (ep values 8..11) among the twelve edge positions. The solved
// combination {8,9,10,11} has rank 494.
export function combFromEp(ep) {
  const pos = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) pos.push(i);
  return combRank(pos);
}
function combRank(pos) {
  // pos sorted ascending, four entries.
  return cnk(pos[3], 4) + cnk(pos[2], 3) + cnk(pos[1], 2) + cnk(pos[0], 1);
}
export function combUnrank(rank) {
  const pos = new Array(4);
  let r = rank;
  for (let k = 4; k >= 1; k--) {
    let p = k - 1;
    while (cnk(p + 1, k) <= r) p++;
    pos[k - 1] = p;
    r -= cnk(p, k);
  }
  return pos;
}
const SLICE_SOLVED = 494;

// ---------------------------------------------------------------------------
// Coordinate move tables (built once at startup from the cubie moves).
// ---------------------------------------------------------------------------

// Phase-2 moves: U, D in any power, R2, L2, F2, B2.
const P2MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];

let twistMove;
let flipMove;
let combMove;
let cpMove2;
let epMove2;
let spMove2;

export function buildMoveTables() {
  twistMove = new Uint16Array(2187 * 18);
  for (let t = 0; t < 2187; t++) {
    const co = coFromTwist(t);
    for (let m = 0; m < 18; m++) {
      const b = m * 8;
      const nc = new Array(8);
      for (let to = 0; to < 8; to++) nc[to] = (co[MCp[b + to]] + MCo[b + to]) % 3;
      twistMove[t * 18 + m] = twistFromCo(nc);
    }
  }
  flipMove = new Uint16Array(2048 * 18);
  for (let f = 0; f < 2048; f++) {
    const eo = eoFromFlip(f);
    for (let m = 0; m < 18; m++) {
      const b = m * 12;
      const ne = new Array(12);
      for (let to = 0; to < 12; to++) ne[to] = (eo[MEp[b + to]] + MEo[b + to]) % 2;
      flipMove[f * 18 + m] = flipFromEo(ne);
    }
  }
  combMove = new Uint16Array(495 * 18);
  for (let c = 0; c < 495; c++) {
    const pos = combUnrank(c);
    const inSet = new Array(12).fill(false);
    for (let i = 0; i < 4; i++) inSet[pos[i]] = true;
    for (let m = 0; m < 18; m++) {
      const b = m * 12;
      const np = [];
      for (let to = 0; to < 12; to++) if (inSet[MEp[b + to]]) np.push(to);
      combMove[c * 18 + m] = combRank(np);
    }
  }
  cpMove2 = new Uint16Array(40320 * 10);
  for (let c = 0; c < 40320; c++) {
    const cp = permUnrank(c, 8);
    for (let j = 0; j < 10; j++) {
      const m = P2MOVES[j];
      const b = m * 8;
      const nc = new Array(8);
      for (let to = 0; to < 8; to++) nc[to] = cp[MCp[b + to]];
      cpMove2[c * 10 + j] = permRank(nc);
    }
  }
  epMove2 = new Uint16Array(40320 * 10);
  for (let e = 0; e < 40320; e++) {
    const ep = permUnrank(e, 8);
    for (let j = 0; j < 10; j++) {
      const m = P2MOVES[j];
      const b = m * 12;
      const ne = new Array(8);
      for (let to = 0; to < 8; to++) ne[to] = ep[MEp[b + to]];
      epMove2[e * 10 + j] = permRank(ne);
    }
  }
  spMove2 = new Uint16Array(24 * 10);
  for (let s = 0; s < 24; s++) {
    const sp = permUnrank(s, 4);
    for (let j = 0; j < 10; j++) {
      const m = P2MOVES[j];
      const b = m * 12;
      const ns = new Array(4);
      for (let k = 0; k < 4; k++) ns[k] = sp[MEp[b + 8 + k] - 8];
      spMove2[s * 10 + j] = permRank(ns);
    }
  }
}

// ---------------------------------------------------------------------------
// Pruning tables: exact breadth-first distances from the solved coordinate.
// ---------------------------------------------------------------------------

let twFl; // (twist, flip) -> distance, index twist*2048+flip
let combPr; // slice combination -> distance
let cpSl; // (corner perm, slice perm) -> distance, index cp*24+sp
let epSl; // (edge perm, slice perm) -> distance, index ep*24+sp
let twistComb; // (twist, slice comb) -> distance, index twist*495+comb
let flipComb; // (flip, slice comb) -> distance, index flip*495+comb

function bfsGeneric(nStates, nMoves, next, start) {
  const table = new Uint8Array(nStates);
  table.fill(255);
  const q = new Int32Array(nStates);
  table[start] = 0;
  q[0] = start;
  let head = 0;
  let tail = 1;
  while (head < tail) {
    const s = q[head++];
    const d = table[s] + 1;
    for (let m = 0; m < nMoves; m++) {
      const ns = next(s, m);
      if (table[ns] === 255) {
        table[ns] = d;
        q[tail++] = ns;
      }
    }
  }
  return table;
}

export function buildPruningTables() {
  twFl = bfsGeneric(2187 * 2048, 18, (s, m) => {
    const tw = (s / 2048) | 0;
    const fl = s & 2047;
    return twistMove[tw * 18 + m] * 2048 + flipMove[fl * 18 + m];
  }, 0);
  combPr = bfsGeneric(495, 18, (s, m) => combMove[s * 18 + m], SLICE_SOLVED);
  cpSl = bfsGeneric(40320 * 24, 10, (s, m) => {
    const cp = (s / 24) | 0;
    const sp = s % 24;
    return cpMove2[cp * 10 + m] * 24 + spMove2[sp * 10 + m];
  }, 0);
  epSl = bfsGeneric(40320 * 24, 10, (s, m) => {
    const ep = (s / 24) | 0;
    const sp = s % 24;
    return epMove2[ep * 10 + m] * 24 + spMove2[sp * 10 + m];
  }, 0);
  // Combined slice/orientation tables: the exact distance to (twist 0 and
  // slice in place) and to (flip 0 and slice in place). These capture the
  // coupling between the slice and each orientation, so they prune much
  // harder than the separate tables on their own.
  twistComb = bfsGeneric(2187 * 495, 18, (s, m) => {
    const tw = (s / 495) | 0;
    const sl = s % 495;
    return twistMove[tw * 18 + m] * 495 + combMove[sl * 18 + m];
  }, SLICE_SOLVED);
  flipComb = bfsGeneric(2048 * 495, 18, (s, m) => {
    const fl = (s / 495) | 0;
    const sl = s % 495;
    return flipMove[fl * 18 + m] * 495 + combMove[sl * 18 + m];
  }, SLICE_SOLVED);
}

// ---------------------------------------------------------------------------
// Search. Node caps are fixed counts, so the work (and the output) does
// not depend on the clock.
// ---------------------------------------------------------------------------

let nodes1 = 0;
let nodes2 = 0;
let P1_CAP = 25000000; // phase-1 nodes per cube, all views and depths
let P2_CAP = 30000000; // phase-2 nodes per cube, all views
let K1 = 1000; // phase-1 solutions collected per (view, depth)

export function getTables() {
  return { twistMove, flipMove, combMove, cpMove2, epMove2, spMove2, twFl, combPr, cpSl, epSl, twistComb, flipComb };
}
export function debugPhase1(tw, fl, sl, depth, maxSols) {
  return collectPhase1(tw, fl, sl, depth, maxSols);
}
export function debugPhase2(cp, ep, sp, maxDepth) {
  return searchPhase2(cp, ep, sp, maxDepth);
}
export function setBudgets(p1, p2, k1) {
  P1_CAP = p1;
  P2_CAP = p2;
  K1 = k1;
}
export function nodeCounts() {
  return { nodes1, nodes2 };
}
export function resetNodes() {
  nodes1 = 0;
  nodes2 = 0;
}

// Lower bound on the phase-1 depth from a (twist, flip, slice) state: the
// strongest of the four pruning tables.
function phase1Bound(tw, fl, sl) {
  let b = twFl[tw * 2048 + fl];
  const hc = combPr[sl];
  if (hc > b) b = hc;
  const htc = twistComb[tw * 495 + sl];
  if (htc > b) b = htc;
  const hfc = flipComb[fl * 495 + sl];
  if (hfc > b) b = hfc;
  return b;
}

// Phase-1 depth-first search collecting up to maxSols solutions at exactly
// `depth` moves. Same-face moves never follow each other, and of a pair of
// opposite faces only one order is tried (they commute), which keeps the
// search complete while cutting duplicate sequences.
function dfs1(tw, fl, sl, depth, prevFace, seq, sols, maxSols) {
  nodes1++;
  if (nodes1 > P1_CAP || sols.length >= maxSols) return;
  if (depth === 0) {
    if (tw === 0 && fl === 0 && sl === SLICE_SOLVED) sols.push(seq.slice());
    return;
  }
  const h = twFl[tw * 2048 + fl];
  const hc = combPr[sl];
  const htc = twistComb[tw * 495 + sl];
  const hfc = flipComb[fl * 495 + sl];
  let bound = h;
  if (hc > bound) bound = hc;
  if (htc > bound) bound = htc;
  if (hfc > bound) bound = hfc;
  if (bound > depth) return;
  for (let m = 0; m < 18; m++) {
    const f = (m / 3) | 0;
    if (f === prevFace) continue;
    if (OPP[f] === prevFace && f < prevFace) continue;
    seq.push(m);
    dfs1(
      twistMove[tw * 18 + m],
      flipMove[fl * 18 + m],
      combMove[sl * 18 + m],
      depth - 1, f, seq, sols, maxSols,
    );
    seq.pop();
    if (sols.length >= maxSols || nodes1 > P1_CAP) return;
  }
}

function collectPhase1(tw, fl, sl, depth, maxSols) {
  const sols = [];
  dfs1(tw, fl, sl, depth, -1, [], sols, maxSols);
  return sols;
}

// Phase-2 depth-first search; returns the move list of the first solution
// found at exactly `depth` moves, or null.
function dfs2(cp, ep, sp, depth, prevFace, seq) {
  nodes2++;
  if (nodes2 > P2_CAP) return false;
  if (depth === 0) return cp === 0 && ep === 0 && sp === 0;
  const h = cpSl[cp * 24 + sp];
  const he = epSl[ep * 24 + sp];
  if ((h > he ? h : he) > depth) return false;
  for (let j = 0; j < 10; j++) {
    const m = P2MOVES[j];
    const f = (m / 3) | 0;
    if (f === prevFace) continue;
    if (OPP[f] === prevFace && f < prevFace) continue;
    seq.push(m);
    if (dfs2(cpMove2[cp * 10 + j], epMove2[ep * 10 + j], spMove2[sp * 10 + j], depth - 1, f, seq)) return true;
    seq.pop();
    if (nodes2 > P2_CAP) return false;
  }
  return false;
}

function searchPhase2(cp, ep, sp, maxDepth) {
  const lb = cpSl[cp * 24 + sp];
  const le = epSl[ep * 24 + sp];
  const start = lb > le ? lb : le;
  for (let d = start; d <= maxDepth; d++) {
    const seq = [];
    if (dfs2(cp, ep, sp, d, -1, seq)) return seq;
    if (nodes2 > P2_CAP) return null;
  }
  return null;
}

// Merge two move lists, combining the boundary moves when they are on the
// same face (quarter+quarter=half, and so on; opposite powers cancel).
export function mergeMoves(a, b) {
  if (a.length === 0) return b.slice();
  if (b.length === 0) return a.slice();
  const la = a[a.length - 1];
  const fb = b[0];
  if (((la / 3) | 0) !== ((fb / 3) | 0)) return a.concat(b);
  const qa = la % 3 === 0 ? 1 : la % 3 === 1 ? 2 : 3;
  const qb = fb % 3 === 0 ? 1 : fb % 3 === 1 ? 2 : 3;
  const q = (qa + qb) % 4;
  const out = a.slice(0, -1);
  if (q === 1) out.push(((la / 3) | 0) * 3 + 0);
  else if (q === 2) out.push(((la / 3) | 0) * 3 + 1);
  else if (q === 3) out.push(((la / 3) | 0) * 3 + 2);
  return out.concat(b.slice(1));
}

// ---------------------------------------------------------------------------
// Whole-cube rotations, for the six views. A rotation is a 3x3 matrix over
// -1/0/1 acting on 3D positions; facelets are permuted by matching their
// position and outward normal after the rotation.
// ---------------------------------------------------------------------------

// Facelet position and normal for each of the 54 indices, from the facelet
// layout (U: y=+1 with F at z=+1; R: x=+1; F: z=+1; D: y=-1; L: x=-1;
// B: z=-1; rows and columns as read from outside the cube).
const FACE_POS = [
  (r, c) => [c - 1, 1, r - 1],
  (r, c) => [1, 1 - r, 1 - c],
  (r, c) => [c - 1, 1 - r, 1],
  (r, c) => [c - 1, -1, 1 - r],
  (r, c) => [-1, 1 - r, c - 1],
  (r, c) => [1 - c, 1 - r, -1],
];
const FACE_NORM = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];

const FPOS = new Array(54);
const FNORM = new Array(54);
for (let f = 0; f < 6; f++) {
  for (let n = 1; n <= 9; n++) {
    const r = ((n - 1) / 3) | 0;
    const c = (n - 1) % 3;
    FPOS[9 * f + n - 1] = FACE_POS[f](r, c);
    FNORM[9 * f + n - 1] = FACE_NORM[f];
  }
}

function matVec(M, v) {
  return [
    M[0][0] * v[0] + M[0][1] * v[1] + M[0][2] * v[2],
    M[1][0] * v[0] + M[1][1] * v[1] + M[1][2] * v[2],
    M[2][0] * v[0] + M[2][1] * v[1] + M[2][2] * v[2],
  ];
}

// All 24 rotations of the cube, as 3x3 matrices. A rotation is fixed by
// where it sends the U direction (+y) and the F direction (+z): the R
// direction (+x) follows as newU x newF, which keeps the rotation proper.
// Trying every orientation gives many more phase-1/phase-2 decompositions
// of the same cube; rotations about the U/D axis leave the phase-1
// coordinates unchanged but change the phase-2 finish.
const AXES = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
function crossVec(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
const ROT_MATS = [];
for (const newU of AXES) {
  for (const newF of AXES) {
    if (newU[0] * newF[0] + newU[1] * newF[1] + newU[2] * newF[2] !== 0) continue;
    const newR = crossVec(newU, newF);
    ROT_MATS.push([
      [newR[0], newU[0], newF[0]],
      [newR[1], newU[1], newF[1]],
      [newR[2], newU[2], newF[2]],
    ]);
  }
}

export const VIEWS = ROT_MATS.map((M) => {
  const keyToIdx = new Map();
  for (let i = 0; i < 54; i++) {
    keyToIdx.set(FPOS[i].join(',') + '|' + FNORM[i].join(','), i);
  }
  const perm = new Array(54);
  for (let i = 0; i < 54; i++) {
    const p = matVec(M, FPOS[i]);
    const n = matVec(M, FNORM[i]);
    perm[i] = keyToIdx.get(p.join(',') + '|' + n.join(','));
  }
  // invFace[g] = the original face that the rotation moves onto face g.
  const invFace = new Array(6);
  // relabel[f] = the face the rotation moves face f onto.
  const relabel = new Array(6);
  for (let g = 0; g < 6; g++) {
    for (let f = 0; f < 6; f++) {
      const n = matVec(M, FACE_NORM[f]);
      if (n[0] === FACE_NORM[g][0] && n[1] === FACE_NORM[g][1] && n[2] === FACE_NORM[g][2]) {
        invFace[g] = f;
        relabel[f] = g;
        break;
      }
    }
  }
  const mapBack = new Array(18);
  for (let m = 0; m < 18; m++) mapBack[m] = invFace[(m / 3) | 0] * 3 + (m % 3);
  return { perm, mapBack, relabel };
});

export function rotateCube(cube, view) {
  const s = toFacelets(cube);
  const r = new Array(54);
  for (let i = 0; i < 54; i++) r[view.perm[i]] = s[i];
  // The rotated cube's centres are permuted; relabel the colours so the
  // rotated cube is expressed in the standard frame (centres U,R,F,D,L,B).
  const relabelled = r.map((ch) => FACES[view.relabel[FACES.indexOf(ch)]]);
  return fromFacelets(relabelled.join(''));
}

// ---------------------------------------------------------------------------
// Solving one cube.
// ---------------------------------------------------------------------------

// Try phase-1 at one depth for one rotated cube, phase-2 for each solution
// found, and update the running best (moves mapped back to the original
// orientation). Phase-1 solutions are tried in order of their phase-2
// lower bound (d1 + lb2), most promising first, so the phase-2 budget is
// spent where it can still improve the best total.
function tryDepth(rot, view, tw, fl, sl, d1, maxSols, best) {
  const sols = collectPhase1(tw, fl, sl, d1, maxSols);
  const scored = new Array(sols.length);
  for (let i = 0; i < sols.length; i++) {
    const c2 = applyMoves(cloneCube(rot), sols[i]);
    const cp = permRank(c2.cp);
    const ep = permRank(c2.ep.slice(0, 8));
    const sp = permRank([c2.ep[8] - 8, c2.ep[9] - 8, c2.ep[10] - 8, c2.ep[11] - 8]);
    const lb2a = cpSl[cp * 24 + sp];
    const lb2b = epSl[ep * 24 + sp];
    scored[i] = { s1: sols[i], cp, ep, sp, lb2: lb2a > lb2b ? lb2a : lb2b };
  }
  scored.sort((a, b) => a.lb2 - b.lb2);
  for (let i = 0; i < scored.length; i++) {
    const item = scored[i];
    if (d1 + item.lb2 >= best.len) break;
    if (nodes2 >= P2_CAP) break;
    const maxD2 = best.len === Infinity ? 20 : best.len - d1;
    const s2 = searchPhase2(item.cp, item.ep, item.sp, maxD2);
    if (s2) {
      const merged = mergeMoves(item.s1, s2);
      if (merged.length < best.len) {
        best.len = merged.length;
        best.moves = merged.map((m) => view.mapBack[m]);
      }
      if (best.len <= 14) break;
    }
  }
  return sols.length;
}

export function solveCube(facelets) {
  const cube = fromFacelets(facelets);
  if (!cube) return null;
  nodes1 = 0;
  nodes2 = 0;
  const best = { len: Infinity, moves: null };
  for (let v = 0; v < VIEWS.length; v++) {
    if (best.len <= 14) break;
    if (nodes1 >= P1_CAP || nodes2 >= P2_CAP) break;
    const view = VIEWS[v];
    const rot = rotateCube(cube, view);
    const tw = twistFromCo(rot.co);
    const fl = flipFromEo(rot.eo);
    const sl = combFromEp(rot.ep);
    const lb1 = phase1Bound(tw, fl, sl);
    // The pruning lower bound is only a bound: the true minimal phase-1
    // depth is usually a few moves deeper. Walk the depth upward until
    // solutions appear, then try that depth and up to two deeper ones: a
    // slightly longer phase 1 often buys a much shorter phase 2.
    let firstDepth = -1;
    for (let d1 = lb1; d1 <= 12; d1++) {
      if (nodes1 >= P1_CAP || nodes2 >= P2_CAP) break;
      if (best.len <= 14) break;
      if (firstDepth >= 0 && d1 > firstDepth + 2) break;
      const k = firstDepth < 0 ? K1 : (K1 / 2) | 0;
      const found = tryDepth(rot, view, tw, fl, sl, d1, k, best);
      if (found > 0 && firstDepth < 0) firstDepth = d1;
      if (best.len <= 14) break;
      // Once the total is already good, deeper phase-1 depths are not
      // worth their cost; move on to the next view.
      if (firstDepth >= 0 && best.len <= 16) break;
    }
  }
  if (!best.moves) {
    // Fallback: much larger budgets, identity view only, deeper phase 1.
    const savedP1 = P1_CAP;
    const savedP2 = P2_CAP;
    const savedK1 = K1;
    P1_CAP = savedP1 * 4;
    P2_CAP = savedP2 * 4;
    K1 = savedK1 * 2;
    const view = VIEWS[0];
    const rot = cube;
    const tw = twistFromCo(rot.co);
    const fl = flipFromEo(rot.eo);
    const sl = combFromEp(rot.ep);
    const lb1 = phase1Bound(tw, fl, sl);
    for (let d1 = lb1; d1 <= lb1 + 3 && !best.moves; d1++) {
      tryDepth(rot, view, tw, fl, sl, d1, K1, best);
    }
    P1_CAP = savedP1;
    P2_CAP = savedP2;
    K1 = savedK1;
  }
  return best.moves;
}

// ---------------------------------------------------------------------------
// Entry point.
// ---------------------------------------------------------------------------

export function buildAll() {
  buildMoveTables();
  buildPruningTables();
}

function main() {
  buildAll();
  // Under the container the mounts are /input and /output; under the
  // process driver the same mounts are handed over as environment
  // variables. Either way these only say where the files are, never what
  // the answers are, so the output does not vary with them.
  const inputDir = process.env.MAKEFUN_INPUT_DIR || '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
  const ids = ['i001', 'i002', 'i003', 'i004', 'i005', 'i006', 'i007', 'i008', 'i009', 'i010'];
  for (const id of ids) {
    const facelets = fs.readFileSync(path.join(inputDir, id, 'cube.txt'), 'utf8').trim();
    const sol = solveCube(facelets);
    const text = sol ? sol.map(moveName).join(' ') + '\n' : '\n';
    fs.mkdirSync(path.join(outputDir, id), { recursive: true });
    fs.writeFileSync(path.join(outputDir, id, 'solution.txt'), text, 'utf8');
  }
}

const isMain = process.argv[1] ? process.argv[1].replace(/\\/g, '/').split('/').pop() === 'main.ts' : false;
if (isMain) main();
