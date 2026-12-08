//! Native growing search tree for the Obscuro reproduction (Rust tree, phases 2-3).
//!
//! Mirrors `analysis/obscuro_growing.NativeGrowingSearch` in its non-strict
//! live configuration, plus the solver-owned scheduling of
//! `analysis/obscuro_workers.GrowingWorkers`:
//!
//! * expansion = `ChessExpander` + `_child_histories` (children, repetition /
//!   50-move / king-capture / no-move outcomes, private evidence, sha256
//!   infoset IDs) with SF14 values from `obscuro_sf::SfEval`;
//! * publication = `publish_expansion` (infoset interning order, action-set
//!   consistency, smart regret seed on first expansion of an infoset);
//! * `step` = Figure 10 iteration (New marking per player, frozen PCFR+ pass,
//!   checked pass every 64th iteration, root Resolve/Maxmargin PRM+, or the
//!   KL soft gadget when `set_kl_gadget` is called);
//! * `select` = C.4 expansion selection, using CPython's Mersenne Twister
//!   draws so a deterministic test can compare it with the Python search.
//!
//! The search loop runs one solver (the calling thread, GIL released) and two
//! expander threads that each own a Stockfish process. Only the solver touches
//! the tree. Every publication is logged so Python can rebuild its audit
//! structures (history nodes, records, evidence) after the search.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::fastclock::FastInstant;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rustc_hash::FxHashMap;
use sha2::{Digest, Sha256};

use crate::obscuro_children::{children_of, ChildInfo};
use crate::obscuro_sf::{ObscuroSfEvaluator, SfEval};
use crate::{EqEngine, Mt19937};

const GAME_OVER: &str = "course-fow/public-game-over";
const LEAF: u8 = 0;
const TERMINAL: u8 = 1;
const US: u8 = 2;
const OPP: u8 = 3;
const CHANCE: u8 = 4;
const NONE: u32 = u32::MAX;

// ---------------------------------------------------------------------------
// Records: position-key chain and private evidence hash state.

#[derive(Clone, PartialEq, Eq)]
struct PosKey {
    placement: String,
    turn: bool,
    rights: u64,
    ep: Option<u8>,
}

struct Chain {
    key: PosKey,
    prev: Option<Arc<Chain>>,
}

fn occurrences(chain: &Option<Arc<Chain>>, key: &PosKey) -> usize {
    let mut n = 0;
    let mut cur = chain.as_ref();
    while let Some(c) = cur {
        if c.key == *key {
            n += 1;
        }
        cur = c.prev.as_ref();
    }
    n
}

/// json.dumps(s) with the default ensure_ascii=True.
fn json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (' '..='~').contains(&c) => out.push(c),
            c => {
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    let _ = write!(out, "\\u{:04x}", unit);
                }
            }
        }
    }
    out.push('"');
}

/// PrivateHistory.sha_prefix(): sha256 over the canonical JSON event list
/// without its closing bracket, plus the event count.
#[derive(Clone)]
struct Priv {
    sha: Sha256,
    count: usize,
}

impl Priv {
    fn from_events(events: &[(String, String)]) -> Priv {
        let mut p = Priv { sha: Sha256::new(), count: 0 };
        p.sha.update(b"[");
        for (k, v) in events {
            p.push(k, v);
        }
        p
    }

    fn push(&mut self, kind: &str, value: &str) {
        let mut s = String::with_capacity(value.len() + kind.len() + 8);
        if self.count > 0 {
            s.push(',');
        }
        s.push('[');
        json_str(&mut s, kind);
        s.push(',');
        json_str(&mut s, value);
        s.push(']');
        self.sha.update(s.as_bytes());
        self.count += 1;
    }

    /// obscuro_chess_game._infoset(player, private).
    fn infoset(&self, player: u8) -> String {
        let mut h = self.sha.clone();
        h.update(b"]");
        format!("chess-info/{}/{:x}", player, h.finalize())
    }
}

struct Payload {
    fen: String,
    chain: Option<Arc<Chain>>,
    private: [Priv; 2],
}

struct ChildOut {
    action: String,
    fen: String,
    key: PosKey,
    obs_white: String,
    obs_black: String,
    terminal: bool,
    value: f64,
    actor: u8,
    info: [String; 2],
}

/// ChessExpander(strict=False)(history) for one record.
fn expand(p: &Payload, perspective: bool, eval: &mut SfEval) -> Result<Vec<ChildOut>, String> {
    let kids = children_of(&p.fen)?;
    let parent_white = p.fen.split(' ').nth(1) == Some("w");
    let actor: usize = if parent_white == perspective { 0 } else { 1 };
    let mut out = Vec::with_capacity(kids.len());
    let mut pending: Vec<(String, String)> = Vec::new();
    let mut pending_idx = Vec::new();
    for c in kids {
        let key = PosKey { placement: c.placement, turn: c.turn, rights: c.rights, ep: c.key_ep };
        // referee.outcome order: king capture, repetition, 50-move, no moves.
        let result: Option<i8> = if c.king_capturable {
            Some(if c.turn { 1 } else { -1 })
        } else if occurrences(&p.chain, &key) + 1 >= 3 || c.halfmove >= 100 {
            Some(0)
        } else if !c.has_moves {
            Some(if c.turn { -1 } else { 1 })
        } else {
            None
        };
        let mut private = p.private.clone();
        private[actor].push("own_action", &c.uci);
        let obs = if perspective { [&c.obs_white, &c.obs_black] } else { [&c.obs_black, &c.obs_white] };
        for player in 0..2 {
            private[player].push("observation", obs[player]);
        }
        if result.is_some() {
            for pr in private.iter_mut() {
                pr.push("observation", GAME_OVER);
            }
        }
        let info = [private[0].infoset(0), private[1].infoset(1)];
        let (terminal, value, child_actor) = match result {
            // White wins = +1 for a white perspective.
            Some(r) => (true, if r == 0 { 0.0 } else if (r > 0) == perspective { 1.0 } else { -1.0 }, 255u8),
            None => {
                pending.push((c.uci.clone(), c.fen.clone()));
                pending_idx.push(out.len());
                (false, 0.0, if c.turn == perspective { 0 } else { 1 })
            }
        };
        out.push(ChildOut {
            action: c.uci,
            fen: c.fen,
            key,
            obs_white: c.obs_white,
            obs_black: c.obs_black,
            terminal,
            value,
            actor: child_actor,
            info,
        });
    }
    if !pending.is_empty() {
        let values = eval.children_for(&p.fen, perspective, &pending)?;
        for (i, v) in pending_idx.into_iter().zip(values) {
            if !(-1.0..=1.0).contains(&v) {
                return Err("Evaluator value outside [-1, 1]".into());
            }
            out[i].value = v;
        }
    }
    Ok(out)
}

/// The record of a non-terminal child `slot` of `p`, exactly as expand() builds
/// it. Leaves created by a publication store no record of their own (it is
/// ~500 B per leaf); it is derived from the expanded parent when needed.
fn derive(p: &Payload, slot: u32, perspective: bool) -> Result<Payload, String> {
    let c = children_of(&p.fen)?.into_iter().nth(slot as usize).ok_or("child slot out of range")?;
    derive_child(p, &c, perspective)
}

/// derive() for an already generated child of `p`.
fn derive_child(p: &Payload, c: &ChildInfo, perspective: bool) -> Result<Payload, String> {
    let parent_white = p.fen.split(' ').nth(1) == Some("w");
    let actor: usize = if parent_white == perspective { 0 } else { 1 };
    let key = PosKey { placement: c.placement.clone(), turn: c.turn, rights: c.rights, ep: c.key_ep };
    if c.king_capturable || occurrences(&p.chain, &key) + 1 >= 3 || c.halfmove >= 100 || !c.has_moves {
        return Err("derived record of a terminal child".into());
    }
    let mut private = p.private.clone();
    private[actor].push("own_action", &c.uci);
    let obs = if perspective { [&c.obs_white, &c.obs_black] } else { [&c.obs_black, &c.obs_white] };
    for player in 0..2 {
        private[player].push("observation", obs[player]);
    }
    Ok(Payload { fen: c.fen.clone(), chain: Some(Arc::new(Chain { key, prev: p.chain.clone() })), private })
}

// ---------------------------------------------------------------------------
// CPython-compatible sampling helpers.

/// CPython 3.12+ builtin sum() over floats (Neumaier compensation).
fn py_sum(xs: impl IntoIterator<Item = f64>) -> f64 {
    let mut f = 0.0f64;
    let mut c = 0.0f64;
    for x in xs {
        let t = f + x;
        if f.abs() >= x.abs() {
            c += (f - t) + x;
        } else {
            c += (x - t) + f;
        }
        f = t;
    }
    if c != 0.0 && c.is_finite() {
        f += c;
    }
    f
}

fn randbelow(rng: &mut Mt19937, n: usize) -> usize {
    let k = usize::BITS - n.leading_zeros();
    loop {
        let r = (rng.next_u32() >> (32 - k)) as usize;
        if r < n {
            return r;
        }
    }
}

/// obscuro_growing._sample over positions 0..weights.len().
fn sample(rng: &mut Mt19937, weights: &[f64]) -> Result<usize, String> {
    let total = py_sum(weights.iter().copied());
    if weights.is_empty() || !total.is_finite() || total <= 0.0 || weights.iter().any(|p| !p.is_finite() || *p < 0.0) {
        return Err("Expansion sampling requires positive finite total mass".into());
    }
    let mut ticket = rng.next_f64() * total;
    for (i, p) in weights.iter().enumerate() {
        ticket -= p;
        if ticket < 0.0 {
            return Ok(i);
        }
    }
    Ok(weights.len() - 1)
}

/// numpy's pairwise summation for a contiguous float64 reduction.
fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for x in a {
            res += x;
        }
        res
    } else if n <= 128 {
        let mut r = [0.0f64; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - (n % 8) {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        np_sum(&a[..n2]) + np_sum(&a[n2..])
    }
}

/// _ExpansionStats: C.4 expansion visits, separate from CFR bookkeeping.
struct Stats {
    visits: u64,
    chosen: Vec<u64>,
    sum: Vec<f64>,
    sum_sq: Vec<f64>,
}

impl Stats {
    fn new(n: usize) -> Stats {
        Stats { visits: 0, chosen: vec![0; n], sum: vec![0.0; n], sum_sq: vec![0.0; n] }
    }

    fn variance(&self, a: usize) -> f64 {
        let count = (self.chosen[a] + 2) as f64;
        let mean = self.sum[a] / count;
        ((self.sum_sq[a] + 2.0) / count - mean * mean).max(0.0)
    }

    /// choose(values, strategy, rng, exploring=True); `less(a, b)` orders labels.
    fn choose(&mut self, values: &[f64], strategy: &[f64], rng: &mut Mt19937,
              less: impl Fn(usize, usize) -> bool) -> Result<usize, String> {
        let support: Vec<usize> = (0..strategy.len()).filter(|&a| strategy[a] > 0.0).collect();
        if support.is_empty() {
            return Err("Current strategy must have positive support".into());
        }
        let chosen = if rng.next_f64() < 0.5 {
            support[randbelow(rng, support.len())]
        } else {
            let root = (self.visits as f64).sqrt();
            let score = |a: usize| -(values[a] + self.variance(a) * root / (1 + self.chosen[a]) as f64);
            let mut best = 0;
            let mut best_score = score(0);
            for a in 1..values.len() {
                let s = score(a);
                if s < best_score || (s == best_score && less(a, best)) {
                    best = a;
                    best_score = s;
                }
            }
            best
        };
        let v = values[chosen];
        self.sum[chosen] += v;
        self.sum_sq[chosen] += v * v;
        self.visits += 1;
        self.chosen[chosen] += 1;
        Ok(chosen)
    }
}

/// _VectorRootRMs: per-J (exit, play) PRM+ for Resolve and one PRM+ over J.
struct RootRms {
    r: Vec<[f64; 2]>,
    last: Vec<[f64; 2]>,
    mm_r: Vec<f64>,
    mm_last: Vec<f64>,
}

impl RootRms {
    fn enter(&self) -> Vec<f64> {
        self.r.iter().zip(&self.last).map(|(r, l)| {
            let p0 = (r[0] + l[0]).max(0.0);
            let p1 = (r[1] + l[1]).max(0.0);
            let total = p0 + p1;
            if total > 0.0 { p1 / total } else { 0.5 }
        }).collect()
    }

    fn maxmargin(&self) -> Vec<f64> {
        let pos: Vec<f64> = self.mm_r.iter().zip(&self.mm_last).map(|(r, l)| (r + l).max(0.0)).collect();
        let total = np_sum(&pos);
        if total > 0.0 {
            pos.iter().map(|p| p / total).collect()
        } else {
            vec![1.0 / pos.len() as f64; pos.len()]
        }
    }

    fn update(&mut self, margins: &[f64]) -> Result<(), String> {
        if margins.iter().any(|m| !m.is_finite()) {
            return Err("Finite utility per root action required".into());
        }
        let enter = self.enter();
        for i in 0..margins.len() {
            let expected = enter[i] * margins[i];
            self.last[i] = [-expected, margins[i] - expected];
            self.r[i] = [(self.r[i][0] + self.last[i][0]).max(0.0), (self.r[i][1] + self.last[i][1]).max(0.0)];
        }
        let p = self.maxmargin();
        let mut dot = 0.0;
        for (a, b) in p.iter().zip(margins) {
            dot += a * b;
        }
        for i in 0..margins.len() {
            self.mm_last[i] = margins[i] - dot;
            self.mm_r[i] = (self.mm_r[i] + self.mm_last[i]).max(0.0);
        }
        Ok(())
    }
}

/// KL soft root gadget: the opponent picks the root infoset distribution q
/// to minimise our value, paying lambda per nat of KL(q || prior):
///     max_sigma min_q  E_q[v_J(sigma)] + lambda * KL(q || p).
/// For fixed sigma the inner minimum is the closed form
///     q(J) ∝ p(J) * exp(-(v_J - v_min) / lambda)
/// with v_J our value at J. lambda -> 0 is a free choice (Resolve/Maxmargin
/// limit), lambda -> infinity is plain expectation under p.
struct KlGadget {
    lambda: f64,
    prior: Vec<f64>,
}

impl KlGadget {
    /// q from the opponent's per-root values (the opponent pass returns the
    /// opponent's utility, so v_J(us) = -opp[J] and the opponent's softmax
    /// favours its highest values). Before the first iteration: the prior.
    fn weights(&self, opp: &[f64]) -> Vec<f64> {
        if opp.len() != self.prior.len() || opp.iter().any(|v| !v.is_finite()) {
            return self.prior.clone();
        }
        let top = opp.iter().zip(&self.prior).filter(|(_, &p)| p > 0.0)
            .map(|(&v, _)| v).fold(f64::NEG_INFINITY, f64::max);
        if !top.is_finite() {
            return self.prior.clone();
        }
        let w: Vec<f64> = opp.iter().zip(&self.prior)
            .map(|(&v, &p)| if p > 0.0 { p * ((v - top) / self.lambda).exp() } else { 0.0 }).collect();
        let total = np_sum(&w);
        if total > 0.0 { w.iter().map(|x| x / total).collect() } else { self.prior.clone() }
    }
}

// ---------------------------------------------------------------------------
// Engine helpers (this module is a descendant of the crate root, so it can
// read EqEngine's private state directly).

impl EqEngine {
    /// promote_node without the whole-tree consistency scan: the tree checks
    /// action-set consistency per infoset itself before promoting.
    fn promote_trusted(&mut self, node_id: u32, to_move_white: bool, infoset: u32, keys: Vec<u32>, child_ids: Vec<u32>) {
        self.ensure_infoset(infoset);
        let node = &mut self.nodes[node_id as usize];
        node.to_move_white = to_move_white;
        node.infoset = infoset;
        node.child_keys = keys;
        node.child_nodes = child_ids;
        node.chance = None;
    }

    /// PCFR+ current strategy over keys 0..n.
    fn strategy_n(&self, infoset: u32, n: usize) -> Vec<f64> {
        let keys: Vec<u32> = (0..n as u32).collect();
        match self.infosets.get(infoset as usize) {
            Some(iset) => crate::eq_current_strategy(iset, &keys),
            None => vec![1.0 / n as f64; n],
        }
    }

    /// Whether action `a` has positive current probability (without allocating).
    fn positive_action(&self, infoset: u32, n: usize, a: usize) -> bool {
        let Some(iset) = self.infosets.get(infoset as usize) else { return true };
        let pos = |k: u32| iset.actions.get(&k).map(|s| (s.regret + s.last_regret).max(0.0)).unwrap_or(0.0);
        if pos(a as u32) > 0.0 {
            return true;
        }
        // Uniform fallback when every positive part is zero.
        (0..n as u32).all(|k| pos(k) <= 0.0)
    }

    fn cond_n(&self, infoset: u32, n: usize) -> Option<Vec<f64>> {
        let iset = self.infosets.get(infoset as usize)?;
        if !iset.cond_valid {
            return None;
        }
        (0..n as u32).map(|k| iset.actions.get(&k).map(|a| a.cond_value)).collect()
    }
}

// ---------------------------------------------------------------------------
// Frozen PCFR+ pass with dense per-pass scratch.
//
// Same arithmetic, in the same order, as EqEngine::frozen_pass_trusted
// (eq_collect_frozen + eq_apply_frozen) for trees whose decision keys are
// 0..n and that have no explicit solve scope; per-pass hash maps are replaced
// by vectors indexed by infoset, and each infoset's frozen strategy is
// computed once per pass.

#[derive(Default, Clone)]
struct ActDelta {
    last_strategy: f64,
    cond_sum: f64,
    last_regret: f64,
    visit_count: u64,
    value_sum: f64,
    value_sq_sum: f64,
}

#[derive(Default, Clone)]
struct Contrib {
    stamp: u32,
    visits: u64,
    norm: f64,
    leaf_sum: f64,
    leaf_norm: f64,
    owner: Option<bool>,
    acts: Vec<ActDelta>,
    strategy: Vec<f64>,
    has_strategy: bool,
}

/// Compact copy of an engine node for passes (24 bytes instead of ~150).
#[derive(Clone, Copy, Default)]
struct CNode {
    value: f64,
    infoset: u32,
    first: u32,
    len: u32,
    flags: u8,
}
const C_TERMINAL: u8 = 1;
const C_CHANCE: u8 = 2;
const C_WHITE: u8 = 4;

#[derive(Default)]
struct PassScratch {
    epoch: u32,
    contrib: Vec<Contrib>,
    touched: Vec<u32>,
    cnodes: Vec<CNode>,
    children: Vec<u32>,
    keys: Vec<u32>,
    probs: Vec<f64>,
    /// Diagnostics: nodes entered by collect, and seconds evaluating zero-weight roots.
    visits: u64,
    zero_seconds: f64,
    /// Lent by TreeState::native_index during a pass (empty otherwise):
    /// New flags by engine node, cleared as collect reaches them (into `seen`).
    new_native: Vec<bool>,
    seen: Vec<u32>,
    /// collect's per-node strategies and child values, as a stack (no
    /// allocation per visited node).
    stack: Vec<f64>,
}

/// crate::eq_current_strategy written into `out` (same arithmetic, no allocation).
fn current_strategy_into(iset: &crate::EqInfoset, keys: &[u32], out: &mut Vec<f64>) {
    out.clear();
    for &k in keys {
        let stats = iset.actions.get(&k);
        let z = stats.map(|s| s.regret).unwrap_or(0.0);
        let prev = stats.map(|s| s.last_regret).unwrap_or(0.0);
        out.push((z + prev).max(0.0));
    }
    let mut total = 0.0f64;
    for &p in out.iter() {
        total += p;
    }
    if total > 0.0 {
        for p in out.iter_mut() {
            *p /= total;
        }
    } else {
        let n = keys.len();
        out.clear();
        out.resize(n, 1.0 / n as f64);
    }
}

impl PassScratch {
    fn compact(&mut self, node: &crate::EqNode) -> CNode {
        let first = self.children.len() as u32;
        self.children.extend_from_slice(&node.child_nodes);
        match &node.chance {
            Some(p) => {
                self.probs.extend_from_slice(p);
                self.keys.extend(std::iter::repeat_n(0, node.child_nodes.len()));
            }
            None => {
                self.probs.extend(std::iter::repeat_n(0.0, node.child_nodes.len()));
                self.keys.extend_from_slice(&node.child_keys);
            }
        }
        let mut flags = 0;
        if node.is_terminal { flags |= C_TERMINAL; }
        if node.chance.is_some() { flags |= C_CHANCE; }
        if node.to_move_white { flags |= C_WHITE; }
        CNode {
            value: if node.is_terminal { node.terminal_val_white } else { node.leaf_value },
            infoset: node.infoset,
            first,
            len: node.child_nodes.len() as u32,
            flags,
        }
    }

    /// Bring the compact copy up to date: new engine nodes, then promotions.
    fn sync(&mut self, eng: &EqEngine, dirty: &mut Vec<u32>) {
        let before = self.cnodes.len();
        if before > eng.nodes.len() {
            // A different engine (tests re-attach): rebuild.
            self.cnodes.clear();
            self.children.clear();
            self.keys.clear();
            self.probs.clear();
            dirty.clear();
            return self.sync(eng, dirty);
        }
        for id in before..eng.nodes.len() {
            let c = self.compact(&eng.nodes[id]);
            self.cnodes.push(c);
        }
        for id in dirty.drain(..) {
            if (id as usize) < before {
                let c = self.compact(&eng.nodes[id as usize]);
                self.cnodes[id as usize] = c;
            }
        }
    }

    fn begin(&mut self, isets: usize) {
        if self.contrib.len() < isets {
            self.contrib.resize_with(isets, Contrib::default);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            for c in self.contrib.iter_mut() {
                c.stamp = 0;
            }
            self.epoch = 1;
        }
        self.touched.clear();
    }

    fn touch(&mut self, iset: usize) -> &mut Contrib {
        let epoch = self.epoch;
        let c = &mut self.contrib[iset];
        if c.stamp != epoch {
            c.stamp = epoch;
            c.visits = 0;
            c.norm = 0.0;
            c.leaf_sum = 0.0;
            c.leaf_norm = 0.0;
            c.owner = None;
            c.acts.clear();
            c.has_strategy = false;
            self.touched.push(iset as u32);
        }
        &mut self.contrib[iset]
    }

    /// crate::eq_eval on the compact copy, skipping zero-probability
    /// branches (their weighted contribution is exactly zero: values are finite).
    fn eval(&self, eng: &EqEngine, id: u32, pw: bool) -> f64 {
        let node = self.cnodes[id as usize];
        if node.flags & C_TERMINAL != 0 {
            return if pw { node.value } else { -node.value };
        }
        if node.len == 0 {
            return node.value;
        }
        let (first, n) = (node.first as usize, node.len as usize);
        let mut value = 0.0f64;
        if node.flags & C_CHANCE != 0 {
            for i in 0..n {
                let p = self.probs[first + i];
                if p != 0.0 {
                    value += p * self.eval(eng, self.children[first + i], pw);
                }
            }
        } else {
            let strategy = crate::eq_current_strategy(&eng.infosets[node.infoset as usize], &self.keys[first..first + n]);
            for (i, p) in strategy.into_iter().enumerate() {
                if p != 0.0 {
                    value += p * self.eval(eng, self.children[first + i], pw);
                }
            }
        }
        value
    }

    fn collect(&mut self, eng: &EqEngine, id: u32, tw: bool, pw: bool, cf: f64) -> f64 {
        if cf == 0.0 {
            return 0.0;
        }
        self.visits += 1;
        if let Some(f) = self.new_native.get_mut(id as usize) {
            if *f {
                *f = false;
                self.seen.push(id);
            }
        }
        let node = self.cnodes[id as usize];
        if node.flags & C_TERMINAL != 0 {
            return if tw { node.value } else { -node.value };
        }
        let to_move_white = node.flags & C_WHITE != 0;
        if node.len == 0 {
            let value = if tw == pw { node.value } else { -node.value };
            if node.flags & C_CHANCE == 0 && to_move_white == tw
                && eng.infosets.get(node.infoset as usize).is_some_and(|i| !i.actions.is_empty()) {
                let c = self.touch(node.infoset as usize);
                c.leaf_sum += cf * value;
                c.leaf_norm += cf;
            }
            return value;
        }
        let (first, n) = (node.first as usize, node.len as usize);
        if node.flags & C_CHANCE != 0 {
            let base = self.stack.len();
            for i in 0..n {
                let (child, p) = (self.children[first + i], self.probs[first + i]);
                let v = self.collect(eng, child, tw, pw, cf * p);
                self.stack.push(p * v);
            }
            let sum = self.stack[base..].iter().copied().sum();
            self.stack.truncate(base);
            return sum;
        }
        let iset = node.infoset as usize;
        {
            let c = &self.contrib[iset];
            if c.stamp != self.epoch || !c.has_strategy {
                self.touch(iset);
                let PassScratch { keys, contrib, .. } = self;
                let c = &mut contrib[iset];
                current_strategy_into(&eng.infosets[iset], &keys[first..first + n], &mut c.strategy);
                c.has_strategy = true;
            }
        }
        // stack[base..base+n] = strategy, stack[base+n..base+2n] = child values.
        let base = self.stack.len();
        {
            let PassScratch { stack, contrib, .. } = self;
            stack.extend_from_slice(&contrib[iset].strategy);
        }
        let own = to_move_white == tw;
        for i in 0..n {
            let child = self.children[first + i];
            let p = self.stack[base + i];
            let v = self.collect(eng, child, tw, pw, if own { cf } else { cf * p });
            self.stack.push(v);
        }
        let (strategy, values) = self.stack[base..base + 2 * n].split_at(n);
        let value: f64 = strategy.iter().zip(values).map(|(p, v)| p * v).sum();
        let need = self.keys[first..first + n].iter().map(|&k| k as usize + 1).max().unwrap_or(0).max(n);
        self.touch(iset);
        let (contrib, keys, stack) = (&mut self.contrib, &self.keys, &mut self.stack);
        let (strategy, values) = stack[base..base + 2 * n].split_at(n);
        let c = &mut contrib[iset];
        c.visits += 1;
        c.owner = Some(to_move_white);
        if own {
            c.norm += cf;
        }
        if c.acts.len() < need {
            c.acts.resize(need, ActDelta::default());
        }
        for i in 0..n {
            let stats = &mut c.acts[keys[first + i] as usize];
            stats.last_strategy = strategy[i];
            if own {
                stats.cond_sum += cf * values[i];
                stats.last_regret += cf * (values[i] - value);
                stats.visit_count += 1;
                stats.value_sum += values[i];
                stats.value_sq_sum += values[i] * values[i];
            }
        }
        stack.truncate(base);
        value
    }

    fn apply(&mut self, eng: &mut EqEngine, update_white: bool) {
        for &iset in &self.touched {
            let c = &self.contrib[iset as usize];
            let im = &mut eng.infosets[iset as usize];
            im.visits += c.visits;
            let norm = c.norm + c.leaf_norm;
            let owner_ok = match c.owner {
                Some(o) => o == update_white,
                None => im.owner_white == Some(update_white) || c.norm == 0.0,
            };
            if norm > 0.0 && owner_ok {
                for (key, stats) in im.actions.iter_mut() {
                    let own = c.acts.get(*key as usize).map_or(0.0, |d| d.cond_sum);
                    stats.cond_value = (own + c.leaf_sum) / norm;
                }
                im.cond_valid = true;
            }
            for (key, delta) in c.acts.iter().enumerate() {
                let stats = im.actions.entry(key as u32).or_default();
                stats.last_strategy = delta.last_strategy;
                if c.owner == Some(update_white) {
                    im.seeded = true;
                    im.owner_white = Some(update_white);
                    stats.regret = (stats.regret + delta.last_regret).max(0.0);
                    stats.last_regret = delta.last_regret;
                    stats.visit_count += delta.visit_count;
                    stats.value_sum += delta.value_sum;
                    stats.value_sq_sum += delta.value_sq_sum;
                }
            }
        }
    }

    /// EqEngine::frozen_pass_trusted equivalent (see above).
    fn pass(&mut self, eng: &mut EqEngine, dirty: &mut Vec<u32>, roots: &[u32], pw: bool, tw: bool, weights: &[f64]) -> PyResult<Vec<f64>> {
        self.sync(eng, dirty);
        if roots.len() != weights.len() || roots.is_empty()
            || weights.iter().any(|w| !w.is_finite() || *w < 0.0)
            || roots.iter().any(|&r| r as usize >= eng.nodes.len()) {
            return Err(PyValueError::new_err("Nonempty roots require matching finite nonnegative weights"));
        }
        self.begin(eng.infosets.len());
        let mut values = vec![0.0; roots.len()];
        let mut order: Vec<usize> = (0..roots.len()).collect();
        order.sort_by_key(|&i| roots[i]);
        for i in order {
            values[i] = if weights[i] == 0.0 {
                let t = FastInstant::now();
                let value = self.eval(eng, roots[i], pw);
                self.zero_seconds += t.secs();
                if tw == pw { value } else { -value }
            } else {
                self.collect(eng, roots[i], tw, pw, weights[i])
            };
        }
        self.apply(eng, tw);
        Ok(values)
    }
}

// ---------------------------------------------------------------------------
// Tree state.

struct TNode {
    native: u32,
    parent: u32,
    /// Position among the parent's children (action index for decisions).
    slot: u32,
    role: u8,
    /// Boundary actor for leaves; 0/1 for us/opponent decisions.
    actor: u8,
    /// Engine infoset of the actor (leaves: their boundary actor's infoset).
    iset: u32,
    children: Vec<u32>,
    probs: Vec<f64>,
    payload: Option<Arc<Payload>>,
    /// Both players' infoset strings (ids into TreeState::info).
    info: [u32; 2],
}

struct Group {
    key: String,
    chance: Vec<(u32, f64)>,
    alternate: f64,
    alpha: f64,
}

#[derive(Default)]
struct Status {
    publications: u64,
    attempts: u64,
    duplicates: u64,
    select_none: u64,
    cond_missing: u64,
    evaluations: u64,
    errors: Vec<String>,
    node_limit: bool,
    late_publications: u64,
    deadline_overrun_seconds: f64,
    max_inflight: usize,
    expand_seconds: f64,
    publish_seconds: f64,
    select_seconds: f64,
    step_seconds: f64,
    /// Solver time split: mark_seen, checked (full-DFS) passes, fast passes,
    /// and within fast passes the unpruned evaluation of zero-weight roots.
    mark_seconds: f64,
    checked_seconds: f64,
    fast_seconds: f64,
    zero_root_seconds: f64,
    /// Nodes entered by fast-pass traversals (after pruning).
    pass_visits: u64,
}

#[derive(Default)]
struct Retained {
    current: Vec<u32>,
    active: Vec<u32>,
    /// (opponent infoset, [(history, chance, us, opponent reach)], cfv,
    ///  gift path [(infoset, action, cfv, action cfv)])
    groups: Vec<(String, Vec<(u32, f64, f64, f64)>, f64, Vec<(String, String, f64, f64)>)>,
    entries: Vec<usize>,
}

struct TreeState {
    nodes: Vec<TNode>,
    is_new: Vec<bool>,
    /// New nodes grouped by parent (NONE = frontier roots).
    new_groups: FxHashMap<u32, Vec<u32>>,
    /// (player, info table id) -> engine infoset.
    intern: FxHashMap<(u8, u32), u32>,
    next_iset: u32,
    added_infosets: Vec<(u8, String, u32)>,
    labels: FxHashMap<u32, Vec<String>>,
    frontier: Vec<u32>,
    roots: Vec<u32>,
    plain: bool,
    plain_weights: Vec<f64>,
    groups: Vec<Group>,
    rms: RootRms,
    /// Some: the KL soft gadget replaces Resolve/Maxmargin at the root.
    kl: Option<KlGadget>,
    root_stats: Stats,
    stats: FxHashMap<u32, Stats>,
    last_margins: Vec<f64>,
    last_values: Vec<f64>,
    iteration: u64,
    revision: u64,
    perspective: bool,
    max_nodes: usize,
    rng: Mt19937,
    /// (parent tree index, first child tree index, first native child id, children)
    log: Vec<(u32, u32, u32, Vec<ChildOut>)>,
    log_cursor: usize,
    info: InfoTable,
    timed: Vec<(f64, Vec<u32>)>,
    status: Status,
    scratch: PassScratch,
    fast_pass: bool,
    /// Engine nodes promoted since the last fast pass.
    dirty: Vec<u32>,
    /// Record publications for take_log / retain(entries=True). The live
    /// search turns this off: the log holds every child's strings (~750 B/node).
    keep_log: bool,
    /// During a search: engine node -> tree node, and the New flag by engine
    /// node, so a fast pass marks reached New nodes itself instead of a
    /// separate mark_seen walk (same rule: every edge passable for the
    /// traverser, which is exactly cf > 0 in the pass).
    native_index: Option<(Vec<u32>, Vec<bool>)>,
}

enum Published {
    Done,
    Duplicate,
    NodeLimit,
}

/// Infoset strings, each stored once and found by a 64-bit hash; the rare
/// hash collision falls back to a string-keyed map.
#[derive(Default)]
struct InfoTable {
    strs: Vec<String>,
    by_hash: FxHashMap<u64, u32>,
    clash: FxHashMap<String, u32>,
}

impl InfoTable {
    fn hash(s: &str) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = rustc_hash::FxHasher::default();
        s.hash(&mut h);
        h.finish()
    }

    fn get(&self, s: &str) -> Option<u32> {
        match self.by_hash.get(&Self::hash(s)) {
            Some(&i) if self.strs[i as usize] == s => Some(i),
            Some(_) => self.clash.get(s).copied(),
            None => None,
        }
    }

    fn id(&mut self, s: &str) -> u32 {
        if let Some(i) = self.get(s) {
            return i;
        }
        let i = self.strs.len() as u32;
        self.strs.push(s.to_string());
        match self.by_hash.entry(Self::hash(s)) {
            std::collections::hash_map::Entry::Vacant(e) => { e.insert(i); }
            std::collections::hash_map::Entry::Occupied(_) => { self.clash.insert(s.to_string(), i); }
        }
        i
    }

    fn str(&self, i: u32) -> &str {
        &self.strs[i as usize]
    }
}

impl TreeState {
    fn scratch_zero_seconds(&self) -> f64 {
        self.scratch.zero_seconds
    }

    fn intern(&mut self, player: u8, info: &str) -> u32 {
        let id = self.info.id(info);
        if let Some(&i) = self.intern.get(&(player, id)) {
            return i;
        }
        let i = self.next_iset;
        self.next_iset += 1;
        self.intern.insert((player, id), i);
        if self.keep_log {
            self.added_infosets.push((player, info.to_string(), i));
        }
        i
    }

    /// Engine infoset of `player` for an infoset string, if interned.
    fn interned(&self, player: u8, info: &str) -> Option<u32> {
        self.info.get(info).and_then(|id| self.intern.get(&(player, id)).copied())
    }

    fn info_id(&mut self, s: &str) -> u32 {
        self.info.id(s)
    }

    /// info_id(old.info.str(oid)), memoized by old id for one carryover.
    fn remap_info(&mut self, old: &TreeState, oid: u32, cx: &mut CopyCx) -> u32 {
        if cx.info.len() <= oid as usize {
            cx.info.resize(oid as usize + 1, NONE);
        }
        let slot = &mut cx.info[oid as usize];
        if *slot == NONE {
            *slot = self.info.id(old.info.str(oid));
        }
        *slot
    }

    /// intern() for an infoset string already in this tree's table.
    fn intern_id(&mut self, player: u8, id: u32) -> u32 {
        if let Some(&i) = self.intern.get(&(player, id)) {
            return i;
        }
        let i = self.next_iset;
        self.next_iset += 1;
        self.intern.insert((player, id), i);
        if self.keep_log {
            self.added_infosets.push((player, self.info.str(id).to_string(), i));
        }
        i
    }

    /// payload_of(), generating each parent's children once per carryover.
    fn payload_cached(&self, h: u32, kids: &mut FxHashMap<u32, Vec<ChildInfo>>) -> Result<Option<Arc<Payload>>, String> {
        let n = &self.nodes[h as usize];
        if n.payload.is_some() || n.role == TERMINAL || n.parent == NONE {
            return self.payload_of(h);
        }
        let Some(pp) = &self.nodes[n.parent as usize].payload else { return Ok(None) };
        let list = match kids.entry(n.parent) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => e.insert(children_of(&pp.fen)?),
        };
        let c = list.get(n.slot as usize).ok_or("child slot out of range")?;
        Ok(Some(Arc::new(derive_child(pp, c, self.perspective)?)))
    }

    fn add_new(&mut self, h: u32) {
        if !self.is_new[h as usize] {
            self.is_new[h as usize] = true;
            let native = self.nodes[h as usize].native as usize;
            if let Some((tree_of, flags)) = &mut self.native_index {
                if flags.len() <= native {
                    flags.resize(native + 1, false);
                    tree_of.resize(native + 1, NONE);
                }
                flags[native] = true;
                tree_of[native] = h;
            }
            self.new_groups.entry(self.nodes[h as usize].parent).or_default().push(h);
        }
    }

    fn root_weights(&self) -> Vec<f64> {
        if self.plain {
            return self.plain_weights.clone();
        }
        if let Some(kl) = &self.kl {
            return kl.weights(&self.last_values);
        }
        let enter = self.rms.enter();
        let mm = self.rms.maxmargin();
        let pmax = enter.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        (0..enter.len()).map(|i| pmax * self.groups[i].alpha * enter[i] + (1.0 - pmax) * mm[i]).collect()
    }

    /// Figure 11 line 2 (NativeGrowingSearch._mark_seen).
    fn mark_seen(&mut self, eng: &EqEngine, player: u8, weights: &[f64]) {
        if self.new_groups.is_empty() {
            return;
        }
        let mut start: FxHashMap<u32, f64> = FxHashMap::default();
        if self.plain {
            for (h, w) in self.frontier.iter().zip(weights) {
                start.insert(*h, *w);
            }
        } else {
            for (g, w) in self.groups.iter().zip(weights) {
                for (h, p) in &g.chance {
                    start.insert(*h, p * w);
                }
            }
        }
        let nodes = &self.nodes;
        let mut reached: FxHashMap<u32, bool> = FxHashMap::default();
        // ok(h): every edge from the frontier root to h is passable.
        let ok = |h0: u32, reached: &mut FxHashMap<u32, bool>| -> bool {
            let mut path = Vec::new();
            let mut h = h0;
            let result;
            loop {
                if let Some(&r) = reached.get(&h) {
                    result = r;
                    break;
                }
                let n = &nodes[h as usize];
                if n.parent == NONE {
                    result = start.get(&h).copied().unwrap_or(0.0) > 0.0;
                    reached.insert(h, result);
                    break;
                }
                let parent = &nodes[n.parent as usize];
                let edge_ok = if parent.role == CHANCE {
                    parent.probs[n.slot as usize] > 0.0
                } else {
                    parent.actor == player
                        || eng.positive_action(parent.iset, parent.children.len(), n.slot as usize)
                };
                if !edge_ok {
                    result = false;
                    reached.insert(h, false);
                    break;
                }
                path.push(h);
                h = n.parent;
            }
            for p in path {
                reached.insert(p, result);
            }
            result
        };
        let mut groups = std::mem::take(&mut self.new_groups);
        let mut seen: Vec<u32> = Vec::new();
        for (&parent, kids) in groups.iter() {
            if parent == NONE {
                seen.extend(kids.iter().filter(|h| start.get(h).copied().unwrap_or(0.0) > 0.0));
                continue;
            }
            if !ok(parent, &mut reached) {
                continue;
            }
            let n = &nodes[parent as usize];
            if n.role == CHANCE {
                seen.extend(kids.iter().filter(|&&h| n.probs[nodes[h as usize].slot as usize] > 0.0));
            } else if n.actor == player {
                seen.extend(kids.iter().copied());
            } else {
                let sigma = eng.strategy_n(n.iset, n.children.len());
                seen.extend(kids.iter().filter(|&&h| sigma[nodes[h as usize].slot as usize] > 0.0));
            }
        }
        for h in &seen {
            self.is_new[*h as usize] = false;
            if let Some((_, flags)) = &mut self.native_index {
                if let Some(f) = flags.get_mut(self.nodes[*h as usize].native as usize) {
                    *f = false;
                }
            }
        }
        groups.retain(|_, kids| {
            kids.retain(|h| self.is_new[*h as usize]);
            !kids.is_empty()
        });
        self.new_groups = groups;
    }

    /// One Figure 10 solver iteration (NativeGrowingSearch.step(receipt=False)).
    fn step(&mut self, eng: &mut EqEngine) -> PyResult<()> {
        let weights = self.root_weights();
        self.half_step(eng, 0, &weights)?;
        let values = self.half_step(eng, 1, &weights)?;
        self.finish_step(values)
    }

    /// One player's pass of an iteration. The threaded search publishes
    /// finished expansions between the two halves, so expanders wait at most
    /// one pass for new work (the paper's solver never blocks expansion).
    /// `weights` is root_weights(), which only changes in finish_step.
    fn half_step(&mut self, eng: &mut EqEngine, player: u8, weights: &[f64]) -> PyResult<Vec<f64>> {
        let weights = weights.to_vec();
        let ones = vec![1.0; self.roots.len()];
        let values;
        {
            let pw = if player == 0 || self.plain { &weights } else { &ones };
            let checked = self.iteration % 64 == 0;
            let fast = !checked && self.fast_pass && eng.kluss_keep.is_none();
            let in_pass = fast && self.native_index.is_some();
            if !in_pass {
                let t = FastInstant::now();
                self.mark_seen(eng, player, pw);
                self.status.mark_seconds += t.secs();
            }
            let t = FastInstant::now();
            values = if checked {
                let v = eng.frozen_pass_inner(self.roots.clone(), true, player == 0, pw.clone())?;
                self.status.checked_seconds += t.secs();
                v
            } else if fast {
                if in_pass {
                    self.scratch.new_native = std::mem::take(&mut self.native_index.as_mut().unwrap().1);
                }
                let v = self.scratch.pass(eng, &mut self.dirty, &self.roots, true, player == 0, pw);
                if in_pass {
                    let (tree_of, flags) = self.native_index.as_mut().unwrap();
                    *flags = std::mem::take(&mut self.scratch.new_native);
                    for native in self.scratch.seen.drain(..) {
                        let h = tree_of[native as usize];
                        if h != NONE {
                            self.is_new[h as usize] = false;
                        }
                    }
                }
                let v = v?;
                self.status.fast_seconds += t.secs();
                v
            } else {
                eng.frozen_pass_trusted(self.roots.clone(), true, player == 0, pw.clone())?
            };
        }
        Ok(values)
    }

    fn finish_step(&mut self, values: Vec<f64>) -> PyResult<()> {
        if !self.plain && self.kl.is_some() {
            if values.iter().any(|v| !v.is_finite()) {
                return Err(PyValueError::new_err("Finite utility per root action required"));
            }
            // Root selection (C.4) for the opponent reads its per-root values.
            self.last_margins = values.clone();
        } else if !self.plain {
            let margins: Vec<f64> = values.iter().zip(&self.groups).map(|(v, g)| v + g.alternate).collect();
            self.rms.update(&margins).map_err(PyValueError::new_err)?;
            self.last_margins = margins;
        }
        self.iteration += 1;
        self.last_values = values;
        Ok(())
    }

    /// C.4 selection (NativeGrowingSearch.select_history with the native
    /// conditional values). Returns None for a terminal/New/unvalued path.
    /// `weights` is root_weights() (ignored for a plain tree).
    fn select(&mut self, eng: &EqEngine, player: u8, weights: &[f64]) -> Result<Option<u32>, String> {
        let mut h = if self.plain {
            let w = self.plain_weights.clone();
            self.frontier[sample(&mut self.rng, &w)?]
        } else {
            let g = if player == 1 {
                let groups = &self.groups;
                self.root_stats.choose(&self.last_margins, weights, &mut self.rng,
                                       |a, b| groups[a].key < groups[b].key)?
            } else {
                sample(&mut self.rng, weights)?
            };
            let probs: Vec<f64> = self.groups[g].chance.iter().map(|(_, p)| *p).collect();
            let i = sample(&mut self.rng, &probs)?;
            self.groups[g].chance[i].0
        };
        loop {
            let n = &self.nodes[h as usize];
            if n.role == TERMINAL || self.is_new[h as usize] {
                return Ok(None);
            }
            if n.role == LEAF {
                return Ok(Some(h));
            }
            if n.role == CHANCE {
                let probs = n.probs.clone();
                let i = sample(&mut self.rng, &probs)?;
                h = self.nodes[h as usize].children[i];
                continue;
            }
            let (iset, count, actor) = (n.iset, n.children.len(), n.actor);
            let strategy = eng.strategy_n(iset, count);
            let a = if actor == player {
                let Some(cond) = eng.cond_n(iset, count) else {
                    // Not traversed by its owner with positive reach in a pass
                    // yet. The Python search falls back to an exact float
                    // recomputation here; the native search skips this pick.
                    self.status.cond_missing += 1;
                    return Ok(None);
                };
                let stats = self.stats.entry(iset).or_insert_with(|| Stats::new(count));
                stats.choose(&cond, &strategy, &mut self.rng, |a, b| a < b)?
            } else {
                sample(&mut self.rng, &strategy)?
            };
            h = self.nodes[h as usize].children[a];
        }
    }

    /// NativeGrowingSearch.publish_expansion (non-strict).
    fn publish(&mut self, eng: &mut EqEngine, h: u32, kids: Vec<ChildOut>, own: Option<Arc<Payload>>) -> Result<Published, String> {
        self.publish_as(eng, h, kids, false, own)
    }

    /// `own` is h's record when h had none stored (a derived leaf): an expanded
    /// node keeps its record so its children can derive theirs.
    fn publish_as(&mut self, eng: &mut EqEngine, h: u32, kids: Vec<ChildOut>, initial: bool,
                  own: Option<Arc<Payload>>) -> Result<Published, String> {
        if self.nodes[h as usize].role != LEAF {
            return Ok(Published::Duplicate);
        }
        if self.is_new[h as usize] && !initial {
            return Err("Solver must first visit a newly added boundary".into());
        }
        if self.nodes.len() + kids.len() > self.max_nodes {
            return Ok(Published::NodeLimit);
        }
        let actor = self.nodes[h as usize].actor;
        let key_iset = self.nodes[h as usize].iset;
        let labels: Vec<String> = kids.iter().map(|c| c.action.clone()).collect();
        if let Some(existing) = self.labels.get(&key_iset) {
            if *existing != labels {
                return Err("Canonical infoset has inconsistent action identities".into());
            }
        }
        let first_native = eng.nodes.len() as u32;
        let mut native_children = Vec::with_capacity(kids.len());
        let mut child_isets = Vec::with_capacity(kids.len());
        for c in &kids {
            let id = if c.terminal {
                child_isets.push(0);
                eng.add_node(true, true, c.value, c.value, 0)
            } else {
                let iset = self.intern(c.actor, &c.info[c.actor as usize]);
                child_isets.push(iset);
                eng.add_node(c.actor == 0, false, c.value, c.value, iset)
            };
            native_children.push(id);
        }
        let is_new_key = !self.labels.contains_key(&key_iset);
        // Python interns the parent key after its children; it already exists
        // (the leaf was registered with it), so this only asserts identity.
        eng.promote_trusted(self.nodes[h as usize].native, actor == 0, key_iset,
                            (0..kids.len() as u32).collect(), native_children.clone());
        self.dirty.push(self.nodes[h as usize].native);
        self.labels.insert(key_iset, labels);
        if is_new_key {
            let sign = if actor == 0 { 1.0 } else { -1.0 };
            let mut best = 0;
            for i in 1..kids.len() {
                let (a, b) = (-sign * kids[i].value, -sign * kids[best].value);
                if a < b || (a == b && kids[i].action < kids[best].action) {
                    best = i;
                }
            }
            for i in 0..kids.len() {
                eng.seed_regret(key_iset, i as u32, if i == best { 1.0 } else { 0.0 });
            }
        }
        let mut ids = Vec::with_capacity(kids.len());
        let first_child = self.nodes.len() as u32;
        for (i, c) in kids.iter().enumerate() {
            let idx = self.nodes.len() as u32;
            let info = [self.info_id(&c.info[0]), self.info_id(&c.info[1])];
            self.nodes.push(TNode {
                native: native_children[i],
                parent: h,
                slot: i as u32,
                role: if c.terminal { TERMINAL } else { LEAF },
                actor: if c.terminal { 0 } else { c.actor },
                iset: child_isets[i],
                children: Vec::new(),
                probs: Vec::new(),
                payload: None,
                info,
            });
            self.is_new.push(false);
            self.add_new(idx);
            ids.push(idx);
        }
        let parent = &mut self.nodes[h as usize];
        parent.role = if actor == 0 { US } else { OPP };
        parent.children = ids;
        if parent.payload.is_none() {
            parent.payload = own;
        }
        self.revision += 1;
        // Payloads are not needed in the log (Python rebuilds records).
        if self.keep_log {
            self.log.push((h, first_child, first_native, kids));
        }
        Ok(Published::Done)
    }

    /// Expected utility (our perspective) of every frontier root under the
    /// current profile; leaves contribute their stored evaluator value.
    fn frontier_values(&self, eng: &EqEngine) -> Vec<f64> {
        let mut value = vec![f64::NAN; self.nodes.len()];
        let mut out = Vec::with_capacity(self.frontier.len());
        for &root in &self.frontier {
            let mut stack = vec![(root, false)];
            while let Some((h, done)) = stack.pop() {
                let n = &self.nodes[h as usize];
                if n.role == LEAF || n.role == TERMINAL {
                    value[h as usize] = eng.nodes[n.native as usize].leaf_value;
                    continue;
                }
                if !done {
                    stack.push((h, true));
                    for &c in &n.children {
                        stack.push((c, false));
                    }
                    continue;
                }
                let weights = if n.role == CHANCE { n.probs.clone() } else { eng.strategy_n(n.iset, n.children.len()) };
                let mut v = 0.0;
                for (w, &c) in weights.iter().zip(&n.children) {
                    v += w * value[c as usize];
                }
                value[h as usize] = v;
            }
            out.push(value[root as usize]);
        }
        out
    }

    /// Carryover (IncrementalChessSession._retain + partial_retained_root_groups)
    /// on this searched tree under its final profile and root reach.
    fn retain(&self, eng: &EqEngine, our_info: &str, k: usize) -> Result<Retained, String> {
        let n = self.nodes.len();
        // Root reach (chance, us, opponent): the post-iterate blended weights
        // (gadget) or the uniform initial-game prior split by opponent infoset.
        let mut reach = vec![(0.0f64, 0.0f64, 0.0f64); n];
        let mut stack: Vec<u32> = Vec::new();
        if self.plain {
            let mut by_j: FxHashMap<u32, f64> = FxHashMap::default();
            for (h, w) in self.frontier.iter().zip(&self.plain_weights) {
                *by_j.entry(self.nodes[*h as usize].info[1]).or_default() += w;
            }
            for (h, w) in self.frontier.iter().zip(&self.plain_weights) {
                let j = by_j[&self.nodes[*h as usize].info[1]];
                reach[*h as usize] = (w / j, 1.0, j);
                stack.push(*h);
            }
        } else {
            let q = self.root_weights();
            for (g, w) in self.groups.iter().zip(&q) {
                for (h, p) in &g.chance {
                    reach[*h as usize] = (*p, 1.0, *w);
                    stack.push(*h);
                }
            }
        }
        let roots = stack.clone();
        while let Some(h) = stack.pop() {
            let node = &self.nodes[h as usize];
            let (c, u, o) = reach[h as usize];
            match node.role {
                CHANCE => for (p, &ch) in node.probs.iter().zip(&node.children) {
                    reach[ch as usize] = (c * p, u, o);
                    stack.push(ch);
                },
                US | OPP => {
                    let sigma = eng.strategy_n(node.iset, node.children.len());
                    for (p, &ch) in sigma.iter().zip(&node.children) {
                        reach[ch as usize] = if node.role == US { (c, u * p, o) } else { (c, u, o * p) };
                        stack.push(ch);
                    }
                }
                _ => {}
            }
        }
        // Values under the final profile.
        let mut value = vec![0.0f64; n];
        for &root in &roots {
            let mut st = vec![(root, false)];
            while let Some((h, done)) = st.pop() {
                let node = &self.nodes[h as usize];
                if node.children.is_empty() {
                    value[h as usize] = eng.nodes[node.native as usize].leaf_value;
                    continue;
                }
                if !done {
                    st.push((h, true));
                    st.extend(node.children.iter().map(|&c| (c, false)));
                    continue;
                }
                let w = if node.role == CHANCE { node.probs.clone() } else { eng.strategy_n(node.iset, node.children.len()) };
                value[h as usize] = w.iter().zip(&node.children).map(|(p, &c)| p * value[c as usize]).sum();
            }
        }
        let mut out = Retained::default();
        let Some(our) = self.info.get(our_info) else { return Ok(out) };
        let current: Vec<u32> = (0..n as u32).filter(|&h| {
            let node = &self.nodes[h as usize];
            node.info[0] == our && (node.role == US || (node.role == LEAF && node.actor == 0))
        }).collect();
        if current.is_empty() {
            return Ok(out);
        }
        // I^k: histories at infoset-graph distance < k.
        let mut known = vec![false; n];
        for &h in &current {
            known[h as usize] = true;
        }
        for _ in 1..k {
            let mut parts: [std::collections::HashSet<u32>; 2] = Default::default();
            for h in 0..n {
                if known[h] {
                    parts[0].insert(self.nodes[h].info[0]);
                    parts[1].insert(self.nodes[h].info[1]);
                }
            }
            let mut changed = false;
            for h in 0..n {
                if !known[h] && (parts[0].contains(&self.nodes[h].info[0]) || parts[1].contains(&self.nodes[h].info[1])) {
                    known[h] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let mut active = vec![false; n];
        let mut st: Vec<u32> = (0..n as u32).filter(|&h| known[h as usize]).collect();
        while let Some(h) = st.pop() {
            if !active[h as usize] {
                active[h as usize] = true;
                st.extend(self.nodes[h as usize].children.iter().copied());
            }
        }
        let frontier: Vec<u32> = (0..n as u32).filter(|&h| {
            let p = self.nodes[h as usize].parent;
            active[h as usize] && (p == NONE || !active[p as usize])
        }).collect();
        let mut grouped: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        for &h in &frontier {
            grouped.entry(self.nodes[h as usize].info[1]).or_default().push(h);
        }
        // Opponent infoset members over the whole old tree, for the infosets
        // used below only: the retained groups and their remembered ancestors.
        let mut wanted = vec![false; self.info.strs.len()];
        for (&j, hs) in &grouped {
            wanted[j as usize] = true;
            let mut h = hs[0];
            while self.nodes[h as usize].parent != NONE {
                let parent = self.nodes[h as usize].parent;
                if self.nodes[parent as usize].role == OPP {
                    wanted[self.nodes[parent as usize].info[1] as usize] = true;
                }
                h = parent;
            }
        }
        let mut members: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        for h in 0..n as u32 {
            let j = self.nodes[h as usize].info[1];
            if wanted[j as usize] {
                members.entry(j).or_default().push(h);
            }
        }
        let cfv_of = |j: u32| -> (f64, Vec<f64>) {
            let hs = &members[&j];
            let w = |h: u32| { let r = reach[h as usize]; r.0 * r.1 };
            let cfv: f64 = hs.iter().map(|&h| w(h) * value[h as usize]).sum();
            let expanded = hs.iter().find(|&&h| self.nodes[h as usize].role == OPP);
            let actions = match expanded {
                None => Vec::new(),
                Some(&e) => (0..self.nodes[e as usize].children.len()).map(|a| hs.iter().map(|&h| {
                    let node = &self.nodes[h as usize];
                    w(h) * if node.role == OPP { value[node.children[a] as usize] } else { value[h as usize] }
                }).sum()).collect(),
            };
            (cfv, actions)
        };
        for (j, hs) in grouped {
            let mut all = members[&j].clone();
            let mut mine = hs.clone();
            all.sort_unstable();
            mine.sort_unstable();
            if all != mine {
                return Err("incomplete: Retained roots must include the complete old opponent infoset".into());
            }
            let path_of = |mut h: u32| -> Vec<(u32, usize)> {
                let mut path = Vec::new();
                while self.nodes[h as usize].parent != NONE {
                    let parent = self.nodes[h as usize].parent;
                    if self.nodes[parent as usize].role == OPP {
                        path.push((self.nodes[parent as usize].info[1], self.nodes[h as usize].slot as usize));
                    }
                    h = parent;
                }
                path.reverse();
                path
            };
            let path = path_of(hs[0]);
            if hs.iter().any(|&h| path_of(h) != path) {
                return Err("incomplete: Opponent root group needs one remembered ancestor sequence".into());
            }
            let (cfv, _) = cfv_of(j);
            let mut terms = Vec::new();
            for (info, slot) in path {
                let (c, actions) = cfv_of(info);
                let opp = members[&info].iter().find(|&&h| self.nodes[h as usize].role == OPP).copied().unwrap();
                let label = self.labels.get(&self.nodes[opp as usize].iset)
                    .and_then(|l| l.get(slot)).cloned().unwrap_or_default();
                // Conditional (per-unit-reach) values at J', the same scale as
                // the conditional alternate at J: an unnormalized CFV gift is
                // shrunk by the old root weight times our reach and would
                // barely lower the alternate.
                let nj: f64 = members[&info].iter().map(|&h| { let r = reach[h as usize]; r.0 * r.1 }).sum();
                let (c, a) = if nj > 0.0 { (c / nj, actions[slot] / nj) } else { (0.0, 0.0) };
                terms.push((self.info.str(info).to_string(), label, c, a));
            }
            let rows = hs.iter().map(|&h| { let r = reach[h as usize]; (h, r.0, r.1, r.2) }).collect();
            out.groups.push((self.info.str(j).to_string(), rows, cfv, terms));
        }
        // Publications on the paths to, and inside, the retained subtree.
        let mut needed = active.clone();
        for h in 0..n {
            if active[h] {
                let mut p = self.nodes[h].parent;
                while p != NONE && !needed[p as usize] {
                    needed[p as usize] = true;
                    p = self.nodes[p as usize].parent;
                }
            }
        }
        out.entries = self.log.iter().enumerate().filter(|(_, e)| needed[e.0 as usize]).map(|(i, _)| i).collect();
        out.current = current;
        out.active = (0..n as u32).filter(|&h| active[h as usize]).collect();
        Ok(out)
    }

    fn blank(perspective: bool, max_nodes: usize, rng: Mt19937) -> TreeState {
        TreeState {
            nodes: Vec::new(), is_new: Vec::new(), new_groups: FxHashMap::default(),
            intern: FxHashMap::default(), next_iset: 0, added_infosets: Vec::new(),
            labels: FxHashMap::default(), frontier: Vec::new(), roots: Vec::new(), plain: false,
            plain_weights: Vec::new(), groups: Vec::new(),
            rms: RootRms { r: Vec::new(), last: Vec::new(), mm_r: Vec::new(), mm_last: Vec::new() },
            kl: None,
            root_stats: Stats::new(0), stats: FxHashMap::default(), last_margins: Vec::new(),
            last_values: Vec::new(), iteration: 0, revision: 0, perspective, max_nodes, rng,
            log: Vec::new(), log_cursor: 0, info: InfoTable::default(),
            timed: Vec::new(), status: Status::default(), scratch: PassScratch::default(), fast_pass: true, dirty: Vec::new(), keep_log: true,
            native_index: None,
        }
    }

    /// h's record: stored, or derived from its expanded parent.
    fn payload_of(&self, h: u32) -> Result<Option<Arc<Payload>>, String> {
        let n = &self.nodes[h as usize];
        if let Some(p) = &n.payload {
            return Ok(Some(p.clone()));
        }
        if n.role == TERMINAL || n.parent == NONE {
            return Ok(None);
        }
        match &self.nodes[n.parent as usize].payload {
            Some(pp) => Ok(Some(Arc::new(derive(pp, n.slot, self.perspective)?))),
            None => Ok(None),
        }
    }

    fn record_of(&self, h: u32) -> Option<(String, Vec<(String, bool, u64, Option<u8>)>)> {
        let p = self.payload_of(h).ok()??;
        let p = &p;
        let mut keys = Vec::new();
        let mut cur = p.chain.as_ref();
        while let Some(c) = cur {
            keys.push((c.key.placement.clone(), c.key.turn, c.key.rights, c.key.ep));
            cur = c.prev.as_ref();
        }
        keys.reverse();
        Some((p.fen.clone(), keys))
    }

    /// Copy old subtree `h` (NativeGrowingSearch._compile semantics) into self.
    #[allow(clippy::too_many_arguments)]
    fn copy_from(&mut self, old: &TreeState, oe: &EqEngine, ne: &mut EqEngine, h: u32, parent: u32,
                 slot: u32, cx: &mut CopyCx) -> PyResult<(u32, u32)> {
        let on = &old.nodes[h as usize];
        let info = [self.remap_info(old, on.info[0], cx), self.remap_info(old, on.info[1], cx)];
        let idx = self.nodes.len() as u32;
        // A copied root has no parent to derive its record from.
        let payload = if parent == NONE {
            old.payload_cached(h, &mut cx.kids).map_err(PyValueError::new_err)?
        } else {
            on.payload.clone()
        };
        self.nodes.push(TNode { native: 0, parent, slot, role: on.role, actor: on.actor, iset: 0,
                                children: Vec::new(), probs: on.probs.clone(), payload, info });
        self.is_new.push(false);
        let v = oe.nodes[on.native as usize].leaf_value;
        let (native, iset) = match on.role {
            TERMINAL => (ne.add_node(true, true, v, v, 0), 0),
            LEAF => {
                let iset = self.intern_id(on.actor, info[on.actor as usize]);
                (ne.add_node(on.actor == 0, false, v, 0.0, iset), iset)
            }
            US | OPP => {
                let iset = self.intern_id(on.actor, info[on.actor as usize]);
                let native = ne.add_node(on.actor == 0, false, 0.0, 0.0, iset);
                let mut kids = Vec::new();
                let mut natives = Vec::new();
                for (i, &c) in on.children.iter().enumerate() {
                    let (ci, cn) = self.copy_from(old, oe, ne, c, idx, i as u32, cx)?;
                    kids.push(ci);
                    natives.push(cn);
                }
                ne.link_children(native, (0..kids.len() as u32).collect(), natives)?;
                if let Some(l) = old.labels.get(&on.iset) {
                    if let Some(existing) = self.labels.get(&iset) {
                        if existing != l {
                            return Err(PyValueError::new_err("retained infoset has inconsistent actions"));
                        }
                    }
                    self.labels.insert(iset, l.clone());
                }
                if cx.seeded.insert(iset) {
                    // Warm start from the old profile (NativeGrowingSearch seeds
                    // retained infosets from the previous policy).
                    for (i, p) in oe.strategy_n(on.iset, kids.len()).into_iter().enumerate() {
                        ne.seed_regret(iset, i as u32, p);
                    }
                }
                self.nodes[idx as usize].children = kids;
                (native, iset)
            }
            _ => {
                let mut kids = Vec::new();
                let mut natives = Vec::new();
                for (i, &c) in on.children.iter().enumerate() {
                    let (ci, cn) = self.copy_from(old, oe, ne, c, idx, i as u32, cx)?;
                    kids.push(ci);
                    natives.push(cn);
                }
                let native = ne.add_chance_node(on.probs.clone(), natives)?;
                self.nodes[idx as usize].children = kids;
                (native, 0)
            }
        };
        let node = &mut self.nodes[idx as usize];
        node.native = native;
        node.iset = iset;
        Ok((idx, native))
    }

    fn record_timed(&mut self, eng: &EqEngine, root: Option<(u32, usize)>, elapsed: f64) {
        if let Some((iset, n)) = root {
            let s = eng.strategy_n(iset, n);
            let support: Vec<u32> = (0..n as u32).filter(|&a| s[a as usize] > 0.0).collect();
            self.timed.push((elapsed, support));
        }
    }
}

// ---------------------------------------------------------------------------
// Threaded search loop.

/// Per-carryover memo for copy_from: seeded infosets, old -> new infoset
/// string ids, and generated children by old parent (for root records).
#[derive(Default)]
struct CopyCx {
    seeded: std::collections::HashSet<u32>,
    info: Vec<u32>,
    kids: FxHashMap<u32, Vec<ChildInfo>>,
}

struct Task {
    h: u32,
    /// h's record, or its parent's when `slot` is set (derive h's first).
    payload: Arc<Payload>,
    slot: Option<u32>,
}

/// (leaf, children, seconds, the leaf's record when it was derived).
type TaskResult = (u32, Result<Vec<ChildOut>, String>, f64, Option<Arc<Payload>>);

fn expander_loop(rx: Arc<Mutex<Receiver<Task>>>, tx: Sender<TaskResult>, stop: Arc<AtomicBool>,
                 mut eval: SfEval, perspective: bool) -> SfEval {
    while !stop.load(Ordering::Acquire) {
        let task = {
            let r = rx.lock().unwrap();
            r.recv_timeout(Duration::from_millis(5))
        };
        match task {
            Ok(t) => {
                let t0 = FastInstant::now();
                let (res, own) = match t.slot {
                    None => (expand(&t.payload, perspective, &mut eval), None),
                    Some(slot) => match derive(&t.payload, slot, perspective) {
                        Ok(p) => {
                            let p = Arc::new(p);
                            (expand(&p, perspective, &mut eval), Some(p))
                        }
                        Err(e) => (Err(e), None),
                    },
                };
                if tx.send((t.h, res, t0.secs(), own)).is_err() {
                    break;
                }
            }
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
    eval
}

/// Upper bound on queued expansions per solver pass (OBSCURO_MAX_INFLIGHT, default 64).
fn max_inflight() -> usize {
    std::env::var("OBSCURO_MAX_INFLIGHT").ok().and_then(|v| v.parse().ok()).filter(|&v: &usize| v >= 4).unwrap_or(64)
}

struct SearchParams {
    elapsed0: f64,
    expand_until: f64,
    deadline: f64,
    budget: f64,
    max_iterations: u64,
    max_attempts: u64,
    root: Option<(u32, usize)>,
    target: usize,
}

struct Loop<'a> {
    st: &'a mut TreeState,
    eng: &'a mut EqEngine,
    p: &'a SearchParams,
    t0: FastInstant,
    tasks: Option<Sender<Task>>,
    results: Receiver<TaskResult>,
    stop: Arc<AtomicBool>,
    handles: Vec<std::thread::JoinHandle<SfEval>>,
    evals: Vec<SfEval>,
    inflight: HashSet<u32>,
    pending: Vec<u32>,
    player: u8,
    ema_expand: f64,
    last_step: f64,
    workers: usize,
    /// root_weights(), refreshed after every completed iteration.
    weights: Vec<f64>,
}

impl Loop<'_> {
    fn elapsed(&self) -> f64 {
        self.p.elapsed0 + self.t0.secs()
    }

    fn publish_result(&mut self, (h, res, secs, own): TaskResult) {
        self.inflight.remove(&h);
        let kids = match res {
            Ok(k) => k,
            Err(e) => {
                self.st.status.errors.push(e);
                self.stop.store(true, Ordering::Release);
                return;
            }
        };
        self.st.status.evaluations += 1;
        self.st.status.expand_seconds += secs;
        self.ema_expand = if self.ema_expand == 0.0 { secs } else { 0.9 * self.ema_expand + 0.1 * secs };
        let t = FastInstant::now();
        match self.st.publish(self.eng, h, kids, own) {
            Ok(Published::Done) => {
                self.st.status.publications += 1;
                let now = self.elapsed();
                if now > self.p.deadline {
                    self.st.status.late_publications += 1;
                    let over = now - self.p.deadline;
                    if over > self.st.status.deadline_overrun_seconds {
                        self.st.status.deadline_overrun_seconds = over;
                    }
                }
            }
            Ok(Published::Duplicate) => self.st.status.duplicates += 1,
            Ok(Published::NodeLimit) => {
                self.st.status.node_limit = true;
                self.stop.store(true, Ordering::Release);
            }
            Err(e) => {
                self.st.status.errors.push(e);
                self.stop.store(true, Ordering::Release);
            }
        }
        self.st.status.publish_seconds += t.secs();
    }

    fn drain(&mut self) {
        while let Ok(r) = self.results.try_recv() {
            self.publish_result(r);
        }
    }

    /// GrowingWorkers.service: publish finished work, then queue selections.
    fn service(&mut self) {
        self.drain();
        if self.stop.load(Ordering::Acquire) || self.elapsed() >= self.p.expand_until {
            return;
        }
        let target = if self.p.target > 0 {
            self.p.target
        } else if self.ema_expand > 0.0 {
            // Enough work for every expander until the next service, with
            // half again as slack for slow expansions.
            let per = 1.5 * self.last_step / self.ema_expand;
            (2 + (per * self.workers as f64).ceil() as usize).clamp(4, max_inflight())
        } else {
            4
        };
        let t = FastInstant::now();
        let mut tries = 0;
        while self.inflight.len() < target && self.st.status.attempts < self.p.max_attempts && tries < 4 * target {
            tries += 1;
            self.st.status.attempts += 1;
            let player = self.player;
            self.player = 1 - player;
            let sel = match self.st.select(self.eng, player, &self.weights) {
                Ok(s) => s,
                Err(e) => {
                    self.st.status.errors.push(e);
                    self.stop.store(true, Ordering::Release);
                    break;
                }
            };
            let Some(h) = sel else {
                self.st.status.select_none += 1;
                continue;
            };
            if self.inflight.contains(&h) {
                self.st.status.duplicates += 1;
                continue;
            }
            let n = &self.st.nodes[h as usize];
            let task = match (&n.payload, n.parent) {
                (Some(p), _) => Task { h, payload: p.clone(), slot: None },
                (None, parent) if parent != NONE && self.st.nodes[parent as usize].payload.is_some() =>
                    Task { h, payload: self.st.nodes[parent as usize].payload.clone().unwrap(), slot: Some(n.slot) },
                _ => {
                    self.st.status.errors.push("Selected leaf has no record".into());
                    self.stop.store(true, Ordering::Release);
                    break;
                }
            };
            self.inflight.insert(h);
            if let Some(tx) = &self.tasks {
                let _ = tx.send(task);
            }
        }
        self.st.status.max_inflight = self.st.status.max_inflight.max(self.inflight.len());
        self.st.status.select_seconds += t.secs();
    }

    fn stop_and_join(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.tasks = None;
        for handle in self.handles.drain(..) {
            match handle.join() {
                Ok(e) => self.evals.push(e),
                Err(_) => self.st.status.errors.push("expander thread panicked".into()),
            }
        }
        self.drain();
        self.inflight.clear();
    }

    fn solve_once(&mut self, joined: bool) -> PyResult<()> {
        let t = FastInstant::now();
        self.st.half_step(self.eng, 0, &self.weights)?;
        let first = t.secs();
        self.st.status.step_seconds += first;
        // Selection reads the last completed iteration's root margins.
        if !joined && self.st.iteration > 0 {
            self.last_step = first;
            self.service();
        }
        let t = FastInstant::now();
        let values = self.st.half_step(self.eng, 1, &self.weights)?;
        self.st.finish_step(values)?;
        self.weights = self.st.root_weights();
        self.last_step = t.secs();
        self.st.status.step_seconds += self.last_step;
        let now = self.elapsed();
        self.st.record_timed(self.eng, self.p.root, now);
        if !joined {
            self.service();
        }
        Ok(())
    }

    fn run(&mut self) -> PyResult<()> {
        let mut joined = false;
        let mut i = 0u64;
        let result = (|| -> PyResult<()> {
            loop {
                if !joined && self.elapsed() >= self.p.expand_until {
                    self.stop_and_join();
                    joined = true;
                }
                self.solve_once(joined)?;
                i += 1;
                if i >= self.p.max_iterations || self.elapsed() >= self.p.budget {
                    break;
                }
            }
            Ok(())
        })();
        if !joined {
            self.stop_and_join();
        }
        result?;
        if !joined {
            // In-flight evaluations may have published after the last pass.
            self.solve_once(true)?;
        }
        let _ = &self.pending;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Python surface.

type ChildTuple = (String, String, String, bool, u64, Option<u8>, String, String, f64, i8, String, String);
/// (parent index, first native child id, children); children get consecutive
/// tree indices in publication order.
type LogEntry = (u32, u32, Vec<ChildTuple>);

fn log_entry(e: &(u32, u32, u32, Vec<ChildOut>)) -> LogEntry {
    let (h, _first_child, first_native, kids) = e;
    (*h, *first_native, kids.iter().map(|c| {
        (c.action.clone(), c.fen.clone(), c.key.placement.clone(), c.key.turn, c.key.rights, c.key.ep,
         c.obs_white.clone(), c.obs_black.clone(), c.value, if c.terminal { -1 } else { c.actor as i8 },
         c.info[0].clone(), c.info[1].clone())
    }).collect())
}

#[pyclass(unsendable)]
pub struct ObscuroTree {
    st: TreeState,
    engine: Option<EqEngine>,
}

type NodeSpec = (i64, u32, u8, u8, u32, u32, Vec<u32>, Vec<f64>, String, String);
type PayloadSpec = (u32, String, Vec<(String, bool, u64, Option<u8>)>, Vec<(String, String)>, Vec<(String, String)>);

fn take_engine(engine: &Bound<'_, EqEngine>) -> EqEngine {
    let mut guard = engine.borrow_mut();
    std::mem::replace(&mut *guard, EqEngine::new(vec![0; 624], 624))
}

fn put_engine(engine: &Bound<'_, EqEngine>, e: EqEngine) {
    let mut guard = engine.borrow_mut();
    *guard = e;
}

impl ObscuroTree {
    fn eng(&mut self) -> PyResult<&mut EqEngine> {
        self.engine.as_mut().ok_or_else(|| PyValueError::new_err("attach an engine first"))
    }
}

#[pymethods]
impl ObscuroTree {
    /// nodes: (parent or -1, slot, role, actor, native id, engine infoset,
    /// children in action-index order, chance probabilities).
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(nodes: Vec<NodeSpec>, payloads: Vec<PayloadSpec>, infosets: Vec<(u8, String, u32)>,
           labels: Vec<(u32, Vec<String>)>, new: Vec<u32>, frontier: Vec<u32>, roots: Vec<u32>,
           plain: bool, plain_weights: Vec<f64>, groups: Vec<(String, Vec<(u32, f64)>, f64, f64)>,
           rm_r: Vec<(f64, f64)>, rm_last: Vec<(f64, f64)>, mm_r: Vec<f64>, mm_last: Vec<f64>,
           last_margins: Vec<f64>, iteration: u64, perspective: bool, max_nodes: usize,
           rng_words: Vec<u32>, rng_index: usize) -> PyResult<Self> {
        if rng_words.len() != 624 {
            return Err(PyValueError::new_err("CPython Mersenne Twister state required"));
        }
        let count = nodes.len();
        let mut tnodes = Vec::with_capacity(count);
        let mut info = InfoTable::default();
        for (parent, slot, role, actor, native, iset, children, probs, i0, i1) in nodes {
            let ids = [info.id(&i0), info.id(&i1)];
            if role > CHANCE || children.iter().any(|&c| c as usize >= count) {
                return Err(PyValueError::new_err("bad node spec"));
            }
            tnodes.push(TNode {
                native,
                parent: if parent < 0 { NONE } else { parent as u32 },
                slot,
                role,
                actor,
                iset,
                children,
                probs,
                payload: None,
                info: ids,
            });
        }
        for (idx, fen, positions, e0, e1) in payloads {
            let mut chain: Option<Arc<Chain>> = None;
            for (placement, turn, rights, ep) in positions {
                chain = Some(Arc::new(Chain { key: PosKey { placement, turn, rights, ep }, prev: chain }));
            }
            let node = tnodes.get_mut(idx as usize).ok_or_else(|| PyValueError::new_err("payload index"))?;
            node.payload = Some(Arc::new(Payload { fen, chain, private: [Priv::from_events(&e0), Priv::from_events(&e1)] }));
        }
        let next_iset = infosets.iter().map(|(_, _, i)| i + 1).max().unwrap_or(0);
        let intern = infosets.into_iter().map(|(p, s, i)| ((p, info.id(&s)), i)).collect();
        let n_groups = groups.len();
        let groups: Vec<Group> = groups.into_iter()
            .map(|(key, chance, alternate, alpha)| Group { key, chance, alternate, alpha }).collect();
        let mut st = TreeState {
            is_new: vec![false; count],
            nodes: tnodes,
            new_groups: FxHashMap::default(),
            intern,
            next_iset,
            added_infosets: Vec::new(),
            labels: labels.into_iter().collect(),
            frontier,
            roots,
            plain,
            plain_weights,
            groups,
            rms: RootRms {
                r: rm_r.into_iter().map(|(a, b)| [a, b]).collect(),
                last: rm_last.into_iter().map(|(a, b)| [a, b]).collect(),
                mm_r,
                mm_last,
            },
            kl: None,
            root_stats: Stats::new(n_groups),
            stats: FxHashMap::default(),
            last_margins,
            last_values: Vec::new(),
            iteration,
            revision: 0,
            perspective,
            max_nodes,
            rng: Mt19937::from_state(&rng_words, rng_index),
            log: Vec::new(),
            log_cursor: 0,
            keep_log: true,
            native_index: None,
            info,
            timed: Vec::new(),
            status: Status::default(),
            scratch: PassScratch::default(),
            fast_pass: true,
            dirty: Vec::new(),
        };
        for h in new {
            st.add_new(h);
        }
        Ok(ObscuroTree { st, engine: None })
    }

    fn attach(&mut self, engine: &Bound<'_, EqEngine>) {
        self.engine = Some(take_engine(engine));
    }

    fn detach(&mut self, engine: &Bound<'_, EqEngine>) -> PyResult<()> {
        let e = self.engine.take().ok_or_else(|| PyValueError::new_err("no engine attached"))?;
        put_engine(engine, e);
        Ok(())
    }

    fn step(&mut self) -> PyResult<Vec<f64>> {
        let mut eng = self.engine.take().ok_or_else(|| PyValueError::new_err("attach an engine first"))?;
        let r = self.st.step(&mut eng);
        self.engine = Some(eng);
        r?;
        Ok(self.st.last_values.clone())
    }

    fn select(&mut self, player: u8) -> PyResult<Option<u32>> {
        let eng = self.engine.take().ok_or_else(|| PyValueError::new_err("attach an engine first"))?;
        let weights = self.st.root_weights();
        let r = self.st.select(&eng, player, &weights);
        self.engine = Some(eng);
        r.map_err(PyValueError::new_err)
    }

    /// Expand and publish one leaf with a caller-owned evaluator. Returns
    /// "done", "duplicate" or "node-limit".
    fn expand_publish(&mut self, h: u32, evaluator: &Bound<'_, ObscuroSfEvaluator>) -> PyResult<&'static str> {
        if h as usize >= self.st.nodes.len() {
            return Err(PyValueError::new_err("not an expandable leaf"));
        }
        let payload = self.st.payload_of(h).map_err(PyValueError::new_err)?
            .ok_or_else(|| PyValueError::new_err("not an expandable leaf"))?;
        let kids = {
            let mut ev = evaluator.borrow_mut();
            let e = ev.inner.as_mut().ok_or_else(|| PyValueError::new_err("closed evaluator"))?;
            expand(&payload, self.st.perspective, e).map_err(PyRuntimeError::new_err)?
        };
        self.eng()?;
        let mut eng = self.engine.take().unwrap();
        let r = self.st.publish(&mut eng, h, kids, Some(payload));
        self.engine = Some(eng);
        match r.map_err(PyValueError::new_err)? {
            Published::Done => Ok("done"),
            Published::Duplicate => Ok("duplicate"),
            Published::NodeLimit => Ok("node-limit"),
        }
    }

    fn new_list(&self) -> Vec<u32> {
        let mut v: Vec<u32> = (0..self.st.nodes.len() as u32).filter(|&h| self.st.is_new[h as usize]).collect();
        v.sort_unstable();
        v
    }

    #[allow(clippy::type_complexity)]
    fn root_state(&self) -> (Vec<(f64, f64)>, Vec<(f64, f64)>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let rms = &self.st.rms;
        (rms.r.iter().map(|x| (x[0], x[1])).collect(), rms.last.iter().map(|x| (x[0], x[1])).collect(),
         rms.mm_r.clone(), rms.mm_last.clone(), self.st.last_margins.clone())
    }

    fn set_root_state(&mut self, r: Vec<(f64, f64)>, last: Vec<(f64, f64)>, mm_r: Vec<f64>, mm_last: Vec<f64>) {
        self.st.rms = RootRms {
            r: r.into_iter().map(|(a, b)| [a, b]).collect(),
            last: last.into_iter().map(|(a, b)| [a, b]).collect(),
            mm_r,
            mm_last,
        };
    }

    fn root_weights(&self) -> Vec<f64> {
        self.st.root_weights()
    }

    /// Replace the Resolve/Maxmargin root with the KL soft gadget: `prior` is
    /// p(J) in `group_keys()` order (normalised here), `lambda` > 0 the price
    /// per nat. Call before searching; the tree keeps it for its lifetime.
    fn set_kl_gadget(&mut self, lambda: f64, prior: Vec<f64>) -> PyResult<()> {
        if self.st.plain {
            return Err(PyValueError::new_err("a plain (initial-game) tree has no root gadget"));
        }
        if !(lambda.is_finite() && lambda > 0.0) {
            return Err(PyValueError::new_err("KL gadget lambda must be positive and finite"));
        }
        if prior.len() != self.st.groups.len() || prior.iter().any(|p| !p.is_finite() || *p < 0.0) {
            return Err(PyValueError::new_err("KL prior must give a nonnegative weight per root group"));
        }
        let total = np_sum(&prior);
        if total <= 0.0 {
            return Err(PyValueError::new_err("KL prior needs positive mass"));
        }
        self.st.kl = Some(KlGadget { lambda, prior: prior.iter().map(|p| p / total).collect() });
        Ok(())
    }

    /// (lambda, normalised prior) when the KL gadget is active.
    fn kl_gadget(&self) -> Option<(f64, Vec<f64>)> {
        self.st.kl.as_ref().map(|k| (k.lambda, k.prior.clone()))
    }

    fn rng_state(&self) -> (Vec<u32>, usize) {
        (self.st.rng.mt.to_vec(), self.st.rng.index)
    }

    fn set_rng_state(&mut self, words: Vec<u32>, index: usize) {
        self.st.rng = Mt19937::from_state(&words, index);
    }

    #[getter]
    fn iteration(&self) -> u64 {
        self.st.iteration
    }

    #[getter]
    fn revision(&self) -> u64 {
        self.st.revision
    }

    #[getter]
    fn node_count(&self) -> usize {
        self.st.nodes.len()
    }

    #[getter]
    fn last_values(&self) -> Vec<f64> {
        self.st.last_values.clone()
    }

    /// Publications since the last call: (parent index, first native child
    /// id, [(action, fen, placement, turn, rights, key_ep, obs_white,
    /// obs_black, value, actor or -1 for terminal, info0, info1)]).
    #[allow(clippy::type_complexity)]
    fn take_log(&mut self) -> PyResult<Vec<LogEntry>> {
        if !self.st.keep_log {
            return Err(PyRuntimeError::new_err("publication log is off (set_keep_log(False))"));
        }
        let start = self.st.log_cursor;
        self.st.log_cursor = self.st.log.len();
        Ok(self.st.log[start..].iter().map(log_entry).collect())
    }

    fn frontier_values(&self) -> PyResult<Vec<f64>> {
        let eng = self.engine.as_ref().ok_or_else(|| PyValueError::new_err("attach an engine first"))?;
        Ok(self.st.frontier_values(eng))
    }

    /// Frontier values with the engine passed explicitly (after a search).
    fn frontier_values_with(&self, engine: &Bound<'_, EqEngine>) -> Vec<f64> {
        self.st.frontier_values(&engine.borrow())
    }

    /// Current policy at one engine infoset with n actions.
    fn strategy_with(&self, engine: &Bound<'_, EqEngine>, infoset: u32, n: usize) -> Vec<f64> {
        engine.borrow().strategy_n(infoset, n)
    }

    /// (max depth, mean depth) of leaves/terminals below the frontier roots,
    /// and the number of acting infosets.
    fn tree_stats(&self) -> (usize, f64, usize) {
        let (mut max, mut sum, mut count) = (0usize, 0usize, 0usize);
        let mut stack: Vec<(u32, usize)> = self.st.frontier.iter().map(|&h| (h, 0)).collect();
        while let Some((h, d)) = stack.pop() {
            let n = &self.st.nodes[h as usize];
            if n.children.is_empty() {
                max = max.max(d);
                sum += d;
                count += 1;
            }
            stack.extend(n.children.iter().map(|&c| (c, d + 1)));
        }
        (max, if count > 0 { sum as f64 / count as f64 } else { 0.0 }, self.st.labels.len())
    }

    /// Estimated heap bytes by category (diagnostics for the node-size work).
    /// Each allocation is charged its capacity plus 16 bytes of allocator overhead.
    fn memory_report(&self, engine: &Bound<'_, EqEngine>) -> Vec<(String, usize)> {
        use std::mem::size_of;
        fn s(x: &String) -> usize { if x.capacity() > 0 { x.capacity() + 16 } else { 0 } }
        fn v<T>(x: &Vec<T>) -> usize { if x.capacity() > 0 { x.capacity() * size_of::<T>() + 16 } else { 0 } }
        let st = &self.st;
        let mut out: Vec<(String, usize)> = Vec::new();
        out.push(("tree.nodes".into(), v(&st.nodes)));
        out.push(("tree.node_vecs".into(), st.nodes.iter().map(|n| v(&n.children) + v(&n.probs)).sum()));
        let mut seen = std::collections::HashSet::new();
        let (mut pay, mut chain, mut payn) = (0usize, 0usize, 0usize);
        let mut expanded_pay = 0usize;
        for n in &st.nodes {
            if let Some(p) = &n.payload {
                if seen.insert(Arc::as_ptr(p) as usize) {
                    let b = 16 + size_of::<Payload>() + 16 + s(&p.fen);
                    pay += b;
                    payn += 1;
                    if !n.children.is_empty() { expanded_pay += b; }
                    if let Some(c) = &p.chain {
                        if seen.insert(Arc::as_ptr(c) as usize) {
                            chain += 16 + size_of::<Chain>() + 16 + s(&c.key.placement);
                        }
                    }
                }
            }
        }
        out.push(("tree.payloads".into(), pay));
        out.push(("tree.payloads_on_expanded".into(), expanded_pay));
        out.push(("tree.payload_count".into(), payn));
        out.push(("tree.chains".into(), chain));
        let mut log = v(&st.log);
        for e in &st.log {
            log += v(&e.3);
            for c in &e.3 {
                log += s(&c.action) + s(&c.fen) + s(&c.key.placement) + s(&c.obs_white) + s(&c.obs_black)
                    + s(&c.info[0]) + s(&c.info[1]);
            }
        }
        out.push(("tree.log".into(), log));
        let entry = |k: usize, val: usize| (k + val + 1) * 8 / 7; // hashbrown slots incl. control bytes
        out.push(("tree.info_strs".into(), v(&st.info.strs) + st.info.strs.iter().map(s).sum::<usize>()));
        out.push(("tree.info_ids".into(), st.info.by_hash.capacity() * entry(8, 4)
                  + st.info.clash.keys().map(s).sum::<usize>()));
        out.push(("tree.intern".into(), st.intern.capacity() * entry(8, 4)));
        out.push(("tree.added_infosets".into(), v(&st.added_infosets)
                  + st.added_infosets.iter().map(|x| s(&x.1)).sum::<usize>()));
        out.push(("tree.labels".into(), st.labels.capacity() * entry(4, size_of::<Vec<String>>())
                  + st.labels.values().map(|l| v(l) + l.iter().map(s).sum::<usize>()).sum::<usize>()));
        out.push(("tree.stats".into(), st.stats.capacity() * entry(4, size_of::<Stats>())
                  + st.stats.values().map(|x| v(&x.chosen) + v(&x.sum) + v(&x.sum_sq)).sum::<usize>()));
        out.push(("tree.is_new+new_groups".into(), v(&st.is_new) + st.new_groups.values().map(v).sum::<usize>()));
        let sc = &st.scratch;
        out.push(("tree.scratch".into(), v(&sc.contrib) + sc.contrib.iter().map(|c| v(&c.acts) + v(&c.strategy)).sum::<usize>()
                  + v(&sc.touched) + v(&sc.cnodes) + v(&sc.children) + v(&sc.keys) + v(&sc.probs)));
        let eng = engine.borrow();
        out.push(("engine.nodes".into(), v(&eng.nodes)));
        out.push(("engine.node_vecs".into(), eng.nodes.iter().map(|n| v(&n.child_keys) + v(&n.child_nodes)
                  + n.chance.as_ref().map(v).unwrap_or(0)).sum()));
        out.push(("engine.infosets".into(), v(&eng.infosets)));
        out.push(("engine.infoset_actions".into(), eng.infosets.iter().map(|i| if i.actions.capacity() > 0 {
                  i.actions.capacity() * entry(4, size_of::<crate::ActionStats>()) + 16 } else { 0 }).sum()));
        out.push(("count.nodes".into(), st.nodes.len()));
        out.push(("count.engine_nodes".into(), eng.nodes.len()));
        out.push(("count.engine_infosets".into(), eng.infosets.len()));
        out.push(("count.info_strs".into(), st.info.strs.len()));
        out.push(("size.TNode".into(), size_of::<TNode>()));
        out.push(("size.EqNode".into(), size_of::<crate::EqNode>()));
        out.push(("size.EqInfoset".into(), size_of::<crate::EqInfoset>()));
        out.push(("size.ActionStats".into(), size_of::<crate::ActionStats>()));
        out.push(("size.Payload".into(), size_of::<Payload>()));
        out.push(("size.ChildOut".into(), size_of::<ChildOut>()));
        out
    }

    /// Carryover data for the next turn (see TreeState::retain). Errors:
    /// ValueError for incomplete groups (as the Python path).
    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (engine, our_info, k, entries=true))]
    fn retain(&self, engine: &Bound<'_, EqEngine>, our_info: &str, k: usize, entries: bool)
        -> PyResult<(Vec<u32>, Vec<u32>, Vec<(String, Vec<(u32, f64, f64, f64)>, f64, Vec<(String, String, f64, f64)>)>, Vec<(u32, u32, LogEntry)>)> {
        if entries && !self.st.keep_log {
            return Err(PyRuntimeError::new_err("retain(entries=True) needs the publication log"));
        }
        let r = self.st.retain(&engine.borrow(), our_info, k).map_err(PyValueError::new_err)?;
        let entries = if !entries { Vec::new() } else { r.entries.iter().map(|&i| {
            let e = &self.st.log[i];
            (e.0, e.1, log_entry(e))
        }).collect() };
        Ok((r.current, r.active, r.groups, entries))
    }

    /// Records (fen, position keys) of the given nodes, for state keys.
    fn records_of(&self, nodes: Vec<u32>) -> Vec<Option<(String, Vec<(String, bool, u64, Option<u8>)>)>> {
        nodes.into_iter().map(|h| self.st.record_of(h)).collect()
    }

    /// Build the next turn's tree natively: copy the retained subtrees under
    /// the old profile into a fresh engine, then add new singleton roots.
    /// Groups: retained (old frontier indices, chance) then new roots, each
    /// with its alternate and alpha; every node starts New.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    #[pyo3(signature = (old_engine, new_engine, retained_groups, new_roots, perspective, max_nodes, rng_words, rng_index))]
    fn next_turn(&self, old_engine: &Bound<'_, EqEngine>, new_engine: &Bound<'_, EqEngine>,
                 retained_groups: Vec<(String, Vec<(u32, f64)>, f64, f64)>,
                 new_roots: Vec<(String, Vec<(String, bool, u64, Option<u8>)>, Vec<(String, String)>, Vec<(String, String)>, f64, String, String, f64, f64)>,
                 perspective: bool, max_nodes: usize, rng_words: Vec<u32>, rng_index: usize) -> PyResult<ObscuroTree> {
        let oe = old_engine.borrow();
        let mut ne = new_engine.borrow_mut();
        let mut st = TreeState::blank(perspective, max_nodes, Mt19937::from_state(&rng_words, rng_index));
        let mut cx = CopyCx::default();
        let mut groups = Vec::new();
        for (info, chance, alternate, alpha) in retained_groups {
            let mut rows = Vec::new();
            for (h, p) in chance {
                if h as usize >= self.st.nodes.len() {
                    return Err(PyValueError::new_err("retained index outside tree"));
                }
                let (idx, _) = st.copy_from(&self.st, &oe, &mut ne, h, NONE, 0, &mut cx)?;
                rows.push((idx, p));
            }
            groups.push(Group { key: info, chance: rows, alternate, alpha });
        }
        for (fen, positions, e0, e1, value, i0, i1, alternate, alpha) in new_roots {
            let mut chain: Option<Arc<Chain>> = None;
            for (placement, turn, rights, ep) in positions {
                chain = Some(Arc::new(Chain { key: PosKey { placement, turn, rights, ep }, prev: chain }));
            }
            let info = [st.info_id(&i0), st.info_id(&i1)];
            let iset = st.intern(0, &i0);
            let native = ne.add_node(true, false, value, 0.0, iset);
            let idx = st.nodes.len() as u32;
            st.nodes.push(TNode { native, parent: NONE, slot: 0, role: LEAF, actor: 0, iset, children: Vec::new(),
                probs: Vec::new(), info,
                payload: Some(Arc::new(Payload { fen, chain, private: [Priv::from_events(&e0), Priv::from_events(&e1)] })) });
            st.is_new.push(false);
            groups.push(Group { key: i1, chance: vec![(idx, 1.0)], alternate, alpha });
        }
        for g in &groups {
            let probs: Vec<f64> = g.chance.iter().map(|(_, p)| *p).collect();
            let natives: Vec<u32> = g.chance.iter().map(|(h, _)| st.nodes[*h as usize].native).collect();
            st.roots.push(ne.add_chance_node(probs, natives)?);
            st.frontier.extend(g.chance.iter().map(|(h, _)| *h));
        }
        let n = groups.len();
        st.rms = RootRms { r: vec![[0.0; 2]; n], last: vec![[0.0; 2]; n], mm_r: vec![0.0; n], mm_last: vec![0.0; n] };
        st.root_stats = Stats::new(n);
        st.groups = groups;
        for h in 0..st.nodes.len() as u32 {
            st.add_new(h);
        }
        st.added_infosets.clear();
        Ok(ObscuroTree { st, engine: None })
    }

    /// If no expanded decision has our infoset, expand (as initialization) the
    /// first current boundary leaf. Returns whether an expansion happened.
    fn expand_initial(&mut self, engine: &Bound<'_, EqEngine>, our_info: &str,
                      evaluator: &Bound<'_, ObscuroSfEvaluator>) -> PyResult<bool> {
        let Some(our) = self.st.info.get(our_info) else {
            return Err(PyValueError::new_err("our infoset is not in the tree"));
        };
        if self.st.nodes.iter().any(|n| n.info[0] == our && n.role == US) {
            return Ok(false);
        }
        let h = (0..self.st.nodes.len() as u32).find(|&h| {
            let n = &self.st.nodes[h as usize];
            n.info[0] == our && n.role == LEAF && n.actor == 0
        }).ok_or_else(|| PyValueError::new_err("no current boundary to initialize"))?;
        let payload = self.st.payload_of(h).map_err(PyValueError::new_err)?.ok_or_else(|| PyValueError::new_err("no record"))?;
        let kids = {
            let mut ev = evaluator.borrow_mut();
            let e = ev.inner.as_mut().ok_or_else(|| PyValueError::new_err("closed evaluator"))?;
            expand(&payload, self.st.perspective, e).map_err(PyRuntimeError::new_err)?
        };
        let mut eng = take_engine(engine);
        let r = self.st.publish_as(&mut eng, h, kids, true, Some(payload));
        put_engine(engine, eng);
        match r.map_err(PyValueError::new_err)? {
            Published::Done => Ok(true),
            _ => Err(PyValueError::new_err("initial expansion exceeds the node limit")),
        }
    }

    /// Everything the native decision needs: our root labels and current
    /// probabilities, Resolve enter probabilities, Maxmargin policy, and the
    /// previous-search expectation conditional on entry.
    #[allow(clippy::type_complexity)]
    fn decision_data(&self, engine: &Bound<'_, EqEngine>, our_info: &str)
        -> PyResult<(Vec<String>, Vec<f64>, Vec<f64>, Vec<f64>, f64)> {
        let eng = engine.borrow();
        let iset = self.st.interned(0, our_info)
            .ok_or_else(|| PyValueError::new_err("our infoset is not in the tree"))?;
        let labels = self.st.labels.get(&iset).cloned()
            .ok_or_else(|| PyValueError::new_err("our infoset is not expanded"))?;
        let probs = eng.strategy_n(iset, labels.len());
        let values = self.st.frontier_values(&eng);
        let at: FxHashMap<u32, f64> = self.st.frontier.iter().copied().zip(values).collect();
        let (mut num, mut den) = (0.0, 0.0);
        if self.st.plain {
            for (h, w) in self.st.frontier.iter().zip(&self.st.plain_weights) {
                num += w * at[h];
                den += w;
            }
        } else {
            for (g, q) in self.st.groups.iter().zip(self.st.root_weights()) {
                for (h, p) in &g.chance {
                    num += p * q * at[h];
                    den += p * q;
                }
            }
        }
        if den <= 0.0 {
            return Err(PyValueError::new_err("Previous-search expectation needs positive continuation entry mass"));
        }
        let (enters, mm) = if self.st.plain { (Vec::new(), Vec::new()) } else { (self.st.rms.enter(), self.st.rms.maxmargin()) };
        Ok((labels, probs, enters, mm, num / den))
    }

    /// (engine infoset, action labels) of our infoset, if it is expanded.
    fn root_key(&self, our_info: &str) -> Option<(u32, Vec<String>)> {
        let iset = self.st.interned(0, our_info)?;
        Some((iset, self.st.labels.get(&iset)?.clone()))
    }

    /// Use the dense-scratch trusted pass (default) or the engine's own.
    fn set_fast_pass(&mut self, on: bool) {
        self.st.fast_pass = on;
    }

    /// Free the solver pass buffers (rebuilt on the next pass if needed):
    /// about 100 B per node that would otherwise stay resident between
    /// searches and during the carryover copy.
    fn release_buffers(&mut self) {
        self.st.scratch = PassScratch::default();
        self.st.dirty = Vec::new();
    }

    /// Record publications for take_log / retain(entries=True) (default on).
    /// Turning it off drops the log recorded so far.
    fn set_keep_log(&mut self, on: bool) {
        self.st.keep_log = on;
        if !on {
            self.st.log = Vec::new();
            self.st.log_cursor = 0;
            self.st.added_infosets = Vec::new();
        }
    }

    #[getter]
    fn keep_log(&self) -> bool {
        self.st.keep_log
    }

    /// Debug: per root group, (alternate, alpha, [(fen or "", chance, root value,
    /// [(our action, value after it)])]) under the engine's current profile.
    #[allow(clippy::type_complexity)]
    fn root_debug(&self, engine: &Bound<'_, EqEngine>) -> Vec<(f64, f64, Vec<(String, f64, f64, Vec<(String, f64)>)>)> {
        let eng = engine.borrow();
        let st = &self.st;
        let mut memo: FxHashMap<u32, f64> = FxHashMap::default();
        fn val(st: &TreeState, eng: &EqEngine, h: u32, memo: &mut FxHashMap<u32, f64>) -> f64 {
            if let Some(v) = memo.get(&h) { return *v; }
            let node = &st.nodes[h as usize];
            let v = if node.children.is_empty() {
                eng.nodes[node.native as usize].leaf_value
            } else {
                let w = if node.role == CHANCE { node.probs.clone() } else { eng.strategy_n(node.iset, node.children.len()) };
                w.iter().zip(&node.children).map(|(p, &c)| p * val(st, eng, c, memo)).sum()
            };
            memo.insert(h, v);
            v
        }
        st.groups.iter().map(|g| {
            let rows = g.chance.iter().map(|&(h, p)| {
                let node = &st.nodes[h as usize];
                let fen = st.record_of(h).map(|r| r.0).unwrap_or_default();
                let labels = st.labels.get(&node.iset).cloned().unwrap_or_default();
                let acts = if node.role == US {
                    node.children.iter().enumerate().map(|(i, &c)| (labels.get(i).cloned().unwrap_or_default(), val(st, &eng, c, &mut memo))).collect()
                } else { Vec::new() };
                (fen, p, val(st, &eng, h, &mut memo), acts)
            }).collect();
            (g.alternate, g.alpha, rows)
        }).collect()
    }

    fn group_keys(&self) -> Vec<String> {
        self.st.groups.iter().map(|g| g.key.clone()).collect()
    }

    #[getter]
    fn plain(&self) -> bool {
        self.st.plain
    }

    fn take_infosets(&mut self) -> Vec<(u8, String, u32)> {
        std::mem::take(&mut self.st.added_infosets)
    }

    fn take_timed(&mut self) -> Vec<(f64, Vec<u32>)> {
        std::mem::take(&mut self.st.timed)
    }

    /// Run the concurrent search: the caller's thread is the solver (GIL
    /// released), two threads expand with the given evaluators. Times are
    /// seconds since the decision started; `elapsed0` is the time already
    /// spent when this is called. Returns a status dict.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (engine, evaluators, elapsed0, expand_until, deadline, budget, max_iterations, max_attempts, root=None, target=0))]
    fn search<'py>(&mut self, py: Python<'py>, engine: &Bound<'py, EqEngine>,
                   evaluators: Vec<Bound<'py, ObscuroSfEvaluator>>, elapsed0: f64, expand_until: f64,
                   deadline: f64, budget: f64, max_iterations: u64, max_attempts: u64,
                   root: Option<(u32, usize)>, target: usize) -> PyResult<Bound<'py, PyDict>> {
        if evaluators.is_empty() {
            return Err(PyValueError::new_err("at least one evaluator required"));
        }
        let mut evals = Vec::new();
        for e in &evaluators {
            let inner = e.borrow_mut().inner.take();
            match inner {
                Some(x) => evals.push(x),
                None => {
                    // Return the ones already taken before failing.
                    for (ev, x) in evaluators.iter().zip(evals) {
                        ev.borrow_mut().inner = Some(x);
                    }
                    return Err(PyValueError::new_err("closed evaluator"));
                }
            }
        }
        let sf_before: f64 = evals.iter().map(|e| e.sf_seconds).sum();
        let mut eng = take_engine(engine);
        // Size the node arrays for the cap once: letting a Vec double past it
        // would leave up to half of a 1M+ element array unused.
        let mut tree_of = vec![NONE; eng.nodes.len()];
        let mut flags = vec![false; eng.nodes.len()];
        for (h, n) in self.st.nodes.iter().enumerate() {
            if let Some(t) = tree_of.get_mut(n.native as usize) {
                *t = h as u32;
                flags[n.native as usize] = self.st.is_new[h];
            }
        }
        self.st.native_index = Some((tree_of, flags));
        let room = self.st.max_nodes.saturating_sub(self.st.nodes.len());
        self.st.nodes.reserve_exact(room);
        self.st.is_new.reserve_exact(room);
        eng.nodes.reserve_exact((self.st.max_nodes + 4096).saturating_sub(eng.nodes.len()));
        let params = SearchParams { elapsed0, expand_until, deadline, budget, max_iterations, max_attempts, root, target };
        let st = &mut self.st;
        let perspective = st.perspective;
        let (result, evals) = py.detach(|| {
            let (task_tx, task_rx) = mpsc::channel::<Task>();
            let (res_tx, res_rx) = mpsc::channel::<TaskResult>();
            let task_rx = Arc::new(Mutex::new(task_rx));
            let stop = Arc::new(AtomicBool::new(false));
            let mut handles = Vec::new();
            let mut spare = Vec::new();
            let start_threads = elapsed0 < expand_until;
            let n_workers = evals.len().max(1);
            for (i, ev) in evals.into_iter().enumerate() {
                if !start_threads {
                    spare.push(ev);
                    continue;
                }
                let (rx, tx, stop) = (task_rx.clone(), res_tx.clone(), stop.clone());
                handles.push(std::thread::Builder::new().name(format!("obscuro-native-expander-{i}"))
                    .spawn(move || expander_loop(rx, tx, stop, ev, perspective)).expect("spawn expander"));
            }
            drop(res_tx);
            let mut lp = Loop {
                st,
                eng: &mut eng,
                p: &params,
                t0: FastInstant::now(),
                tasks: Some(task_tx),
                results: res_rx,
                stop,
                handles,
                evals: spare,
                inflight: HashSet::new(),
                pending: Vec::new(),
                player: 0,
                ema_expand: 0.0,
                last_step: 0.0,
                workers: n_workers,
                weights: Vec::new(),
            };
            lp.weights = lp.st.root_weights();
            let r = lp.run();
            if !lp.handles.is_empty() {
                lp.stop_and_join();
            }
            let evals = std::mem::take(&mut lp.evals);
            (r, evals)
        });
        put_engine(engine, eng);
        self.st.native_index = None;
        let sf_seconds = evals.iter().map(|e| e.sf_seconds).sum::<f64>() - sf_before;
        for (ev, x) in evaluators.iter().zip(evals) {
            ev.borrow_mut().inner = Some(x);
        }
        result?;
        let s = &self.st.status;
        let d = PyDict::new(py);
        d.set_item("worker_count", evaluators.len())?;
        d.set_item("publications", s.publications)?;
        d.set_item("attempts", s.attempts)?;
        d.set_item("duplicates", s.duplicates)?;
        d.set_item("select_none", s.select_none)?;
        d.set_item("cond_missing", s.cond_missing)?;
        d.set_item("evaluations", s.evaluations)?;
        d.set_item("inflight", 0)?;
        d.set_item("max_inflight", s.max_inflight)?;
        d.set_item("errors", s.errors.clone())?;
        d.set_item("node_limit", s.node_limit)?;
        d.set_item("late_publications", s.late_publications)?;
        d.set_item("deadline_overrun_seconds", s.deadline_overrun_seconds)?;
        d.set_item("expand_seconds", s.expand_seconds)?;
        d.set_item("sf_seconds", sf_seconds)?;
        d.set_item("fast_clock", crate::fastclock::is_fast())?;
        d.set_item("publish_seconds", s.publish_seconds)?;
        d.set_item("select_seconds", s.select_seconds)?;
        d.set_item("step_seconds", s.step_seconds)?;
        d.set_item("mark_seconds", s.mark_seconds)?;
        d.set_item("checked_seconds", s.checked_seconds)?;
        d.set_item("fast_seconds", s.fast_seconds)?;
        d.set_item("zero_root_seconds", self.st.scratch_zero_seconds())?;
        d.set_item("pass_visits", self.st.scratch.visits)?;
        d.set_item("iterations", self.st.iteration)?;
        d.set_item("stopped", true)?;
        Ok(d)
    }
}

/// Expand one record outside a tree (tests): children in UCI order as
/// (action, fen, placement, turn, rights, key_ep, obs_white, obs_black,
/// value, actor or -1 if terminal, info0, info1).
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn obscuro_expand_record(fen: String, positions: Vec<(String, bool, u64, Option<u8>)>,
                             events0: Vec<(String, String)>, events1: Vec<(String, String)>,
                             perspective: bool, evaluator: &Bound<'_, ObscuroSfEvaluator>)
    -> PyResult<Vec<(String, String, String, bool, u64, Option<u8>, String, String, f64, i8, String, String)>> {
    let mut chain: Option<Arc<Chain>> = None;
    for (placement, turn, rights, ep) in positions {
        chain = Some(Arc::new(Chain { key: PosKey { placement, turn, rights, ep }, prev: chain }));
    }
    let payload = Payload { fen, chain, private: [Priv::from_events(&events0), Priv::from_events(&events1)] };
    let mut ev = evaluator.borrow_mut();
    let e = ev.inner.as_mut().ok_or_else(|| PyValueError::new_err("closed evaluator"))?;
    let kids = expand(&payload, perspective, e).map_err(PyRuntimeError::new_err)?;
    Ok(kids.into_iter().map(|c| {
        let [i0, i1] = c.info;
        (c.action, c.fen, c.key.placement, c.key.turn, c.key.rights, c.key.ep, c.obs_white, c.obs_black,
         c.value, if c.terminal { -1 } else { c.actor as i8 }, i0, i1)
    }).collect())
}
