//! Exact course-state belief for the integrated Obscuro reproduction (K1.1).
//!
//! Native port of `analysis/obscuro_state_belief.py::ExactStateBelief.advance`.
//! It reproduces the course referee (`referee.py`) and python-chess semantics
//! exactly, because the Python search keys, orders and samples states by their
//! FEN text and repetition positions:
//!
//! * moves: python-chess pseudo-legal moves, with `FowBoard` castling (no
//!   check tests), as `fow_moves`;
//! * push: python-chess `Board.push` (ep square set after EVERY double push,
//!   castling rights masked by touched squares and king moves, then cleaned);
//! * FEN: `board.fen(en_passant='fen')` including python-chess's castling
//!   string (file letters when another rook shares the side);
//! * observation, `position_key`, `outcome`: as in `referee.py`;
//! * state key and projected repetition positions: `course_state_key` and
//!   `relevant_positions`; the representative of a key is the smallest
//!   history string, and states are ordered by the Python key tuple.
//!
//! Misty's `apply_move_to_setup` is not reused: it sets the ep square only
//! when a capture is possible (XFEN), which changes the FEN text.
//! Equivalence is established by differential tests against the Python
//! reference (`analysis/test_obscuro_native_belief.py`).
//!
//! Opponent-model weights: every state carries a log weight (0 = uniform) and
//! a ring of hashes of the opponent's last decisions (view, move). On an
//! opponent move, `advance` can take per-state move log-probabilities from an
//! opponent model (`opponent_queries` groups states whose opponent saw the
//! same recent history, so the model runs once per group); a child's log
//! weight is its parent's plus log π(move), and states merged into one key add
//! their weights. Without scores, weights are carried unchanged.

use std::sync::{Arc, RwLock};

use pyo3::prelude::*;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHasher};
use shakmaty::{attacks, Bitboard, Board, Color, Piece, Role, Square};

const RANK_1: u64 = 0xff;
const RANK_8: u64 = 0xff << 56;
const A1: u32 = 0;
const C1: u32 = 2;
const E1: u32 = 4;
const G1: u32 = 6;
const H1: u32 = 7;
const A8: u32 = 56;
const C8: u32 = 58;
const E8: u32 = 60;
const G8: u32 = 62;
const H8: u32 = 63;

#[inline]
fn sq(i: u32) -> Square {
    Square::new(i)
}

#[inline]
fn bit(i: u32) -> u64 {
    1u64 << i
}

#[inline]
fn color(white: bool) -> Color {
    if white { Color::White } else { Color::Black }
}

/// A position exactly as python-chess holds it after `FowBoard(fen)`.
#[derive(Clone)]
struct Pos {
    board: Board,
    white: bool,
    rights: u64, // clean castling rights (rook squares)
    ep: Option<u32>,
    half: u32,
    full: u32,
}

/// A FoW pseudo-legal move; `to` is the king target for castling (e1g1).
#[derive(Clone, Copy, PartialEq, Eq)]
struct Mv {
    from: u32,
    to: u32,
    promo: Option<Role>,
}

fn square_name(i: u32) -> String {
    format!("{}{}", (b'a' + (i % 8) as u8) as char, i / 8 + 1)
}

fn uci(m: Mv) -> String {
    let mut s = square_name(m.from) + &square_name(m.to);
    if let Some(r) = m.promo {
        s.push(r.char());
    }
    s
}

fn parse_uci(s: &str) -> Option<Mv> {
    let b = s.as_bytes();
    if b.len() != 4 && b.len() != 5 {
        return None;
    }
    let sqr = |f: u8, r: u8| -> Option<u32> {
        if (b'a'..=b'h').contains(&f) && (b'1'..=b'8').contains(&r) {
            Some((f - b'a') as u32 + 8 * (r - b'1') as u32)
        } else {
            None
        }
    };
    let promo = if b.len() == 5 {
        Some(match b[4] {
            b'q' => Role::Queen,
            b'r' => Role::Rook,
            b'b' => Role::Bishop,
            b'n' => Role::Knight,
            _ => return None,
        })
    } else {
        None
    };
    Some(Mv { from: sqr(b[0], b[1])?, to: sqr(b[2], b[3])?, promo })
}

impl Pos {
    fn start() -> Pos {
        Pos { board: Board::new(), white: true, rights: bit(A1) | bit(H1) | bit(A8) | bit(H8),
              ep: None, half: 0, full: 1 }
    }

    #[inline]
    fn occ(&self, white: bool) -> u64 {
        self.board.by_color(color(white)).0
    }

    #[inline]
    fn piece(&self, i: u32) -> Option<Piece> {
        self.board.piece_at(sq(i))
    }

    fn is_piece(&self, i: u32, white: bool, role: Role) -> bool {
        self.piece(i) == Some(Piece { color: color(white), role })
    }

    /// python-chess `clean_castling_rights` for standard chess.
    fn clean_rights(&self, raw: u64) -> u64 {
        let castling = raw & self.board.rooks().0;
        let mut w = castling & RANK_1 & self.occ(true) & (bit(A1) | bit(H1));
        let mut b = castling & RANK_8 & self.occ(false) & (bit(A8) | bit(H8));
        if self.board.kings().0 & self.occ(true) & bit(E1) == 0 {
            w = 0;
        }
        if self.board.kings().0 & self.occ(false) & bit(E8) == 0 {
            b = 0;
        }
        w | b
    }

    fn attacked_by(&self, white: bool, target: u32) -> bool {
        let t = sq(target);
        let occ = self.board.occupied();
        let by = self.board.by_color(color(white));
        let b = &self.board;
        (attacks::pawn_attacks(color(!white), t) & b.pawns() & by).any()
            || (attacks::knight_attacks(t) & b.knights() & by).any()
            || (attacks::king_attacks(t) & b.kings() & by).any()
            || (attacks::bishop_attacks(t, occ) & b.bishops_and_queens() & by).any()
            || (attacks::rook_attacks(t, occ) & b.rooks_and_queens() & by).any()
    }

    /// Squares that python-chess `generate_pseudo_legal_ep` yields from.
    fn ep_capturers(&self) -> u64 {
        let Some(ep) = self.ep else { return 0 };
        if self.board.occupied().0 & bit(ep) != 0 {
            return 0;
        }
        let rank = if self.white { 0xffu64 << 32 } else { 0xffu64 << 24 };
        (attacks::pawn_attacks(color(!self.white), sq(ep)).0)
            & self.board.pawns().0 & self.occ(self.white) & rank
    }

    /// `referee.fow_moves`: python-chess pseudo-legal moves with FowBoard castling.
    fn fow_moves(&self) -> Vec<Mv> {
        let us = self.white;
        let own = self.occ(us);
        let their = self.occ(!us);
        let occ = self.board.occupied();
        let mut out = Vec::with_capacity(48);
        let push_pawn = |out: &mut Vec<Mv>, from: u32, to: u32| {
            let last = if us { to >= 56 } else { to < 8 };
            if last {
                for r in [Role::Queen, Role::Rook, Role::Bishop, Role::Knight] {
                    out.push(Mv { from, to, promo: Some(r) });
                }
            } else {
                out.push(Mv { from, to, promo: None });
            }
        };
        for from in Bitboard(own & !self.board.pawns().0) {
            let targets = self.board.attacks_from(from).0 & !own;
            for to in Bitboard(targets) {
                out.push(Mv { from: from as u32, to: to as u32, promo: None });
            }
        }
        // FowBoard.generate_castling_moves: no attack or check tests.
        let rank = if us { 0 } else { 7 };
        let king = 8 * rank + 4;
        if self.is_piece(king, us, Role::King) {
            for (rook_file, target_file, empty) in [(7u32, 6u32, &[5u32, 6][..]), (0, 2, &[1, 2, 3][..])] {
                let rook = 8 * rank + rook_file;
                if self.rights & bit(rook) == 0 || !self.is_piece(rook, us, Role::Rook) {
                    continue;
                }
                if empty.iter().any(|f| occ.0 & bit(8 * rank + f) != 0) {
                    continue;
                }
                out.push(Mv { from: king, to: 8 * rank + target_file, promo: None });
            }
        }
        for from in self.board.pawns() & Bitboard(own) {
            let f = from as u32;
            for to in attacks::pawn_attacks(color(us), from) & Bitboard(their) {
                push_pawn(&mut out, f, to as u32);
            }
            let single = if us { f + 8 } else { f.wrapping_sub(8) };
            if single < 64 && occ.0 & bit(single) == 0 {
                push_pawn(&mut out, f, single);
                let start = if us { f / 8 == 1 } else { f / 8 == 6 };
                let double = if us { f + 16 } else { f.wrapping_sub(16) };
                if start && occ.0 & bit(double) == 0 {
                    out.push(Mv { from: f, to: double, promo: None });
                }
            }
        }
        if let Some(ep) = self.ep {
            for from in Bitboard(self.ep_capturers()) {
                out.push(Mv { from: from as u32, to: ep, promo: None });
            }
        }
        out
    }

    /// python-chess `Board.push`, followed by the FEN round trip (clean rights).
    fn push(&self, m: Mv) -> Pos {
        let mut n = self.clone();
        let us = self.white;
        let (from, mut to) = (m.from, m.to);
        // _to_chess960: e1g1 -> e1h1, e1c1 -> e1a1 (and e8), when a king is there.
        let kings = self.board.kings().0;
        if from == E1 && kings & bit(E1) != 0 {
            if to == G1 && self.board.rooks().0 & bit(G1) == 0 { to = H1 }
            else if to == C1 && self.board.rooks().0 & bit(C1) == 0 { to = A1 }
        } else if from == E8 && kings & bit(E8) != 0 {
            if to == G8 && self.board.rooks().0 & bit(G8) == 0 { to = H8 }
            else if to == C8 && self.board.rooks().0 & bit(C8) == 0 { to = A8 }
        }
        let ep_before = self.ep;
        n.ep = None;
        n.half += 1;
        if !us {
            n.full += 1;
        }
        let touched = bit(from) ^ bit(to);
        if touched & self.board.pawns().0 != 0 || touched & self.occ(!us) != 0 {
            n.half = 0;
        }
        let moving = n.board.remove_piece_at(sq(from)).expect("push from an empty square").role;
        let captured = n.board.role_at(sq(to));
        let mut raw = self.rights & !bit(to) & !bit(from);
        if moving == Role::King {
            raw &= if us { !RANK_1 } else { !RANK_8 };
        } else if captured == Some(Role::King) {
            if us && to / 8 == 7 { raw &= !RANK_8 } else if !us && to / 8 == 0 { raw &= !RANK_1 }
        }
        let mut placed = moving;
        if moving == Role::Pawn {
            let diff = to as i32 - from as i32;
            if diff == 16 && from / 8 == 1 {
                n.ep = Some(from + 8);
            } else if diff == -16 && from / 8 == 6 {
                n.ep = Some(from - 8);
            } else if Some(to) == ep_before && (diff.abs() == 7 || diff.abs() == 9) && captured.is_none() {
                let victim = if us { to - 8 } else { to + 8 };
                n.board.discard_piece_at(sq(victim));
            }
        }
        if let Some(p) = m.promo {
            placed = p;
        }
        if placed == Role::King && n.occ(us) & bit(to) != 0 {
            // Castling, encoded king-takes-own-rook.
            let a_side = to % 8 < from % 8;
            n.board.discard_piece_at(sq(to));
            let rank = from / 8 * 8;
            let (k, r) = if a_side { (rank + 2, rank + 3) } else { (rank + 6, rank + 5) };
            n.board.set_piece_at(sq(k), Piece { color: color(us), role: Role::King });
            n.board.set_piece_at(sq(r), Piece { color: color(us), role: Role::Rook });
        } else {
            n.board.set_piece_at(sq(to), Piece { color: color(us), role: placed });
        }
        n.white = !us;
        n.rights = n.clean_rights(raw);
        n
    }

    fn board_fen(&self) -> String {
        let mut s = String::with_capacity(72);
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                match self.piece(8 * rank + file) {
                    Some(p) => {
                        if empty > 0 {
                            s.push((b'0' + empty) as char);
                            empty = 0;
                        }
                        s.push(p.char());
                    }
                    None => empty += 1,
                }
            }
            if empty > 0 {
                s.push((b'0' + empty) as char);
            }
            if rank > 0 {
                s.push('/');
            }
        }
        s
    }

    /// python-chess `castling_xfen` for standard chess.
    fn castling_fen(&self) -> String {
        let mut s = String::new();
        for white in [true, false] {
            let Some(king) = self.board.king_of(color(white)) else { continue };
            let king_file = king as u32 % 8;
            let backrank = if white { RANK_1 } else { RANK_8 };
            let mut rooks: Vec<u32> = Bitboard(self.rights & backrank).into_iter().map(|q| q as u32).collect();
            rooks.reverse(); // scan_reversed
            for rook in rooks {
                let a_side = rook % 8 < king_file;
                let others = self.occ(white) & self.board.rooks().0 & backrank & !bit(rook);
                let ch = if Bitboard(others).into_iter().any(|o| ((o as u32 % 8) < rook % 8) == a_side) {
                    (b'a' + (rook % 8) as u8) as char
                } else if a_side { 'q' } else { 'k' };
                s.push(if white { ch.to_ascii_uppercase() } else { ch });
            }
        }
        if s.is_empty() { "-".to_string() } else { s }
    }

    /// `board.fen(en_passant='fen')`.
    fn fen(&self) -> String {
        format!("{} {} {} {} {} {}", self.board_fen(), if self.white { "w" } else { "b" },
                self.castling_fen(), self.ep.map_or("-".to_string(), square_name), self.half, self.full)
    }

    /// `referee.position_key`.
    fn key(&self) -> PosKey {
        PosKey { board_fen: self.board_fen(), white: self.white, rights: self.rights,
                 ep: if self.ep_capturers() != 0 { self.ep } else { None } }
    }

    /// `referee.observation(board, side)`.
    fn observation(&self, side: bool) -> String {
        let mut view = self.clone();
        view.white = side;
        if side != self.white {
            view.ep = None;
        }
        let mut visible = view.occ(side);
        for m in view.fow_moves() {
            visible |= bit(m.to);
            let pawn = view.board.pawns().0 & bit(m.from) != 0;
            let diag = (m.to as i32 - m.from as i32).abs();
            if view.ep == Some(m.to) && pawn && (diag == 7 || diag == 9) && view.board.occupied().0 & bit(m.to) == 0 {
                visible |= bit(if side { m.to - 8 } else { m.to + 8 });
            }
        }
        (0..64u32).map(|i| {
            if visible & bit(i) == 0 { '?' } else { self.piece(i).map_or('-', |p| p.char()) }
        }).collect()
    }

    /// `referee.outcome(board, repetitions)` is not None, given the count of
    /// this position's key among the repetition positions.
    fn terminal(&self, key_count: usize) -> bool {
        match self.board.king_of(color(!self.white)) {
            None => return true,
            Some(k) if self.attacked_by(self.white, k as u32) => return true,
            _ => {}
        }
        key_count >= 3 || self.half >= 100 || self.fow_moves().is_empty()
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct PosKey {
    board_fen: String,
    white: bool,
    rights: u64,
    ep: Option<u32>,
}

impl PosKey {
    /// Python `repr` of the position-key tuple.
    fn repr(&self) -> String {
        format!("('{}', {}, {}, {})", self.board_fen, if self.white { "True" } else { "False" },
                self.rights, self.ep.map_or("None".to_string(), |e| e.to_string()))
    }
}

/// Append-only intern table of position keys, shared between beliefs.
#[derive(Default)]
struct PosTable {
    keys: Vec<PosKey>,
    reprs: Vec<String>,
    index: FxHashMap<PosKey, u32>,
}

impl PosTable {
    fn intern(&mut self, k: PosKey) -> u32 {
        if let Some(&i) = self.index.get(&k) {
            return i;
        }
        let i = self.keys.len() as u32;
        self.reprs.push(k.repr());
        self.keys.push(k.clone());
        self.index.insert(k, i);
        i
    }
}

/// A move in 15 bits: from | to << 6 | promo << 12 (0 none, 1..4 = q r b n).
fn encode(m: Mv) -> u16 {
    let p = match m.promo { None => 0, Some(Role::Queen) => 1, Some(Role::Rook) => 2,
                            Some(Role::Bishop) => 3, Some(_) => 4 };
    (m.from | m.to << 6 | p << 12) as u16
}

fn decode(c: u16) -> Mv {
    let c = c as u32;
    let promo = match c >> 12 { 0 => None, 1 => Some(Role::Queen), 2 => Some(Role::Rook),
                                3 => Some(Role::Bishop), _ => Some(Role::Knight) };
    Mv { from: c & 63, to: (c >> 6) & 63, promo }
}

fn history_string(path: &[u16]) -> String {
    let mut s = String::from("start");
    for &c in path {
        s.push('/');
        s.push_str(&uci(decode(c)));
    }
    s
}

/// Order of the history strings "start/m1/m2/..." for equal-length paths:
/// at the first differing move the uci strings decide, a prefix ("e7e8" vs
/// "e7e8q") being smaller since '/' and the string end sort before letters.
fn history_cmp(a: &[u16], b: &[u16]) -> std::cmp::Ordering {
    for (x, y) in a.iter().zip(b) {
        if x != y {
            return uci(decode(*x)).cmp(&uci(decode(*y)));
        }
    }
    a.len().cmp(&b.len())
}

fn splitmix(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn pick(bb: u64, rng: &mut u64) -> Option<u32> {
    let n = bb.count_ones() as u64;
    if n == 0 {
        return None;
    }
    let k = splitmix(rng) % n;
    Bitboard(bb).into_iter().nth(k as usize).map(|s| s as u32)
}

/// Approximate recovery ("particle repair"), used only after the sampled
/// belief has lost every state consistent with the observations: edit
/// `child` so that `view` is exactly its observation. Visible squares take
/// the observed contents; our pieces are never hidden; opponent pieces
/// that the view shows replace same-role hidden ones, and opponent pieces
/// the view contradicts move to random hidden squares (dropped if none fit).
/// The result is consistent with the current observation, not necessarily
/// with the whole history. None if the edit cannot match the view.
fn repaired(child: &Pos, view: &[u8], persp: bool, rng: &mut u64) -> Option<Pos> {
    let opp = !persp;
    let mut n = child.clone();
    let mut hidden = 0u64;
    for (i, &c) in view.iter().enumerate() {
        if c == b'?' {
            hidden |= bit(i as u32);
        }
    }
    let mut displaced: Vec<Role> = Vec::new();
    let mut added: Vec<Role> = Vec::new();
    for (i, &c) in view.iter().enumerate() {
        if c == b'?' {
            continue;
        }
        let i = i as u32;
        let want = if c == b'-' { None } else { Some(Piece::from_char(c as char)?) };
        let have = n.piece(i);
        if have == want {
            continue;
        }
        if let Some(p) = have {
            if p.color == color(opp) {
                displaced.push(p.role);
            }
        }
        n.board.discard_piece_at(sq(i));
        if let Some(p) = want {
            n.board.set_piece_at(sq(i), p);
            if p.color == color(opp) {
                added.push(p.role);
            }
        }
    }
    // Our pieces are always visible; hidden squares our pawns attack are
    // empty (an opponent piece there would be a visible capture target).
    for s in Bitboard(n.occ(persp) & hidden) {
        n.board.discard_piece_at(s);
    }
    let mut pawn_targets = 0u64;
    for s in n.board.pawns() & Bitboard(n.occ(persp)) {
        pawn_targets |= attacks::pawn_attacks(color(persp), s).0;
    }
    for s in Bitboard(n.occ(opp) & hidden & pawn_targets) {
        if let Some(p) = n.board.remove_piece_at(s) {
            displaced.push(p.role);
        }
    }
    for role in added {
        if let Some(k) = displaced.iter().position(|&r| r == role) {
            displaced.swap_remove(k);
        } else if let Some(s) = pick(n.occ(opp) & hidden & n.board.by_role(role).0, rng) {
            n.board.discard_piece_at(sq(s));
        }
    }
    // A hidden push square of our pawn holds an opponent piece (an empty one
    // would be a visible move target); so does a hidden double-push square
    // behind an empty single-push square.
    let mut must = 0u64;
    for s in n.board.pawns() & Bitboard(n.occ(persp)) {
        let f = s as u32;
        let Some(single) = (if persp { f.checked_add(8).filter(|&x| x < 64) } else { f.checked_sub(8) }) else { continue };
        if hidden & bit(single) != 0 {
            must |= bit(single);
        } else if n.board.occupied().0 & bit(single) == 0 && (if persp { f / 8 == 1 } else { f / 8 == 6 }) {
            let double = if persp { f + 16 } else { f - 16 };
            if hidden & bit(double) != 0 {
                must |= bit(double);
            }
        }
    }
    let fits = |role: Role, s: u32| role != Role::Pawn || bit(s) & (RANK_1 | RANK_8) == 0;
    for role in displaced {
        let empty = hidden & !n.board.occupied().0 & !pawn_targets;
        let mut free = empty & must;
        free &= if role == Role::Pawn { !(RANK_1 | RANK_8) } else { !0 };
        if free == 0 {
            free = empty & if role == Role::Pawn { !(RANK_1 | RANK_8) } else { !0 };
        }
        if let Some(s) = pick(free, rng) {
            n.board.set_piece_at(sq(s), Piece { color: color(opp), role });
        }
    }
    for s in Bitboard(must & !n.board.occupied().0) {
        let s = s as u32;
        let movable = Bitboard(n.occ(opp) & hidden & !must & !n.board.kings().0)
            .into_iter().filter(|&f| fits(n.board.role_at(f).unwrap(), s)).fold(0u64, |a, f| a | bit(f as u32));
        let role = match pick(movable, rng) {
            Some(f) => n.board.remove_piece_at(sq(f)).unwrap().role,
            None => if fits(Role::Pawn, s) { Role::Pawn } else { Role::Knight },
        };
        n.board.set_piece_at(sq(s), Piece { color: color(opp), role });
    }
    if (n.board.kings().0 & n.occ(persp)).count_ones() != 1 || (n.board.kings().0 & n.occ(opp)).count_ones() != 1 {
        return None;
    }
    n.rights = n.clean_rights(n.rights);
    if let Some(ep) = n.ep {
        // Keep the ep square only if the double push it records is on the board.
        let (pawn_sq, from_sq) = if n.white { (ep - 8, ep + 8) } else { (ep + 8, ep - 8) };
        let mover = !n.white;
        if n.board.occupied().0 & (bit(ep) | bit(from_sq)) != 0 || !n.is_piece(pawn_sq, mover, Role::Pawn) {
            n.ep = None;
        }
    }
    if n.observation(persp).as_bytes() != view || n.terminal(1) {
        return None;
    }
    Some(n)
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct PosHash {
    board: Board,
    white: bool,
    rights: u64,
    ep: Option<u32>,
    half: u32,
    full: u32,
}

impl Pos {
    /// Bijective with `fen()`: equal iff the FEN strings are equal.
    fn hash_key(&self) -> PosHash {
        PosHash { board: self.board.clone(), white: self.white, rights: self.rights, ep: self.ep,
                  half: self.half, full: self.full }
    }
}

/// Opponent decisions remembered per state for model grouping (window - 1).
const RING: usize = 7;

#[derive(Clone)]
struct CState {
    pos: Pos,
    path: Box<[u16]>,
    rel: Box<[u32]>, // relevant repetition positions, chronological
    fix: Option<Arc<Fix>>, // last repair along the path (None: plain replay)
    logw: f64,       // opponent-model log weight (unnormalised; 0 = uniform)
    ring: [u64; RING], // hashes of the opponent's last decisions, oldest first (0 = none)
}

fn decision_hash(view: &str, code: u16) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = FxHasher::default();
    view.hash(&mut h);
    code.hash(&mut h);
    h.finish() | 1
}

fn shifted(ring: &[u64; RING], h: u64) -> [u64; RING] {
    let mut out = [0u64; RING];
    out[..RING - 1].copy_from_slice(&ring[1..]);
    out[RING - 1] = h;
    out
}

fn logaddexp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// Opponent-model scores for one opponent move: per parent (internal index)
/// a row, per row the legal moves (encoded, sorted) and their log π. Row
/// `UNSCORED`: the parent was not sent to the model; its moves get uniform
/// odds 1 / (number of legal moves).
const UNSCORED: u32 = u32::MAX;

struct Scores {
    rows: Vec<u32>,
    table: Vec<Vec<(u16, f64)>>,
}

impl Scores {
    fn logp(&self, parent: usize, m: Mv, legal_count: usize) -> Option<f64> {
        let r = *self.rows.get(parent)?;
        if r == UNSCORED {
            return Some(-(legal_count as f64).ln());
        }
        let row = &self.table[r as usize];
        let c = encode(m);
        row.binary_search_by(|e| e.0.cmp(&c)).ok().map(|i| row[i].1)
    }
}

/// A repair (see `repair`): after the first `depth` moves of the path the
/// position is `pos`, not the replayed one; `prev` is the repair before it.
struct Fix {
    pos: Pos,
    depth: usize,
    prev: Option<Arc<Fix>>,
}

/// The position after `path` and the opponent's private history along it,
/// as `_advance_history` builds it, honouring repairs.
fn replay(path: &[u16], fix: &Option<Arc<Fix>>, opponent: bool) -> (Pos, Vec<(&'static str, String)>) {
    let (mut pos, mut events, start) = match fix {
        None => {
            let p = Pos::start();
            let ev = vec![("observation", p.observation(opponent))];
            (p, ev, 0)
        }
        Some(f) => {
            let (before, mut ev) = replay(&path[..f.depth - 1], &f.prev, opponent);
            if before.white == opponent {
                ev.push(("own_action", uci(decode(path[f.depth - 1]))));
            }
            ev.push(("observation", f.pos.observation(opponent)));
            (f.pos.clone(), ev, f.depth)
        }
    };
    for &c in &path[start..] {
        let m = decode(c);
        if pos.white == opponent {
            events.push(("own_action", uci(m)));
        }
        pos = pos.push(m);
        events.push(("observation", pos.observation(opponent)));
    }
    (pos, events)
}

/// Canonical multiset of repetition positions: sorted (id, count).
fn multiset(rel: &[u32]) -> Box<[(u32, u32)]> {
    let mut ids = rel.to_vec();
    ids.sort_unstable();
    let mut out: Vec<(u32, u32)> = Vec::new();
    for i in ids {
        match out.last_mut() {
            Some((j, c)) if *j == i => *c += 1,
            _ => out.push((i, 1)),
        }
    }
    out.into_boxed_slice()
}

/// The Python key tuple (fen, sorted (repr(p), n)) used for ordering.
type SortKey = (String, Vec<(String, u32)>);

fn sort_key(s: &CState, t: &PosTable) -> SortKey {
    let mut items: Vec<(String, u32)> =
        multiset(&s.rel).iter().map(|&(i, c)| (t.reprs[i as usize].clone(), c)).collect();
    items.sort();
    (s.pos.fen(), items)
}

struct Candidate {
    pos: Pos,
    path: Box<[u16]>,
    parent_rel: Vec<u32>, // already filtered by the child's castling rights
    key: PosKey,
    fix: Option<Arc<Fix>>,
    logw: f64,
    ring: [u64; RING],
}

enum Step {
    Ok(Vec<CState>),
    Limit,
    Empty,
}

/// Exact feasible course states (see module docs). Immutable: `advance`
/// returns a new belief and leaves this one valid. States are kept unordered;
/// the Python key order is computed on first use (sampling, records, lookup).
#[pyclass(module = "fow_rust")]
pub struct CourseStateBelief {
    perspective: bool,
    max_states: usize,
    turn_white: bool,
    states: Vec<CState>,
    table: Arc<RwLock<PosTable>>,
    order: std::sync::OnceLock<Vec<u32>>,
}

impl CourseStateBelief {
    fn order(&self) -> &[u32] {
        self.order.get_or_init(|| {
            let t = self.table.read().unwrap();
            let mut keyed: Vec<(SortKey, u32)> = self.states.par_iter().enumerate()
                .map(|(i, s)| (sort_key(s, &t), i as u32)).collect();
            keyed.par_sort_unstable_by(|a, b| a.0.cmp(&b.0));
            keyed.into_iter().map(|(_, i)| i).collect()
        })
    }

    fn step(&self, view: Option<&str>, own_action: Option<&str>, scores: Option<&Scores>) -> PyResult<Step> {
        let own = self.turn_white == self.perspective;
        if own != own_action.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Own action is required exactly on our move transition"));
        }
        let own_mv = match own_action {
            Some(a) => match parse_uci(a) {
                Some(m) if uci(m) == a => Some(m),
                _ => return Err(pyo3::exceptions::PyValueError::new_err("Canonical UCI own action required")),
            },
            None => None,
        };
        let persp = self.perspective;
        if let Some(sc) = scores {
            if own_mv.is_some() || sc.rows.len() != self.states.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Opponent scores need the opponent to move and one row per state"));
            }
        }
        let mut merged: FxHashMap<(PosHash, Box<[(u32, u32)]>), CState> = FxHashMap::default();
        for (ci, chunk) in self.states.chunks(4096).enumerate() {
            let produced: Vec<Result<Vec<Candidate>, &'static str>> = {
                let t = self.table.read().unwrap();
                chunk.par_iter().enumerate().map(|(pi, parent)| {
                    let parent_index = ci * 4096 + pi;
                    let count = |k: &PosKey, rel: &[u32]| -> usize {
                        t.index.get(k).map_or(0, |id| rel.iter().filter(|r| *r == id).count())
                    };
                    if parent.pos.terminal(count(&parent.pos.key(), &parent.rel)) {
                        return Ok(Vec::new());
                    }
                    let moves = parent.pos.fow_moves();
                    let moves: Vec<Mv> = match own_mv {
                        Some(m) => {
                            if !moves.contains(&m) {
                                return Err("Own executable action must be legal in every feasible state");
                            }
                            vec![m]
                        }
                        None => moves,
                    };
                    // The opponent's view at its decision (only on its move).
                    let opp_view = if own_mv.is_none() { Some(parent.pos.observation(!persp)) } else { None };
                    let legal_count = moves.len();
                    let mut out = Vec::new();
                    for m in moves {
                        let (logw, ring) = match &opp_view {
                            None => (parent.logw, parent.ring),
                            Some(v) => {
                                let lp = match scores {
                                    None => 0.0,
                                    Some(sc) => sc.logp(parent_index, m, legal_count)
                                        .ok_or("Opponent scores miss a legal move of a state")?,
                                };
                                (parent.logw + lp, shifted(&parent.ring, decision_hash(v, encode(m))))
                            }
                        };
                        let child = parent.pos.push(m);
                        if view.is_some_and(|v| child.observation(persp) != v) {
                            continue;
                        }
                        let key = child.key();
                        if child.terminal(count(&key, &parent.rel) + 1) {
                            continue;
                        }
                        // relevant_positions: the last half+1 positions with equal rights.
                        let start = parent.rel.len().saturating_sub(child.half as usize);
                        let parent_rel: Vec<u32> = parent.rel[start..].iter().copied()
                            .filter(|&id| t.keys[id as usize].rights == key.rights).collect();
                        let mut path = Vec::with_capacity(parent.path.len() + 1);
                        path.extend_from_slice(&parent.path);
                        path.push(encode(m));
                        out.push(Candidate { pos: child, path: path.into_boxed_slice(), parent_rel, key,
                                             fix: parent.fix.clone(), logw, ring });
                    }
                    Ok(out)
                }).collect()
            };
            let mut t = self.table.write().unwrap();
            for result in produced {
                let candidates = result.map_err(pyo3::exceptions::PyValueError::new_err)?;
                for c in candidates {
                    let mut rel = c.parent_rel;
                    rel.push(t.intern(c.key));
                    let rel = rel.into_boxed_slice();
                    let k = (c.pos.hash_key(), multiset(&rel));
                    match merged.get_mut(&k) {
                        Some(prev) => {
                            // Several histories reach this state: probabilities add.
                            let logw = logaddexp(prev.logw, c.logw);
                            if history_cmp(&c.path, &prev.path) == std::cmp::Ordering::Less {
                                *prev = CState { pos: c.pos, path: c.path, rel, fix: c.fix, logw, ring: c.ring };
                            } else {
                                prev.logw = logw;
                            }
                        }
                        None => {
                            merged.insert(k, CState { pos: c.pos, path: c.path, rel, fix: c.fix, logw: c.logw, ring: c.ring });
                            if merged.len() > self.max_states {
                                return Ok(Step::Limit);
                            }
                        }
                    }
                }
            }
        }
        if merged.is_empty() {
            return Ok(Step::Empty);
        }
        Ok(Step::Ok(merged.into_values().collect()))
    }
}

#[pymethods]
impl CourseStateBelief {
    #[new]
    fn new(perspective_white: bool, max_states: usize) -> PyResult<Self> {
        if max_states < 1 {
            return Err(pyo3::exceptions::PyValueError::new_err("max_states must be a positive integer"));
        }
        let pos = Pos::start();
        let table = Arc::new(RwLock::new(PosTable::default()));
        let id = table.write().unwrap().intern(pos.key());
        let state = CState { pos, path: Box::new([]), rel: Box::new([id]), fix: None, logw: 0.0, ring: [0; RING] };
        Ok(CourseStateBelief { perspective: perspective_white, max_states, turn_white: true,
                               states: vec![state], table, order: Default::default() })
    }

    /// Returns the next belief, "limit" (more than max_states) or "empty".
    /// On an opponent move, optional opponent-model scores: `rows` (one per
    /// state, from `opponent_queries`), and per row the legal UCI moves and
    /// their log-probabilities. Children then carry parent weight times π.
    #[pyo3(signature = (view, own_action=None, rows=None, legal=None, logp=None))]
    fn advance(&self, py: Python<'_>, view: &str, own_action: Option<&str>, rows: Option<Vec<u32>>,
               legal: Option<Vec<Vec<String>>>, logp: Option<Vec<Vec<f64>>>) -> PyResult<Py<PyAny>> {
        if view.len() != 64 || !view.bytes().all(|c| b"?PNBRQKpnbrqk-".contains(&c)) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Expected the referee's 64-character private observation"));
        }
        let scores = match (rows, legal, logp) {
            (None, None, None) => None,
            (Some(rows), Some(legal), Some(logp)) => {
                if legal.len() != logp.len() || rows.iter().any(|&r| r != UNSCORED && r as usize >= legal.len()) {
                    return Err(pyo3::exceptions::PyValueError::new_err("Opponent score rows/tables mismatch"));
                }
                let mut table = Vec::with_capacity(legal.len());
                for (moves, lps) in legal.iter().zip(&logp) {
                    if moves.len() != lps.len() || lps.iter().any(|x| x.is_nan() || *x > 1e-9) {
                        return Err(pyo3::exceptions::PyValueError::new_err("Opponent log-probabilities must align with moves and be <= 0"));
                    }
                    let mut row = Vec::with_capacity(moves.len());
                    for (u, &lp) in moves.iter().zip(lps) {
                        let m = parse_uci(u).ok_or_else(|| pyo3::exceptions::PyValueError::new_err("bad uci in scores"))?;
                        row.push((encode(m), lp));
                    }
                    row.sort_by_key(|e| e.0);
                    table.push(row);
                }
                Some(Scores { rows, table })
            }
            _ => return Err(pyo3::exceptions::PyValueError::new_err("rows, legal and logp go together")),
        };
        let step = py.detach(|| self.step(Some(view), own_action, scores.as_ref()))?;
        Ok(match step {
            Step::Limit => "limit".into_pyobject(py)?.into_any().unbind(),
            Step::Empty => "empty".into_pyobject(py)?.into_any().unbind(),
            Step::Ok(states) => Py::new(py, CourseStateBelief {
                perspective: self.perspective, max_states: self.max_states, turn_white: !self.turn_white,
                states, table: self.table.clone(), order: Default::default() })?.into_any(),
        })
    }

    /// Approximate recovery after this belief's successors under (view,
    /// own_action) came out empty: the successors of parents (random order,
    /// seeded) edited to match the view (see `repaired`), up to `target`
    /// states. Their move paths stay the parents' paths plus the move, and
    /// repetition history restarts at the repaired position. "empty" if no
    /// edit matches.
    #[pyo3(signature = (view, own_action, seed, target))]
    fn repair(&self, py: Python<'_>, view: &str, own_action: Option<&str>, seed: u64, target: usize) -> PyResult<Py<PyAny>> {
        if view.len() != 64 || !view.bytes().all(|c| b"?PNBRQKpnbrqk-".contains(&c)) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Expected the referee's 64-character private observation"));
        }
        let own_mv = match own_action {
            Some(a) => Some(parse_uci(a).filter(|m| uci(*m) == a).ok_or_else(||
                pyo3::exceptions::PyValueError::new_err("Canonical UCI own action required"))?),
            None => None,
        };
        if (self.turn_white == self.perspective) != own_mv.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Own action is required exactly on our move transition"));
        }
        let persp = self.perspective;
        let target = target.clamp(1, self.max_states);
        let states = py.detach(|| {
            let mut order: Vec<usize> = (0..self.states.len()).collect();
            let mut r = seed ^ 0xD1B5_4A32_D192_ED03;
            for i in (1..order.len()).rev() {
                let j = (splitmix(&mut r) % (i as u64 + 1)) as usize;
                order.swap(i, j);
            }
            let view_b = view.as_bytes();
            let mut merged: FxHashMap<PosHash, CState> = FxHashMap::default();
            for chunk in order.chunks(1024) {
                let produced: Vec<Vec<(Pos, Box<[u16]>, Option<Arc<Fix>>, f64, [u64; RING])>> = chunk.par_iter().map(|&pi| {
                    let parent = &self.states[pi];
                    let mut rng = seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ pi as u64;
                    let moves = parent.pos.fow_moves();
                    let moves: Vec<Mv> = match own_mv {
                        Some(m) => if moves.contains(&m) { vec![m] } else { Vec::new() },
                        None => moves,
                    };
                    let opp_view = if own_mv.is_none() { Some(parent.pos.observation(!persp)) } else { None };
                    let mut out = Vec::new();
                    for m in moves {
                        let ring = match &opp_view {
                            Some(v) => shifted(&parent.ring, decision_hash(v, encode(m))),
                            None => parent.ring,
                        };
                        if let Some(p) = repaired(&parent.pos.push(m), view_b, persp, &mut rng) {
                            let mut path = Vec::with_capacity(parent.path.len() + 1);
                            path.extend_from_slice(&parent.path);
                            path.push(encode(m));
                            let fix = Some(Arc::new(Fix { pos: p.clone(), depth: path.len(), prev: parent.fix.clone() }));
                            out.push((p, path.into_boxed_slice(), fix, parent.logw, ring));
                        }
                    }
                    out
                }).collect();
                for (p, path, fix, logw, ring) in produced.into_iter().flatten() {
                    match merged.get_mut(&p.hash_key()) {
                        Some(prev) => {
                            prev.logw = logaddexp(prev.logw, logw);
                            if history_cmp(&path, &prev.path) == std::cmp::Ordering::Less {
                                prev.path = path;
                                prev.fix = fix;
                                prev.ring = ring;
                            }
                        }
                        None => {
                            merged.insert(p.hash_key(), CState { pos: p, path, rel: Box::new([]), fix, logw, ring });
                        }
                    }
                }
                if merged.len() >= target {
                    break;
                }
            }
            let mut states: Vec<CState> = merged.into_values().collect();
            states.truncate(target);
            states
        });
        if states.is_empty() {
            return Ok("empty".into_pyobject(py)?.into_any().unbind());
        }
        let mut states = states;
        {
            let mut t = self.table.write().unwrap();
            for st in states.iter_mut() {
                st.rel = Box::new([t.intern(st.pos.key())]);
            }
        }
        Ok(Py::new(py, CourseStateBelief {
            perspective: self.perspective, max_states: self.max_states, turn_white: !self.turn_white,
            states, table: self.table.clone(), order: Default::default() })?.into_any())
    }

    fn size(&self) -> usize {
        self.states.len()
    }

    /// Union of beliefs at the same ply (same perspective and side to move),
    /// deduplicated like `advance` (one state per position and repetition
    /// multiset, keeping the smallest history). `None` if over `max_states`.
    fn merge(&self, others: Vec<PyRef<'_, CourseStateBelief>>) -> PyResult<Option<Self>> {
        let mut merged: FxHashMap<(PosHash, Box<[(u32, u32)]>), CState> = FxHashMap::default();
        for b in std::iter::once(self).chain(others.iter().map(|o| &**o)) {
            if b.turn_white != self.turn_white || b.perspective != self.perspective
                || !Arc::ptr_eq(&b.table, &self.table) {
                return Err(pyo3::exceptions::PyValueError::new_err("merge needs beliefs at the same ply"));
            }
            for st in &b.states {
                let k = (st.pos.hash_key(), multiset(&st.rel));
                match merged.get_mut(&k) {
                    Some(prev) => {
                        let logw = logaddexp(prev.logw, st.logw);
                        if history_cmp(&st.path, &prev.path) == std::cmp::Ordering::Less {
                            *prev = st.clone();
                        }
                        prev.logw = logw;
                    }
                    None => {
                        merged.insert(k, st.clone());
                        if merged.len() > self.max_states {
                            return Ok(None);
                        }
                    }
                }
            }
        }
        Ok(Some(CourseStateBelief { perspective: self.perspective, max_states: self.max_states,
                                    turn_white: self.turn_white, states: merged.into_values().collect(),
                                    table: self.table.clone(), order: Default::default() }))
    }

    /// A belief holding only the given states (internal indices, any order).
    /// Used when the exact successor set would exceed the memory cap: the
    /// caller keeps a uniform random subset of parents and advances that.
    fn subsample(&self, indices: Vec<usize>) -> PyResult<Self> {
        if indices.is_empty() || indices.iter().any(|&i| i >= self.states.len()) {
            return Err(pyo3::exceptions::PyValueError::new_err("subsample indices out of range"));
        }
        let states = indices.into_iter().map(|i| self.states[i].clone()).collect();
        Ok(CourseStateBelief { perspective: self.perspective, max_states: self.max_states,
                               turn_white: self.turn_white, states, table: self.table.clone(),
                               order: Default::default() })
    }

    /// Our own move applied to every state without the observation that
    /// follows it (the arena sends that only after the opponent replies):
    /// a superset of the next belief, for scoring the opponent's coming
    /// decision while it thinks. "limit", "empty" or the belief.
    fn advance_own_unfiltered(&self, py: Python<'_>, own_action: &str) -> PyResult<Py<PyAny>> {
        let step = py.detach(|| self.step(None, Some(own_action), None))?;
        Ok(match step {
            Step::Limit => "limit".into_pyobject(py)?.into_any().unbind(),
            Step::Empty => "empty".into_pyobject(py)?.into_any().unbind(),
            Step::Ok(states) => Py::new(py, CourseStateBelief {
                perspective: self.perspective, max_states: self.max_states, turn_white: !self.turn_white,
                states, table: self.table.clone(), order: Default::default() })?.into_any(),
        })
    }

    /// The opponent-model queries for the opponent's decision after our
    /// `own_action`, computed in place from the `top` heaviest states (our
    /// move applied on the fly, no view filter, nothing materialised), one
    /// per distinct (opponent view, recent decisions, legal moves), heaviest
    /// first. Equal to `advance_own_unfiltered(own_action).opponent_queries`
    /// on those states, without building that belief (the prefetch skipped
    /// beliefs above 150k states because of that copy). States where the
    /// action is not legal are skipped.
    #[allow(clippy::type_complexity)]
    fn opponent_queries_after(&self, py: Python<'_>, own_action: &str, window: usize, top: usize)
        -> PyResult<Vec<(Vec<String>, Vec<String>, Vec<String>)>> {
        if window < 1 || window > RING + 1 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!("window must be 1..={}", RING + 1)));
        }
        if self.turn_white != self.perspective {
            return Err(pyo3::exceptions::PyValueError::new_err("opponent_queries_after needs our move"));
        }
        let m = match parse_uci(own_action) {
            Some(m) if uci(m) == own_action => m,
            _ => return Err(pyo3::exceptions::PyValueError::new_err("Canonical UCI own action required")),
        };
        let opp = !self.perspective;
        Ok(py.detach(|| {
            use std::hash::{Hash, Hasher};
            // Group the successors as `step` merges them (same position and
            // repetition positions; a pawn move or capture resets the latter,
            // so different histories merge), without building them: a hash
            // per successor, the group's weight summed and its smallest
            // history as representative (whose decisions the query shows).
            let hashed: Vec<Option<u64>> = {
                let t = self.table.read().unwrap();
                self.states.par_iter().map(|s| {
                    if !s.pos.fow_moves().contains(&m) {
                        return None;
                    }
                    let child = s.pos.push(m);
                    let start = s.rel.len().saturating_sub(child.half as usize);
                    let mut rel: Vec<u32> = s.rel[start..].iter().copied()
                        .filter(|&id| t.keys[id as usize].rights == child.rights).collect();
                    rel.sort_unstable();
                    let mut h = FxHasher::default();
                    child.hash_key().hash(&mut h);
                    rel.hash(&mut h);
                    Some(h.finish())
                }).collect()
            };
            let mut groups: FxHashMap<u64, (usize, f64)> = FxHashMap::default();
            for (i, h) in hashed.iter().enumerate() {
                let Some(h) = h else { continue };
                let w = self.states[i].logw;
                groups.entry(*h).and_modify(|g| {
                    if history_cmp(&self.states[i].path, &self.states[g.0].path) == std::cmp::Ordering::Less {
                        g.0 = i;
                    }
                    g.1 = logaddexp(g.1, w);
                }).or_insert((i, w));
            }
            let mut reps_w: Vec<(usize, f64)> = groups.into_values().collect();
            let heavier = |a: &(usize, f64), b: &(usize, f64)| b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| history_cmp(&self.states[a.0].path, &self.states[b.0].path));
            let k = top.min(reps_w.len());
            if k == 0 {
                return Vec::new();
            }
            if k < reps_w.len() {
                reps_w.select_nth_unstable_by(k - 1, heavier);
                reps_w.truncate(k);
            }
            reps_w.sort_by(heavier);
            let idx: Vec<usize> = reps_w.iter().map(|r| r.0).collect();
            let items: Vec<(Pos, (u64, [u64; RING], Vec<u16>))> = idx.par_iter().map(|&i| {
                let s = &self.states[i];
                let child = s.pos.push(m);
                let mut legal: Vec<u16> = child.fow_moves().into_iter().map(encode).collect();
                legal.sort_unstable();
                let key = (decision_hash(&child.observation(opp), u16::MAX), s.ring, legal);
                (child, key)
            }).collect();
            let mut seen: FxHashMap<&(u64, [u64; RING], Vec<u16>), ()> = FxHashMap::default();
            let mut reps: Vec<(usize, &Pos, &Vec<u16>)> = Vec::new();
            for (&i, (child, key)) in idx.iter().zip(&items) {
                if seen.insert(key, ()).is_none() {
                    reps.push((i, child, &key.2));
                }
            }
            reps.par_iter().map(|&(i, child, legal_codes)| {
                let s = &self.states[i];
                // Our move adds no opponent decision: its decisions are the
                // parent's, and its current view is the child's.
                let (_, events) = replay(&s.path, &s.fix, opp);
                let mut decisions: Vec<(String, String)> = Vec::new();
                let mut last = String::new();
                for (kind, value) in events {
                    if kind == "observation" {
                        last = value;
                    } else {
                        decisions.push((last.clone(), value));
                    }
                }
                let keep = decisions.len().saturating_sub(window - 1);
                let mut views: Vec<String> = decisions[keep..].iter().map(|d| d.0.clone()).collect();
                let moves: Vec<String> = decisions[keep..].iter().map(|d| d.1.clone()).collect();
                views.push(child.observation(opp));
                let mut legal: Vec<String> = legal_codes.iter().map(|&c| uci(decode(c))).collect();
                legal.sort();
                (views, moves, legal)
            }).collect()
        }))
    }

    /// The states of this belief (built by `advance_own_unfiltered`) whose
    /// observation is `view`: equal to `advance(view, own_action)` on the
    /// belief before our move, since the step's merge does not depend on the
    /// view. "empty" if none.
    fn filter(&self, py: Python<'_>, view: &str) -> PyResult<Py<PyAny>> {
        if view.len() != 64 || !view.bytes().all(|c| b"?PNBRQKpnbrqk-".contains(&c)) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Expected the referee's 64-character private observation"));
        }
        let persp = self.perspective;
        let states: Vec<CState> = py.detach(|| self.states.par_iter()
            .filter(|s| s.pos.observation(persp) == view).cloned().collect());
        if states.is_empty() {
            return Ok("empty".into_pyobject(py)?.into_any().unbind());
        }
        Ok(Py::new(py, CourseStateBelief {
            perspective: self.perspective, max_states: self.max_states, turn_white: self.turn_white,
            states, table: self.table.clone(), order: Default::default() })?.into_any())
    }

    /// Opponent-model log weights in internal order (the order `subsample`
    /// indices use); 0.0 everywhere while the belief is uniform.
    fn internal_logw(&self) -> Vec<f64> {
        self.states.iter().map(|s| s.logw).collect()
    }

    /// Key-order index of the state with this FEN and repetition positions.
    fn index_of(&self, py: Python<'_>, fen: &str, positions: Vec<(String, bool, u64, Option<u32>)>) -> Option<usize> {
        let order = py.detach(|| self.order());
        let t = self.table.read().unwrap();
        let mut items = Vec::with_capacity(positions.len());
        for (board_fen, white, rights, ep) in positions {
            let id = *t.index.get(&PosKey { board_fen, white, rights, ep })?;
            items.push(id);
        }
        let mut items: Vec<(String, u32)> =
            multiset(&items).iter().map(|&(i, c)| (t.reprs[i as usize].clone(), c)).collect();
        items.sort();
        let target: SortKey = (fen.to_string(), items);
        order.binary_search_by(|&i| sort_key(&self.states[i as usize], &t).cmp(&target)).ok()
    }

    /// Normalised opponent-model weights in key order (uniform: all equal).
    fn weights(&self, py: Python<'_>) -> Vec<f64> {
        let order = py.detach(|| self.order());
        let top = self.states.iter().map(|s| s.logw).fold(f64::NEG_INFINITY, f64::max);
        if !top.is_finite() {
            return vec![1.0 / self.states.len() as f64; self.states.len()];
        }
        let w: Vec<f64> = order.iter().map(|&i| (self.states[i as usize].logw - top).exp()).collect();
        let total: f64 = w.iter().sum();
        w.into_iter().map(|x| x / total).collect()
    }

    /// Opponent-model queries, the opponent to move: states grouped by what
    /// the opponent has seen (its last RING decisions' view and move, and its
    /// current view) and legal moves. Returns (row per state in internal
    /// order, for `advance`; per row: the opponent's views before its last
    /// `window - 1` decisions then its current view, the moves it made at
    /// those decisions (UCI), and its legal moves (UCI, sorted)).
    /// With `top`, only the `top` heaviest states are queried; the others get
    /// row UNSCORED (uniform odds over their legal moves in `advance`).
    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (window, top=None))]
    fn opponent_queries(&self, py: Python<'_>, window: usize, top: Option<usize>)
        -> PyResult<(Vec<u32>, Vec<(Vec<String>, Vec<String>, Vec<String>)>)> {
        if window < 1 || window > RING + 1 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!("window must be 1..={}", RING + 1)));
        }
        if self.turn_white == self.perspective {
            return Err(pyo3::exceptions::PyValueError::new_err("opponent_queries needs the opponent to move"));
        }
        let opp = !self.perspective;
        Ok(py.detach(|| {
            let mut chosen = vec![true; self.states.len()];
            if let Some(k) = top {
                if k < self.states.len() {
                    // Heaviest first; ties by the smallest history (deterministic).
                    let mut idx: Vec<usize> = (0..self.states.len()).collect();
                    idx.sort_by(|&a, &b| self.states[b].logw.partial_cmp(&self.states[a].logw)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| history_cmp(&self.states[a].path, &self.states[b].path)));
                    chosen = vec![false; self.states.len()];
                    for &i in &idx[..k] {
                        chosen[i] = true;
                    }
                }
            }
            let keys: Vec<(u64, [u64; RING], Vec<u16>)> = self.states.par_iter().map(|s| {
                let mut legal: Vec<u16> = s.pos.fow_moves().into_iter().map(encode).collect();
                legal.sort_unstable();
                (decision_hash(&s.pos.observation(opp), u16::MAX), s.ring, legal)
            }).collect();
            let mut index: FxHashMap<&(u64, [u64; RING], Vec<u16>), u32> = FxHashMap::default();
            let mut rows = Vec::with_capacity(keys.len());
            let mut reps: Vec<usize> = Vec::new();
            for (i, k) in keys.iter().enumerate() {
                if !chosen[i] {
                    rows.push(UNSCORED);
                    continue;
                }
                let next = reps.len() as u32;
                let r = *index.entry(k).or_insert_with(|| { reps.push(i); next });
                rows.push(r);
            }
            let queries = reps.par_iter().map(|&i| {
                let s = &self.states[i];
                let (_, events) = replay(&s.path, &s.fix, opp);
                let mut decisions: Vec<(String, String)> = Vec::new();
                let mut last = String::new();
                for (kind, value) in events {
                    if kind == "observation" {
                        last = value;
                    } else {
                        decisions.push((last.clone(), value));
                    }
                }
                let keep = decisions.len().saturating_sub(window - 1);
                let mut views: Vec<String> = decisions[keep..].iter().map(|d| d.0.clone()).collect();
                let moves: Vec<String> = decisions[keep..].iter().map(|d| d.1.clone()).collect();
                views.push(s.pos.observation(opp));
                let mut legal: Vec<String> = keys[i].2.iter().map(|&c| uci(decode(c))).collect();
                legal.sort();
                (views, moves, legal)
            }).collect();
            (rows, queries)
        }))
    }

    /// (history, fen, repetition positions, opponent private events) of the
    /// state at key-order index i.
    fn record(&self, py: Python<'_>, i: usize) -> PyResult<(String, String, Vec<(String, bool, u64, Option<u32>)>, Vec<(&'static str, String)>)> {
        let order = py.detach(|| self.order());
        let s = &self.states[*order.get(i).ok_or_else(|| pyo3::exceptions::PyIndexError::new_err("state index"))? as usize];
        let t = self.table.read().unwrap();
        let positions = s.rel.iter().map(|&id| {
            let k = &t.keys[id as usize];
            (k.board_fen.clone(), k.white, k.rights, k.ep)
        }).collect();
        // Replay the representative path for the opponent's private history,
        // exactly as _advance_history builds it (from the last repair, if any).
        let (_, events) = replay(&s.path, &s.fix, !self.perspective);
        Ok((history_string(&s.path), s.pos.fen(), positions, events))
    }
}

/// Test helper: along a move path from the start, the referee quantities the
/// belief relies on, for differential checks against python-chess.
#[pyfunction]
pub fn course_replay(path: Vec<String>) -> PyResult<Vec<(String, String, String, String, Vec<String>, bool)>> {
    let mut pos = Pos::start();
    let mut counts: FxHashMap<PosKey, usize> = FxHashMap::default();
    let mut out = Vec::new();
    for action in std::iter::once(None).chain(path.iter().map(Some)) {
        if let Some(a) = action {
            let m = parse_uci(a).ok_or_else(|| pyo3::exceptions::PyValueError::new_err("bad uci"))?;
            if !pos.fow_moves().contains(&m) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("not a FoW move: {a}")));
            }
            pos = pos.push(m);
        }
        let key = pos.key();
        let c = counts.entry(key.clone()).or_insert(0);
        *c += 1;
        let mut moves: Vec<String> = pos.fow_moves().into_iter().map(uci).collect();
        moves.sort();
        out.push((pos.fen(), pos.observation(true), pos.observation(false), key.repr(), moves, pos.terminal(*c)));
    }
    Ok(out)
}
