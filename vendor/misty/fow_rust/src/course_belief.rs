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
//! Storage: the states' histories form a tree shared by all beliefs of a
//! game (`Node`: the position after each move and a parent pointer), so a
//! state is one node pointer and a weight. Repetition positions, the
//! opponent's decisions and its private events are read off the path; no
//! global position table and no per-state move list (docs/BELIEF_TREE_PLAN.md).
//!
//! Opponent-model weights: every state carries a log weight (0 = uniform) and
//! a ring of hashes of the opponent's last decisions (view, move). On an
//! opponent move, `advance` can take per-state move log-probabilities from an
//! opponent model (`opponent_queries` groups states whose opponent saw the
//! same recent history, so the model runs once per group); a child's log
//! weight is its parent's plus log π(move), and states merged into one key add
//! their weights. Without scores, weights are carried unchanged.

use std::sync::Arc;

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
#[derive(Clone, PartialEq, Eq, Hash)]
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

/// Opponent decisions remembered per state for model grouping (window - 1).
const RING: usize = 7;

fn decision_hash(view: &str, code: u16) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = FxHasher::default();
    view.hash(&mut h);
    code.hash(&mut h);
    h.finish() | 1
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

impl Pos {
    /// The ep square as `referee.position_key` keeps it (only if capturable).
    #[inline]
    fn key_ep(&self) -> Option<u32> {
        if self.ep_capturers() != 0 { self.ep } else { None }
    }
}

/// Hash of the position key (`referee.position_key`).
fn key_hash(p: &Pos) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = FxHasher::default();
    p.board.hash(&mut h);
    p.white.hash(&mut h);
    p.rights.hash(&mut h);
    p.key_ep().hash(&mut h);
    let mut x = h.finish();
    splitmix(&mut x)
}

/// Equal position keys (exact).
fn same_key(a: &Pos, b: &Pos) -> bool {
    a.board == b.board && a.white == b.white && a.rights == b.rights && a.key_ep() == b.key_ep()
}

/// Sorted (repr, count) of position-key reprs: the Python key-tuple items.
fn grouped(mut reprs: Vec<String>) -> Vec<(String, u32)> {
    reprs.sort();
    let mut out: Vec<(String, u32)> = Vec::new();
    for r in reprs {
        match out.last_mut() {
            Some((s, c)) if *s == r => *c += 1,
            _ => out.push((r, 1)),
        }
    }
    out
}

/// A node of the history tree shared by every belief of a game: the position
/// after move `mv` from `parent` (the start position at the root; at a
/// repair, the edited position). A state is its last node plus a weight, so
/// each distinct history prefix is stored once, and a node is freed with the
/// last live state whose history goes through it. The repetition positions,
/// the opponent's decisions and its private events are read off the path.
struct Node {
    parent: Option<Arc<Node>>,
    pos: Pos,
    key: u64,   // key_hash(pos)
    dec: u64,   // decision hash of the opponent move into this node (0: ours, root)
    depth: u32, // moves from the start
    mv: u16,
    repaired: bool,
}

impl Drop for Node {
    /// Unlinks a chain of nodes freed together iteratively (no deep recursion).
    fn drop(&mut self) {
        let mut next = self.parent.take();
        while let Some(p) = next {
            match Arc::try_unwrap(p) {
                Ok(mut n) => next = n.parent.take(),
                Err(_) => break,
            }
        }
    }
}

impl Node {
    fn root() -> Arc<Node> {
        let pos = Pos::start();
        Arc::new(Node { parent: None, key: key_hash(&pos), pos, dec: 0, depth: 0, mv: 0, repaired: false })
    }

    fn child(parent: &Arc<Node>, pos: Pos, mv: u16, dec: u64, repaired: bool) -> Arc<Node> {
        Arc::new(Node { parent: Some(parent.clone()), key: key_hash(&pos), pos, dec,
                        depth: parent.depth + 1, mv, repaired })
    }

    /// Repetition positions (`relevant_positions`), newest first: this node,
    /// then its ancestors with the same castling rights back to the last
    /// position with half-move clock 0 (pawn move, capture, start) or repair.
    /// (Rights never return and the clock either grows by one or resets, so
    /// this is the referee's last half+1 positions with equal rights.)
    fn rel(&self) -> Vec<&Node> {
        let mut out = vec![self];
        let mut n = self;
        while !(n.repaired || n.pos.half == 0) {
            match n.parent.as_deref() {
                Some(p) if p.pos.rights == self.pos.rights => {
                    out.push(p);
                    n = p;
                }
                _ => break,
            }
        }
        out
    }

    fn path(&self) -> Vec<u16> {
        let mut v = Vec::with_capacity(self.depth as usize);
        let mut n = self;
        while let Some(p) = n.parent.as_deref() {
            v.push(n.mv);
            n = p;
        }
        v.reverse();
        v
    }

    /// Hashes of the opponent's last RING decisions, oldest first (0 = none).
    fn ring(&self) -> [u64; RING] {
        let mut out = [0u64; RING];
        let mut k = RING;
        let mut n = Some(self);
        while let (Some(x), true) = (n, k > 0) {
            if x.dec != 0 {
                k -= 1;
                out[k] = x.dec;
            }
            n = x.parent.as_deref();
        }
        out
    }

    /// The opponent's last `max` decisions, oldest first: (its view before
    /// the move, the move in UCI).
    fn decisions(&self, opp: bool, max: usize) -> Vec<(String, String)> {
        let mut out = Vec::new();
        let mut n = self;
        while out.len() < max {
            let Some(p) = n.parent.as_deref() else { break };
            if p.pos.white == opp {
                out.push((p.pos.observation(opp), uci(decode(n.mv))));
            }
            n = p;
        }
        out.reverse();
        out
    }

    /// The opponent's private history along the path, as `_advance_history`
    /// builds it: its observations, and its moves (own_action).
    fn events(&self, opp: bool) -> Vec<(&'static str, String)> {
        let mut chain = Vec::with_capacity(self.depth as usize + 1);
        let mut n = Some(self);
        while let Some(x) = n {
            chain.push(x);
            n = x.parent.as_deref();
        }
        chain.reverse();
        let mut ev = vec![("observation", chain[0].pos.observation(opp))];
        for w in chain.windows(2) {
            if w[0].pos.white == opp {
                ev.push(("own_action", uci(decode(w[1].mv))));
            }
            ev.push(("observation", w[1].pos.observation(opp)));
        }
        ev
    }

    /// The Python key tuple (fen, sorted (repr(p), n)) used for ordering.
    fn sort_key(&self) -> (String, Vec<(String, u32)>) {
        (self.pos.fen(), self.rel_items())
    }

    fn rel_items(&self) -> Vec<(String, u32)> {
        grouped(self.rel().iter().map(|n| n.pos.key().repr()).collect())
    }

    /// Sorted key hashes of the repetition positions (merge identity).
    fn rel_hashes(&self) -> Box<[u64]> {
        let mut hs: Vec<u64> = self.rel().iter().map(|n| n.key).collect();
        hs.sort_unstable();
        hs.into_boxed_slice()
    }
}

/// Times the key of `pos` (hash `key`) occurs among `rel`.
fn count_in(key: u64, pos: &Pos, rel: &[&Node]) -> usize {
    rel.iter().filter(|n| n.key == key && same_key(&n.pos, pos)).count()
}

/// Repetition key hashes of a successor `child` of `parent` (whose own
/// repetition positions are `rel`): the child's key, plus the parent's
/// positions unless the clock reset or the castling rights changed.
fn child_rel_hashes(child: &Pos, key: u64, parent: &Node, rel: &[&Node]) -> Box<[u64]> {
    let mut hs = vec![key];
    if child.half != 0 && child.rights == parent.pos.rights {
        hs.extend(rel.iter().map(|n| n.key));
    }
    hs.sort_unstable();
    hs.into_boxed_slice()
}

/// Order of the history strings "start/m1/m2/..." of two nodes (see
/// `history_cmp`), walking both paths up to their common ancestor.
fn node_cmp(a: &Node, b: &Node) -> std::cmp::Ordering {
    let (mut x, mut y) = (a, b);
    while x.depth > y.depth {
        x = x.parent.as_deref().unwrap();
    }
    while y.depth > x.depth {
        y = y.parent.as_deref().unwrap();
    }
    let mut first: Option<(u16, u16)> = None;
    while !std::ptr::eq(x, y) {
        if x.mv != y.mv {
            first = Some((x.mv, y.mv));
        }
        match (x.parent.as_deref(), y.parent.as_deref()) {
            (Some(p), Some(q)) => {
                x = p;
                y = q;
            }
            _ => break,
        }
    }
    match first {
        Some((m, n)) => uci(decode(m)).cmp(&uci(decode(n))),
        None => a.depth.cmp(&b.depth),
    }
}

#[derive(Clone)]
struct CState {
    node: Arc<Node>,
    logw: f64, // opponent-model log weight (unnormalised; 0 = uniform)
}

/// A successor before it becomes a node: parent (internal index), move,
/// opponent decision hash and weight.
#[derive(Clone, Copy)]
struct Cand {
    pi: u32,
    mv: u16,
    dec: u64,
    logw: f64,
}

/// Merge identity of a state: its position and repetition key hashes.
type MergeKey = (Pos, Box<[u64]>);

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
    order: std::sync::OnceLock<Vec<u32>>,
    fens: std::sync::OnceLock<Vec<Box<str>>>, // FEN per key-order index (lookups)
}

impl CourseStateBelief {
    fn with_states(&self, turn_white: bool, states: Vec<CState>) -> Self {
        CourseStateBelief { perspective: self.perspective, max_states: self.max_states, turn_white,
                            states, order: Default::default(), fens: Default::default() }
    }

    /// FEN of each state in key order, for `index_of` (cached).
    fn ordered_fens(&self) -> &[Box<str>] {
        self.fens.get_or_init(|| {
            let order = self.order();
            order.par_iter().map(|&i| self.states[i as usize].node.pos.fen().into_boxed_str()).collect()
        })
    }

    fn order(&self) -> &[u32] {
        self.order.get_or_init(|| {
            let mut keyed: Vec<(String, u32)> = self.states.par_iter().enumerate()
                .map(|(i, s)| (s.node.pos.fen(), i as u32)).collect();
            keyed.par_sort_unstable();
            // FEN ties (same position, other repetition positions) by items.
            let mut out = Vec::with_capacity(keyed.len());
            let mut i = 0;
            while i < keyed.len() {
                let mut j = i + 1;
                while j < keyed.len() && keyed[j].0 == keyed[i].0 {
                    j += 1;
                }
                if j - i == 1 {
                    out.push(keyed[i].1);
                } else {
                    let mut sub: Vec<(Vec<(String, u32)>, u32)> = keyed[i..j].iter()
                        .map(|(_, k)| (self.states[*k as usize].node.rel_items(), *k)).collect();
                    sub.sort();
                    out.extend(sub.into_iter().map(|x| x.1));
                }
                i = j;
            }
            out
        })
    }

    /// Order of two successors by their history strings.
    fn cand_cmp(&self, a: &Cand, b: &Cand) -> std::cmp::Ordering {
        let o = if a.pi == b.pi {
            std::cmp::Ordering::Equal
        } else {
            node_cmp(&self.states[a.pi as usize].node, &self.states[b.pi as usize].node)
        };
        if o != std::cmp::Ordering::Equal || a.mv == b.mv {
            return o;
        }
        uci(decode(a.mv)).cmp(&uci(decode(b.mv)))
    }

    /// The `k` heaviest of (state index, log weight), heaviest first, ties
    /// by the smallest history of the state.
    fn top_k(&self, mut items: Vec<(usize, f64)>, k: usize) -> Vec<(usize, f64)> {
        let k = k.min(items.len());
        if k == 0 {
            return Vec::new();
        }
        let desc = |a: &(usize, f64), b: &(usize, f64)| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal);
        if k < items.len() {
            items.select_nth_unstable_by(k - 1, desc);
            let thr = items[k - 1].1;
            let mut chosen: Vec<(usize, f64)> = items.iter().copied().filter(|x| x.1 > thr).collect();
            let mut tied: Vec<(usize, f64)> = items.iter().copied().filter(|x| x.1 == thr).collect();
            let r = k.saturating_sub(chosen.len());
            if tied.len() > r && r > 0 {
                // Many equal weights (uniform belief): compare materialised paths.
                let mut tp: Vec<(Vec<u16>, (usize, f64))> =
                    tied.par_iter().map(|&t| (self.states[t.0].node.path(), t)).collect();
                tp.select_nth_unstable_by(r - 1, |a, b| history_cmp(&a.0, &b.0));
                tied = tp.into_iter().take(r).map(|x| x.1).collect();
            }
            tied.truncate(r);
            chosen.extend(tied);
            items = chosen;
        }
        items.sort_by(|a, b| desc(a, b).then_with(|| node_cmp(&self.states[a.0].node, &self.states[b.0].node)));
        items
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
        let mut merged: FxHashMap<MergeKey, Cand> = FxHashMap::default();
        for (ci, chunk) in self.states.chunks(4096).enumerate() {
            let produced: Vec<Result<Vec<(MergeKey, Cand)>, &'static str>> =
                chunk.par_iter().enumerate().map(|(pi, parent)| {
                    let parent_index = ci * 4096 + pi;
                    let node = &*parent.node;
                    let rel = node.rel();
                    if node.pos.terminal(count_in(node.key, &node.pos, &rel)) {
                        return Ok(Vec::new());
                    }
                    let moves = node.pos.fow_moves();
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
                    let opp_view = if own_mv.is_none() { Some(node.pos.observation(!persp)) } else { None };
                    let legal_count = moves.len();
                    let mut out = Vec::new();
                    for m in moves {
                        let (logw, dec) = match &opp_view {
                            None => (parent.logw, 0),
                            Some(v) => {
                                let lp = match scores {
                                    None => 0.0,
                                    Some(sc) => sc.logp(parent_index, m, legal_count)
                                        .ok_or("Opponent scores miss a legal move of a state")?,
                                };
                                (parent.logw + lp, decision_hash(v, encode(m)))
                            }
                        };
                        let child = node.pos.push(m);
                        if view.is_some_and(|v| child.observation(persp) != v) {
                            continue;
                        }
                        let key = key_hash(&child);
                        if child.terminal(count_in(key, &child, &rel) + 1) {
                            continue;
                        }
                        let hs = child_rel_hashes(&child, key, node, &rel);
                        out.push(((child, hs), Cand { pi: parent_index as u32, mv: encode(m), dec, logw }));
                    }
                    Ok(out)
                }).collect();
            for result in produced {
                for (k, c) in result.map_err(pyo3::exceptions::PyValueError::new_err)? {
                    match merged.get_mut(&k) {
                        Some(prev) => {
                            // Several histories reach this state: probabilities add.
                            let logw = logaddexp(prev.logw, c.logw);
                            if self.cand_cmp(&c, prev) == std::cmp::Ordering::Less {
                                *prev = Cand { logw, ..c };
                            } else {
                                prev.logw = logw;
                            }
                        }
                        None => {
                            merged.insert(k, c);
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
        Ok(Step::Ok(merged.into_iter().map(|((pos, _), c)| CState {
            node: Node::child(&self.states[c.pi as usize].node, pos, c.mv, c.dec, false), logw: c.logw,
        }).collect()))
    }

    fn step_result(&self, py: Python<'_>, step: Step) -> PyResult<Py<PyAny>> {
        Ok(match step {
            Step::Limit => "limit".into_pyobject(py)?.into_any().unbind(),
            Step::Empty => "empty".into_pyobject(py)?.into_any().unbind(),
            Step::Ok(states) => Py::new(py, self.with_states(!self.turn_white, states))?.into_any(),
        })
    }

    /// Opponent-model query (views, moves, legal) of the state with node
    /// `node`, the opponent seeing `current` with legal moves `legal`.
    fn query(node: &Node, opp: bool, window: usize, current: String, legal: &[u16])
        -> (Vec<String>, Vec<String>, Vec<String>) {
        let decisions = node.decisions(opp, window - 1);
        let mut views: Vec<String> = decisions.iter().map(|d| d.0.clone()).collect();
        let moves: Vec<String> = decisions.into_iter().map(|d| d.1).collect();
        views.push(current);
        let mut legal: Vec<String> = legal.iter().map(|&c| uci(decode(c))).collect();
        legal.sort();
        (views, moves, legal)
    }
}

fn check_view(view: &str) -> PyResult<()> {
    if view.len() != 64 || !view.bytes().all(|c| b"?PNBRQKpnbrqk-".contains(&c)) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Expected the referee's 64-character private observation"));
    }
    Ok(())
}

#[pymethods]
impl CourseStateBelief {
    #[new]
    fn new(perspective_white: bool, max_states: usize) -> PyResult<Self> {
        if max_states < 1 {
            return Err(pyo3::exceptions::PyValueError::new_err("max_states must be a positive integer"));
        }
        Ok(CourseStateBelief { perspective: perspective_white, max_states, turn_white: true,
                               states: vec![CState { node: Node::root(), logw: 0.0 }],
                               order: Default::default(), fens: Default::default() })
    }

    /// Returns the next belief, "limit" (more than max_states) or "empty".
    /// On an opponent move, optional opponent-model scores: `rows` (one per
    /// state, from `opponent_queries`), and per row the legal UCI moves and
    /// their log-probabilities. Children then carry parent weight times π.
    #[pyo3(signature = (view, own_action=None, rows=None, legal=None, logp=None))]
    fn advance(&self, py: Python<'_>, view: &str, own_action: Option<&str>, rows: Option<Vec<u32>>,
               legal: Option<Vec<Vec<String>>>, logp: Option<Vec<Vec<f64>>>) -> PyResult<Py<PyAny>> {
        check_view(view)?;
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
        self.step_result(py, step)
    }

    /// Approximate recovery after this belief's successors under (view,
    /// own_action) came out empty: the successors of parents (random order,
    /// seeded) edited to match the view (see `repaired`), up to `target`
    /// states. Their move paths stay the parents' paths plus the move, and
    /// repetition history restarts at the repaired position. "empty" if no
    /// edit matches.
    #[pyo3(signature = (view, own_action, seed, target))]
    fn repair(&self, py: Python<'_>, view: &str, own_action: Option<&str>, seed: u64, target: usize) -> PyResult<Py<PyAny>> {
        check_view(view)?;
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
            let mut merged: FxHashMap<Pos, Cand> = FxHashMap::default();
            for chunk in order.chunks(1024) {
                let produced: Vec<Vec<(Pos, Cand)>> = chunk.par_iter().map(|&pi| {
                    let parent = &self.states[pi];
                    let pos = &parent.node.pos;
                    let mut rng = seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ pi as u64;
                    let moves = pos.fow_moves();
                    let moves: Vec<Mv> = match own_mv {
                        Some(m) => if moves.contains(&m) { vec![m] } else { Vec::new() },
                        None => moves,
                    };
                    let opp_view = if own_mv.is_none() { Some(pos.observation(!persp)) } else { None };
                    let mut out = Vec::new();
                    for m in moves {
                        let dec = match &opp_view {
                            Some(v) => decision_hash(v, encode(m)),
                            None => 0,
                        };
                        if let Some(p) = repaired(&pos.push(m), view_b, persp, &mut rng) {
                            out.push((p, Cand { pi: pi as u32, mv: encode(m), dec, logw: parent.logw }));
                        }
                    }
                    out
                }).collect();
                for (p, c) in produced.into_iter().flatten() {
                    match merged.get_mut(&p) {
                        Some(prev) => {
                            let logw = logaddexp(prev.logw, c.logw);
                            if self.cand_cmp(&c, prev) == std::cmp::Ordering::Less {
                                *prev = c;
                            }
                            prev.logw = logw;
                        }
                        None => {
                            merged.insert(p, c);
                        }
                    }
                }
                if merged.len() >= target {
                    break;
                }
            }
            let mut kept: Vec<(Pos, Cand)> = merged.into_iter().collect();
            kept.truncate(target);
            kept.into_iter().map(|(p, c)| CState {
                node: Node::child(&self.states[c.pi as usize].node, p, c.mv, c.dec, true), logw: c.logw,
            }).collect::<Vec<_>>()
        });
        if states.is_empty() {
            return Ok("empty".into_pyobject(py)?.into_any().unbind());
        }
        Ok(Py::new(py, self.with_states(!self.turn_white, states))?.into_any())
    }

    fn size(&self) -> usize {
        self.states.len()
    }

    /// Union of beliefs at the same ply (same perspective and side to move),
    /// deduplicated like `advance` (one state per position and repetition
    /// multiset, keeping the smallest history). `None` if over `max_states`.
    fn merge(&self, others: Vec<PyRef<'_, CourseStateBelief>>) -> PyResult<Option<Self>> {
        let mut merged: FxHashMap<MergeKey, CState> = FxHashMap::default();
        for b in std::iter::once(self).chain(others.iter().map(|o| &**o)) {
            if b.turn_white != self.turn_white || b.perspective != self.perspective {
                return Err(pyo3::exceptions::PyValueError::new_err("merge needs beliefs at the same ply"));
            }
            for st in &b.states {
                let k = (st.node.pos.clone(), st.node.rel_hashes());
                match merged.get_mut(&k) {
                    Some(prev) => {
                        let logw = logaddexp(prev.logw, st.logw);
                        if node_cmp(&st.node, &prev.node) == std::cmp::Ordering::Less {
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
        Ok(Some(self.with_states(self.turn_white, merged.into_values().collect())))
    }

    /// A belief holding only the given states (internal indices, any order).
    /// Used when the exact successor set would exceed the memory cap: the
    /// caller keeps a uniform random subset of parents and advances that.
    fn subsample(&self, indices: Vec<usize>) -> PyResult<Self> {
        if indices.is_empty() || indices.iter().any(|&i| i >= self.states.len()) {
            return Err(pyo3::exceptions::PyValueError::new_err("subsample indices out of range"));
        }
        let states = indices.into_iter().map(|i| self.states[i].clone()).collect();
        Ok(self.with_states(self.turn_white, states))
    }

    /// Our own move applied to every state without the observation that
    /// follows it (the arena sends that only after the opponent replies):
    /// a superset of the next belief, for scoring the opponent's coming
    /// decision while it thinks. "limit", "empty" or the belief.
    fn advance_own_unfiltered(&self, py: Python<'_>, own_action: &str) -> PyResult<Py<PyAny>> {
        let step = py.detach(|| self.step(None, Some(own_action), None))?;
        self.step_result(py, step)
    }

    /// The states of this belief (built by `advance_own_unfiltered`) whose
    /// observation is `view`: equal to `advance(view, own_action)` on the
    /// belief before our move, since the step's merge does not depend on the
    /// view. "empty" if none.
    fn filter(&self, py: Python<'_>, view: &str) -> PyResult<Py<PyAny>> {
        check_view(view)?;
        let persp = self.perspective;
        let states: Vec<CState> = py.detach(|| self.states.par_iter()
            .filter(|s| s.node.pos.observation(persp) == view).cloned().collect());
        if states.is_empty() {
            return Ok("empty".into_pyobject(py)?.into_any().unbind());
        }
        Ok(Py::new(py, self.with_states(self.turn_white, states))?.into_any())
    }

    /// The opponent-model queries of `advance_own_unfiltered(own_action)
    /// .opponent_queries(window, top)` without building that belief: our
    /// move is applied to each state on the fly, successors that the step
    /// would merge are grouped (weights added, smallest history kept), and
    /// the `top` heaviest groups are queried, heaviest first.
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
            // so different histories merge), without building them.
            let hashed: Vec<Option<u64>> = self.states.par_iter().map(|s| {
                let node = &*s.node;
                if !node.pos.fow_moves().contains(&m) {
                    return None;
                }
                let child = node.pos.push(m);
                let key = key_hash(&child);
                let hs = child_rel_hashes(&child, key, node, &node.rel());
                let mut h = FxHasher::default();
                child.hash(&mut h);
                hs.hash(&mut h);
                Some(h.finish())
            }).collect();
            let mut groups: FxHashMap<u64, (usize, f64)> = FxHashMap::default();
            for (i, h) in hashed.iter().enumerate() {
                let Some(h) = h else { continue };
                let w = self.states[i].logw;
                groups.entry(*h).and_modify(|g| {
                    if node_cmp(&self.states[i].node, &self.states[g.0].node) == std::cmp::Ordering::Less {
                        g.0 = i;
                    }
                    g.1 = logaddexp(g.1, w);
                }).or_insert((i, w));
            }
            let reps_w = self.top_k(groups.into_values().collect(), top);
            let items: Vec<(Pos, (u64, [u64; RING], Vec<u16>))> = reps_w.par_iter().map(|&(i, _)| {
                let node = &*self.states[i].node;
                let child = node.pos.push(m);
                let mut legal: Vec<u16> = child.fow_moves().into_iter().map(encode).collect();
                legal.sort_unstable();
                // Our move adds no opponent decision: the ring is the parent's.
                let key = (decision_hash(&child.observation(opp), u16::MAX), node.ring(), legal);
                (child, key)
            }).collect();
            let mut seen: FxHashMap<&(u64, [u64; RING], Vec<u16>), ()> = FxHashMap::default();
            let mut reps: Vec<(usize, &Pos, &Vec<u16>)> = Vec::new();
            for (&(i, _), (child, key)) in reps_w.iter().zip(&items) {
                if seen.insert(key, ()).is_none() {
                    reps.push((i, child, &key.2));
                }
            }
            reps.par_iter().map(|&(i, child, legal)| {
                Self::query(&self.states[i].node, opp, window, child.observation(opp), legal)
            }).collect()
        }))
    }

    /// Memory accounting: (states, distinct history-tree nodes they reach).
    fn debug_memory(&self) -> (usize, usize) {
        let mut seen: rustc_hash::FxHashSet<*const Node> = Default::default();
        for s in &self.states {
            let mut n = Some(&*s.node);
            while let Some(x) = n {
                if !seen.insert(x as *const Node) {
                    break;
                }
                n = x.parent.as_deref();
            }
        }
        (self.states.len(), seen.len())
    }

    /// Opponent-model log weights in internal order (the order `subsample`
    /// indices use); 0.0 everywhere while the belief is uniform.
    fn internal_logw(&self) -> Vec<f64> {
        self.states.iter().map(|s| s.logw).collect()
    }

    /// Key-order index of the state with this FEN and repetition positions.
    fn index_of(&self, py: Python<'_>, fen: &str, positions: Vec<(String, bool, u64, Option<u32>)>) -> Option<usize> {
        let order = py.detach(|| self.order());
        let items = grouped(positions.into_iter()
            .map(|(board_fen, white, rights, ep)| PosKey { board_fen, white, rights, ep }.repr()).collect());
        // Key order is (fen, items): the FEN range by cached strings, then
        // the repetition items within it.
        let fens = py.detach(|| self.ordered_fens());
        let lo = fens.partition_point(|f| &**f < fen);
        let hi = lo + fens[lo..].partition_point(|f| &**f == fen);
        // Within it the order is by items: binary search, since an endgame
        // that shuffles reaches one FEN with thousands of repetition sets.
        let k = lo + order[lo..hi].partition_point(|&i| self.states[i as usize].node.rel_items() < items);
        (k < hi && self.states[order[k] as usize].node.rel_items() == items).then_some(k)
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
            let n = self.states.len();
            let mut chosen = vec![true; n];
            if let Some(k) = top {
                if k < n {
                    chosen = vec![false; n];
                    let items = self.states.iter().enumerate().map(|(i, s)| (i, s.logw)).collect();
                    for (i, _) in self.top_k(items, k) {
                        chosen[i] = true;
                    }
                }
            }
            let keys: Vec<Option<(u64, [u64; RING], Vec<u16>)>> = self.states.par_iter().zip(&chosen).map(|(s, &c)| {
                if !c {
                    return None;
                }
                let mut legal: Vec<u16> = s.node.pos.fow_moves().into_iter().map(encode).collect();
                legal.sort_unstable();
                Some((decision_hash(&s.node.pos.observation(opp), u16::MAX), s.node.ring(), legal))
            }).collect();
            let mut index: FxHashMap<&(u64, [u64; RING], Vec<u16>), u32> = FxHashMap::default();
            let mut rows = Vec::with_capacity(n);
            let mut reps: Vec<usize> = Vec::new();
            for (i, k) in keys.iter().enumerate() {
                let Some(k) = k else {
                    rows.push(UNSCORED);
                    continue;
                };
                let next = reps.len() as u32;
                let r = *index.entry(k).or_insert_with(|| { reps.push(i); next });
                rows.push(r);
            }
            let queries = reps.par_iter().map(|&i| {
                let node = &*self.states[i].node;
                Self::query(node, opp, window, node.pos.observation(opp), &keys[i].as_ref().unwrap().2)
            }).collect();
            (rows, queries)
        }))
    }

    /// (history, fen, repetition positions, opponent private events) of the
    /// state at key-order index i.
    #[allow(clippy::type_complexity)]
    fn record(&self, py: Python<'_>, i: usize) -> PyResult<(String, String, Vec<(String, bool, u64, Option<u32>)>, Vec<(&'static str, String)>)> {
        let order = py.detach(|| self.order());
        let node = &*self.states[*order.get(i).ok_or_else(|| pyo3::exceptions::PyIndexError::new_err("state index"))? as usize].node;
        let mut positions: Vec<(String, bool, u64, Option<u32>)> = node.rel().iter().map(|n| {
            let k = n.pos.key();
            (k.board_fen, k.white, k.rights, k.ep)
        }).collect();
        positions.reverse();
        Ok((history_string(&node.path()), node.pos.fen(), positions, node.events(!self.perspective)))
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
