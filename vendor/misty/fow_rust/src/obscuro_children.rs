//! Fog-of-War child generation for the Obscuro reproduction's growing search.
//!
//! Mirrors, exactly, what `analysis/obscuro_growing._child_histories` computes
//! with python-chess and the referee (`referee.FowBoard`): pseudo-legal moves
//! (no check rules; FoW castling ignores attacks), python-chess `push`
//! semantics from a FEN-parsed parent (clean castling rights, raw ep square),
//! the child FEN as `_child_histories` assembles it, the referee position key,
//! both players' observation strings (`_state_observation`), and the
//! repetition-independent parts of `referee.outcome`.
//!
//! An equivalence test (`analysis/test_obscuro_perf_equivalence.py`) compares
//! every field against the Python implementation over random FoW playouts.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use shakmaty::{attacks, Bitboard, Color, Square};

const PAWN: usize = 0;
const KNIGHT: usize = 1;
const BISHOP: usize = 2;
const ROOK: usize = 3;
const QUEEN: usize = 4;
const KING: usize = 5;
const SYMBOLS: [u8; 6] = [b'p', b'n', b'b', b'r', b'q', b'k'];
const RANK_1: u64 = 0xff;
const RANK_8: u64 = 0xff << 56;
const FILE_A: u64 = 0x0101_0101_0101_0101;
const FILE_H: u64 = FILE_A << 7;

#[derive(Clone)]
struct Pos {
    // pieces[color][role]; color 1 = white, 0 = black (python-chess bools).
    pieces: [[u64; 6]; 2],
    turn: bool,
    rights: u64,
    ep: Option<u8>,
    halfmove: u32,
    fullmove: u32,
}

#[inline]
fn bit(sq: u8) -> u64 {
    1u64 << sq
}

#[inline]
fn sqr(sq: u8) -> Square {
    Square::new(sq as u32)
}

#[inline]
fn color_of(c: bool) -> Color {
    if c { Color::White } else { Color::Black }
}

fn squares(mut bb: u64) -> impl Iterator<Item = u8> {
    std::iter::from_fn(move || {
        if bb == 0 {
            None
        } else {
            let s = bb.trailing_zeros() as u8;
            bb &= bb - 1;
            Some(s)
        }
    })
}

impl Pos {
    fn occ_co(&self, c: bool) -> u64 {
        self.pieces[c as usize].iter().fold(0, |a, b| a | b)
    }
    fn occupied(&self) -> u64 {
        self.occ_co(true) | self.occ_co(false)
    }
    fn piece_at(&self, sq: u8) -> Option<(bool, usize)> {
        let b = bit(sq);
        for c in [true, false] {
            for r in 0..6 {
                if self.pieces[c as usize][r] & b != 0 {
                    return Some((c, r));
                }
            }
        }
        None
    }
    fn remove(&mut self, sq: u8) -> Option<(bool, usize)> {
        let p = self.piece_at(sq);
        if let Some((c, r)) = p {
            self.pieces[c as usize][r] &= !bit(sq);
        }
        p
    }
    fn set(&mut self, sq: u8, c: bool, r: usize) {
        self.remove(sq);
        self.pieces[c as usize][r] |= bit(sq);
    }
    fn king(&self, c: bool) -> Option<u8> {
        let k = self.pieces[c as usize][KING];
        if k == 0 { None } else { Some(63 - k.leading_zeros() as u8) }
    }

    /// python-chess `attacks_mask` for a piece of role `r` on `sq`.
    fn attacks(&self, c: bool, r: usize, sq: u8, occ: u64) -> u64 {
        let s = sqr(sq);
        let o = Bitboard(occ);
        match r {
            PAWN => attacks::pawn_attacks(color_of(c), s).0,
            KNIGHT => attacks::knight_attacks(s).0,
            BISHOP => attacks::bishop_attacks(s, o).0,
            ROOK => attacks::rook_attacks(s, o).0,
            QUEEN => attacks::queen_attacks(s, o).0,
            _ => attacks::king_attacks(s).0,
        }
    }

    /// python-chess `is_attacked_by(color, sq)`.
    fn attacked_by(&self, c: bool, sq: u8) -> bool {
        let occ = self.occupied();
        let s = sqr(sq);
        let p = &self.pieces[c as usize];
        let o = Bitboard(occ);
        attacks::pawn_attacks(color_of(!c), s).0 & p[PAWN] != 0
            || attacks::knight_attacks(s).0 & p[KNIGHT] != 0
            || attacks::king_attacks(s).0 & p[KING] != 0
            || attacks::bishop_attacks(s, o).0 & (p[BISHOP] | p[QUEEN]) != 0
            || attacks::rook_attacks(s, o).0 & (p[ROOK] | p[QUEEN]) != 0
    }

    /// python-chess `generate_pseudo_legal_ep` capturers (from squares).
    fn ep_capturers(&self) -> u64 {
        let ep = match self.ep {
            Some(e) if e != 0 => e,
            _ => return 0,
        };
        if self.occupied() & bit(ep) != 0 {
            return 0;
        }
        let rank = if self.turn { 0xffu64 << 32 } else { 0xffu64 << 24 };
        self.pieces[self.turn as usize][PAWN]
            & attacks::pawn_attacks(color_of(!self.turn), sqr(ep)).0
            & rank
    }

    /// referee.fow_moves: python-chess pseudo-legal moves with FowBoard castling.
    fn pseudo_moves(&self) -> Vec<(u8, u8, u8)> {
        let us = self.turn;
        let own = self.occ_co(us);
        let them = self.occ_co(!us);
        let occ = own | them;
        let mut out = Vec::with_capacity(48);
        for r in KNIGHT..=KING {
            for from in squares(self.pieces[us as usize][r]) {
                for to in squares(self.attacks(us, r, from, occ) & !own) {
                    out.push((from, to, 0));
                }
            }
        }
        // FowBoard.generate_castling_moves (no attack tests).
        let rank: u8 = if us { 0 } else { 7 };
        let king = rank * 8 + 4;
        if self.pieces[us as usize][KING] & bit(king) != 0 {
            for (rook_file, target_file, empty) in [(7u8, 6u8, &[5u8, 6][..]), (0, 2, &[1, 2, 3][..])] {
                let rook = rank * 8 + rook_file;
                if self.rights & bit(rook) == 0 {
                    continue;
                }
                if self.pieces[us as usize][ROOK] & bit(rook) == 0 {
                    continue;
                }
                if empty.iter().any(|f| occ & bit(rank * 8 + f) != 0) {
                    continue;
                }
                out.push((king, rank * 8 + target_file, 0));
            }
        }
        let last = if us { RANK_8 } else { RANK_1 };
        let mut pawn_move = |from: u8, to: u8, out: &mut Vec<(u8, u8, u8)>| {
            if bit(to) & last != 0 {
                for promo in [QUEEN, ROOK, BISHOP, KNIGHT] {
                    out.push((from, to, promo as u8));
                }
            } else {
                out.push((from, to, 0));
            }
        };
        for from in squares(self.pieces[us as usize][PAWN]) {
            for to in squares(attacks::pawn_attacks(color_of(us), sqr(from)).0 & them) {
                pawn_move(from, to, &mut out);
            }
            let (one, start) = if us { (from as i16 + 8, from / 8 == 1) } else { (from as i16 - 8, from / 8 == 6) };
            if !(0..64).contains(&one) || occ & bit(one as u8) != 0 {
                continue;
            }
            pawn_move(from, one as u8, &mut out);
            if start {
                let two = if us { one + 8 } else { one - 8 };
                if occ & bit(two as u8) == 0 {
                    out.push((from, two as u8, 0));
                }
            }
        }
        if let Some(ep) = self.ep {
            for from in squares(self.ep_capturers()) {
                out.push((from, ep, 0));
            }
        }
        out
    }

    /// python-chess `push` from a FEN-parsed (stackless) board.
    fn push(&self, (from, to, promo): (u8, u8, u8)) -> Pos {
        let mut b = self.clone();
        let us = self.turn;
        let old_ep = self.ep;
        b.ep = None;
        b.halfmove += 1;
        if !us {
            b.fullmove += 1;
        }
        let (_, role) = self.piece_at(from).expect("pseudo-legal move from an empty square");
        // _to_chess960: the FoW castle e1g1/e1c1 becomes king-takes-own-rook.
        let mut to960 = to;
        if role == KING {
            let kings = self.pieces[0][KING] | self.pieces[1][KING];
            for (e, g, c, h, a) in [(4u8, 6u8, 2u8, 7u8, 0u8), (60, 62, 58, 63, 56)] {
                if from == e && kings & bit(e) != 0 {
                    let rooks = self.pieces[0][ROOK] | self.pieces[1][ROOK];
                    if to == g && rooks & bit(g) == 0 {
                        to960 = h;
                    } else if to == c && rooks & bit(c) == 0 {
                        to960 = a;
                    }
                }
            }
        }
        let touched = bit(from) ^ bit(to960);
        let pawns = self.pieces[0][PAWN] | self.pieces[1][PAWN];
        if touched & pawns != 0 || touched & self.occ_co(!us) != 0 {
            b.halfmove = 0;
        }
        b.remove(from);
        let captured = b.piece_at(to960).map(|(_, r)| r);
        b.rights &= !bit(to960) & !bit(from);
        if role == KING {
            b.rights &= if us { !RANK_1 } else { !RANK_8 };
        } else if captured == Some(KING) {
            if us && to960 / 8 == 7 {
                b.rights &= !RANK_8;
            } else if !us && to960 / 8 == 0 {
                b.rights &= !RANK_1;
            }
        }
        let mut piece = role;
        if role == PAWN {
            let diff = to960 as i16 - from as i16;
            if diff == 16 && from / 8 == 1 {
                b.ep = Some(from + 8);
            } else if diff == -16 && from / 8 == 6 {
                b.ep = Some(from - 8);
            } else if Some(to960) == old_ep && (diff.abs() == 7 || diff.abs() == 9) && captured.is_none() {
                let cap = if us { to960 - 8 } else { to960 + 8 };
                b.remove(cap);
            }
        }
        if promo != 0 {
            piece = promo as usize;
        }
        let castling = piece == KING && b.occ_co(us) & bit(to960) != 0;
        if castling {
            let a_side = to960 % 8 < from % 8;
            b.remove(to960);
            let base = if us { 0 } else { 56 };
            if a_side {
                b.set(base + 2, us, KING);
                b.set(base + 3, us, ROOK);
            } else {
                b.set(base + 6, us, KING);
                b.set(base + 5, us, ROOK);
            }
        } else {
            b.set(to960, us, piece);
        }
        b.turn = !us;
        b
    }

    fn placement(&self) -> String {
        let mut chars = [b'1'; 64];
        for c in [true, false] {
            for r in 0..6 {
                for sq in squares(self.pieces[c as usize][r]) {
                    chars[sq as usize] = if c { SYMBOLS[r].to_ascii_uppercase() } else { SYMBOLS[r] };
                }
            }
        }
        let mut out = String::with_capacity(72);
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                let ch = chars[rank * 8 + file];
                if ch == b'1' {
                    empty += 1;
                } else {
                    if empty > 0 {
                        out.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    out.push(ch as char);
                }
            }
            if empty > 0 {
                out.push((b'0' + empty) as char);
            }
            if rank > 0 {
                out.push('/');
            }
        }
        out
    }

    /// python-chess `castling_xfen` over the child's raw rights (corner rooks only).
    fn castling_xfen(&self) -> String {
        let mut s = String::new();
        for (c, rank, h, a) in [(true, RANK_1, 7u8, 0u8), (false, RANK_8, 63, 56)] {
            let Some(king) = self.king(c) else { continue };
            let rights = self.rights & rank;
            let king_file = king % 8;
            for sq in [h, a] {
                if rights & bit(sq) == 0 {
                    continue;
                }
                let rook_file = sq % 8;
                let a_side = rook_file < king_file;
                let others = self.pieces[c as usize][ROOK] & rank & !bit(sq);
                let ch = if squares(others).any(|o| ((o % 8) < rook_file) == a_side) {
                    (b'a' + rook_file) as char
                } else if a_side {
                    'q'
                } else {
                    'k'
                };
                s.push(if c { ch.to_ascii_uppercase() } else { ch });
            }
        }
        if s.is_empty() { "-".into() } else { s }
    }

    /// analysis.obscuro_state_belief._visible_mask.
    fn visible(&self, side: bool) -> u64 {
        let own = self.occ_co(side);
        let opp = self.occ_co(!side);
        let occ = own | opp;
        let pawns = self.pieces[side as usize][PAWN];
        let mut vis = own;
        for r in KNIGHT..=KING {
            for sq in squares(self.pieces[side as usize][r]) {
                vis |= self.attacks(side, r, sq, occ);
            }
        }
        let atk;
        if side {
            let single = (pawns << 8) & !occ;
            vis |= single | (((single & (0xffu64 << 16)) << 8) & !occ);
            atk = ((pawns & !FILE_A) << 7) | ((pawns & !FILE_H) << 9);
        } else {
            let single = (pawns >> 8) & !occ;
            vis |= single | (((single & (0xffu64 << 40)) >> 8) & !occ);
            atk = ((pawns & !FILE_H) >> 7) | ((pawns & !FILE_A) >> 9);
        }
        vis |= atk & opp;
        if side == self.turn {
            if let Some(ep) = self.ep {
                if self.ep_capturers() != 0 {
                    vis |= bit(ep);
                    vis |= bit(if side { ep - 8 } else { ep + 8 });
                }
            }
        }
        vis
    }

    fn observation(&self, side: bool) -> String {
        let vis = self.visible(side);
        let mut chars = [b'?'; 64];
        for sq in squares(vis) {
            chars[sq as usize] = b'-';
        }
        for c in [true, false] {
            for r in 0..6 {
                for sq in squares(self.pieces[c as usize][r] & vis) {
                    chars[sq as usize] = if c { SYMBOLS[r].to_ascii_uppercase() } else { SYMBOLS[r] };
                }
            }
        }
        String::from_utf8(chars.to_vec()).unwrap()
    }
}

fn parse_fen(fen: &str) -> PyResult<Pos> {
    let bad = || PyValueError::new_err(format!("bad FEN: {fen}"));
    let parts: Vec<&str> = fen.split(' ').collect();
    if parts.len() != 6 {
        return Err(bad());
    }
    let mut pos = Pos { pieces: [[0; 6]; 2], turn: true, rights: 0, ep: None, halfmove: 0, fullmove: 1 };
    let ranks: Vec<&str> = parts[0].split('/').collect();
    if ranks.len() != 8 {
        return Err(bad());
    }
    for (i, row) in ranks.iter().enumerate() {
        let rank = 7 - i as u8;
        let mut file = 0u8;
        for ch in row.bytes() {
            if ch.is_ascii_digit() {
                file += ch - b'0';
            } else {
                let r = SYMBOLS.iter().position(|&s| s == ch.to_ascii_lowercase()).ok_or_else(bad)?;
                if file > 7 {
                    return Err(bad());
                }
                pos.pieces[ch.is_ascii_uppercase() as usize][r] |= bit(rank * 8 + file);
                file += 1;
            }
        }
        if file != 8 {
            return Err(bad());
        }
    }
    pos.turn = match parts[1] { "w" => true, "b" => false, _ => return Err(bad()) };
    // set_fen + clean_castling_rights (standard chess): a flag survives only
    // with its own rook on the corner and its own king on e1/e8.
    if parts[2] != "-" {
        for ch in parts[2].chars() {
            let (c, corner, e) = match ch {
                'K' => (true, 7u8, 4u8),
                'Q' => (true, 0, 4),
                'k' => (false, 63, 60),
                'q' => (false, 56, 60),
                _ => return Err(bad()),
            };
            if pos.pieces[c as usize][ROOK] & bit(corner) != 0 && pos.pieces[c as usize][KING] & bit(e) != 0 {
                pos.rights |= bit(corner);
            }
        }
    }
    if parts[3] != "-" {
        let b = parts[3].as_bytes();
        if b.len() != 2 || !(b'a'..=b'h').contains(&b[0]) || !(b'1'..=b'8').contains(&b[1]) {
            return Err(bad());
        }
        pos.ep = Some((b[1] - b'1') * 8 + (b[0] - b'a'));
    }
    pos.halfmove = parts[4].parse().map_err(|_| bad())?;
    pos.fullmove = parts[5].parse().map_err(|_| bad())?;
    Ok(pos)
}

fn uci(from: u8, to: u8, promo: u8) -> String {
    let mut s = String::with_capacity(5);
    for sq in [from, to] {
        s.push((b'a' + sq % 8) as char);
        s.push((b'1' + sq / 8) as char);
    }
    if promo != 0 {
        s.push(SYMBOLS[promo as usize] as char);
    }
    s
}

/// One child per FoW move of `fen`, sorted by UCI:
/// (uci, child_fen, placement, turn, raw_castling_rights, key_ep,
///  obs_white, obs_black, king_capturable, halfmove, has_moves).
/// `king_capturable` is referee.outcome's first test (the mover's king is
/// missing or attacked); repetition and the 50-move rule stay with the caller.
/// One child of a FoW position, as `obscuro_children` returns it.
pub(crate) struct ChildInfo {
    pub uci: String,
    pub fen: String,
    pub placement: String,
    pub turn: bool,
    pub rights: u64,
    pub key_ep: Option<u8>,
    pub obs_white: String,
    pub obs_black: String,
    pub king_capturable: bool,
    pub halfmove: u32,
    pub has_moves: bool,
}

/// All children of `fen`, sorted by UCI (same fields as `obscuro_children`).
pub(crate) fn children_of(fen: &str) -> Result<Vec<ChildInfo>, String> {
    let parent = parse_fen(fen).map_err(|_| format!("bad FEN: {fen}"))?;
    let mut out: Vec<ChildInfo> = parent
        .pseudo_moves()
        .into_iter()
        .map(|m| {
            let b = parent.push(m);
            let placement = b.placement();
            let key_ep = if b.ep_capturers() != 0 { b.ep } else { None };
            let ep = match b.ep {
                Some(e) => uci(e, e, 0)[..2].to_string(),
                None => "-".into(),
            };
            let fen = format!(
                "{} {} {} {} {} {}",
                placement,
                if b.turn { 'w' } else { 'b' },
                b.castling_xfen(),
                ep,
                b.halfmove,
                b.fullmove
            );
            let mover = !b.turn;
            let king_capturable = match b.king(mover) {
                None => true,
                Some(k) => b.attacked_by(b.turn, k),
            };
            ChildInfo {
                uci: uci(m.0, m.1, m.2),
                fen,
                placement,
                turn: b.turn,
                rights: b.rights,
                key_ep,
                obs_white: b.observation(true),
                obs_black: b.observation(false),
                king_capturable,
                halfmove: b.halfmove,
                has_moves: !b.pseudo_moves().is_empty(),
            }
        })
        .collect();
    out.sort_by(|a, b| a.uci.cmp(&b.uci));
    Ok(out)
}

#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn obscuro_children(
    py: Python<'_>,
    fen: &str,
) -> PyResult<Vec<(String, String, String, bool, u64, Option<u8>, String, String, bool, u32, bool)>> {
    let out = py.detach(|| children_of(fen)).map_err(PyValueError::new_err)?;
    Ok(out
        .into_iter()
        .map(|c| (c.uci, c.fen, c.placement, c.turn, c.rights, c.key_ep, c.obs_white, c.obs_black,
                  c.king_capturable, c.halfmove, c.has_moves))
        .collect())
}
