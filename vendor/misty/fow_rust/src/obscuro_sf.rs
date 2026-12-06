//! Native SF14 depth-1 leaf evaluator for the Obscuro reproduction.
//!
//! Mirrors, step for step, `analysis.obscuro_chess_eval.ChessEvaluator`
//! (`children_for` / `__call__`) on top of Misty's lean UCI client
//! (`_FaithfulUCIClient` + `StockfishLeafEval`):
//!
//! * the same command stream (uci / Hash / Threads / ucinewgame / isready,
//!   then `setoption name EvalFile`, MultiPV re-sent only when it changes,
//!   `position startpos|fen`, `go depth 1 movetime 500`), so Stockfish's
//!   transposition table evolves identically for the same query sequence;
//! * the same parse (last scored `info` line per multipv index, first PV move);
//! * python-chess `Board.is_valid()` (status() == VALID) to decide fallbacks;
//! * the same value transform (mate -> +-(10000 - n), side-to-move POV flipped
//!   to the perspective, tanh(cp / 600)) and the explicit material fallback;
//! * the FoW castling child re-query (orthodox SF omits castling through check);
//! * the children/eval caches keyed by (EPD with legal en passant, perspective).
//!
//! Differential tests against the Python evaluator live in
//! `analysis/test_obscuro_perf_equivalence.py`.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use shakmaty::fen::Fen;
use shakmaty::{attacks, CastlingMode, Chess, EnPassantMode, Position, Square};

const MATE_SCORE_CP: i64 = 10_000;
const TANH_SCALE_CP: f64 = 600.0;
const STARTING_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const RANK_1: u64 = 0xff;
const RANK_8: u64 = 0xff << 56;

// ---------------------------------------------------------------------------
// Minimal FEN board with python-chess semantics for status().

#[derive(Clone)]
pub(crate) struct VBoard {
    // [color][role]: color 1 = white; role 0..6 = P N B R Q K
    pub(crate) pieces: [[u64; 6]; 2],
    pub(crate) turn: bool,
    castling: u64,
    ep: Option<u8>,
    fields: Vec<String>,
}

fn bit(sq: u8) -> u64 {
    1u64 << sq
}
fn sq(s: u8) -> Square {
    Square::new(s as u32)
}
fn lsb(b: u64) -> i32 {
    if b == 0 { -1 } else { b.trailing_zeros() as i32 }
}
fn msb(b: u64) -> i32 {
    if b == 0 { -1 } else { 63 - b.leading_zeros() as i32 }
}

impl VBoard {
    pub(crate) fn parse(fen: &str) -> Option<VBoard> {
        let fields: Vec<String> = fen.split_whitespace().map(|s| s.to_string()).collect();
        if fields.len() < 4 {
            return None;
        }
        let mut b = VBoard { pieces: [[0; 6]; 2], turn: true, castling: 0, ep: None, fields: fields.clone() };
        let ranks: Vec<&str> = fields[0].split('/').collect();
        if ranks.len() != 8 {
            return None;
        }
        for (i, row) in ranks.iter().enumerate() {
            let rank = 7 - i as u8;
            let mut file = 0u8;
            for ch in row.bytes() {
                if ch.is_ascii_digit() {
                    file += ch - b'0';
                } else {
                    let r = b"pnbrqk".iter().position(|&s| s == ch.to_ascii_lowercase())?;
                    if file > 7 {
                        return None;
                    }
                    b.pieces[ch.is_ascii_uppercase() as usize][r] |= bit(rank * 8 + file);
                    file += 1;
                }
            }
        }
        b.turn = fields[1] == "w";
        // python-chess set_castling_fen (standard chess, no promoted pieces).
        if fields[2] != "-" {
            for ch in fields[2].chars() {
                let color = ch.is_ascii_uppercase();
                let backrank = if color { RANK_1 } else { RANK_8 };
                let rooks = b.pieces[color as usize][3] & backrank;
                let king = b.king(color).map(|k| k as i32);
                match ch.to_ascii_lowercase() {
                    'q' => {
                        if king.is_some() && lsb(rooks) < king.unwrap() {
                            b.castling |= rooks & rooks.wrapping_neg();
                        } else {
                            b.castling |= 0x0101_0101_0101_0101 & backrank;
                        }
                    }
                    'k' => {
                        let rook = msb(rooks);
                        if king.is_some() && king.unwrap() < rook {
                            b.castling |= bit(rook as u8);
                        } else {
                            b.castling |= (0x0101_0101_0101_0101u64 << 7) & backrank;
                        }
                    }
                    _ => return None,
                }
            }
        }
        if fields[3] != "-" {
            let s = fields[3].as_bytes();
            if s.len() != 2 {
                return None;
            }
            b.ep = Some((s[1] - b'1') * 8 + (s[0] - b'a'));
        }
        Some(b)
    }
    fn occ_co(&self, c: bool) -> u64 {
        self.pieces[c as usize].iter().fold(0, |a, x| a | x)
    }
    fn occupied(&self) -> u64 {
        self.occ_co(true) | self.occ_co(false)
    }
    fn role_bb(&self, r: usize) -> u64 {
        self.pieces[0][r] | self.pieces[1][r]
    }
    fn king(&self, c: bool) -> Option<u8> {
        let k = self.pieces[c as usize][5];
        if k == 0 { None } else { Some(msb(k) as u8) }
    }
    /// python-chess _attackers_mask(color, square, occupied).
    fn attackers(&self, color: bool, s: u8, occupied: u64) -> u64 {
        let o = shakmaty::Bitboard(occupied);
        let qr = self.role_bb(4) | self.role_bb(3);
        let qb = self.role_bb(4) | self.role_bb(2);
        let a = (attacks::king_attacks(sq(s)).0 & self.role_bb(5))
            | (attacks::knight_attacks(sq(s)).0 & self.role_bb(1))
            | (attacks::rook_attacks(sq(s), o).0 & qr)
            | (attacks::bishop_attacks(sq(s), o).0 & qb)
            | (attacks::pawn_attacks(if color { shakmaty::Color::Black } else { shakmaty::Color::White }, sq(s)).0
                & self.role_bb(0));
        a & self.occ_co(color)
    }
    fn clean_castling(&self) -> u64 {
        let castling = self.castling & self.role_bb(3);
        let mut w = castling & RANK_1 & self.occ_co(true);
        let mut bl = castling & RANK_8 & self.occ_co(false);
        w &= bit(0) | bit(7);
        bl &= bit(56) | bit(63);
        if self.occ_co(true) & self.role_bb(5) & bit(4) == 0 {
            w = 0;
        }
        if self.occ_co(false) & self.role_bb(5) & bit(60) == 0 {
            bl = 0;
        }
        w | bl
    }
    fn valid_ep(&self) -> Option<u8> {
        let ep = match self.ep {
            Some(e) if e != 0 => e,
            _ => return None,
        };
        let (ep_rank, pawn_mask, seventh) = if self.turn {
            (5, bit(ep) >> 8, bit(ep) << 8)
        } else {
            (2, bit(ep) << 8, bit(ep) >> 8)
        };
        if ep / 8 != ep_rank {
            return None;
        }
        if self.role_bb(0) & self.occ_co(!self.turn) & pawn_mask == 0 {
            return None;
        }
        if self.occupied() & bit(ep) != 0 {
            return None;
        }
        if self.occupied() & seventh != 0 {
            return None;
        }
        Some(ep)
    }
    /// python-chess Board.is_valid() for a stackless FEN board.
    pub(crate) fn is_valid(&self) -> bool {
        let occ = self.occupied();
        let kings = self.role_bb(5);
        if occ == 0 || self.occ_co(true) & kings == 0 || self.occ_co(false) & kings == 0 {
            return false;
        }
        if (occ & kings).count_ones() > 2
            || self.occ_co(true).count_ones() > 16
            || self.occ_co(false).count_ones() > 16
            || (self.occ_co(true) & self.role_bb(0)).count_ones() > 8
            || (self.occ_co(false) & self.role_bb(0)).count_ones() > 8
            || self.role_bb(0) & (RANK_1 | RANK_8) != 0
        {
            return false;
        }
        if self.castling != self.clean_castling() {
            return false;
        }
        let valid_ep = self.valid_ep();
        if self.ep.filter(|&e| e != 0) != valid_ep {
            // python: ep_square != _valid_ep_square(); ep 0 (a1) reads as None.
            if !(self.ep == Some(0) && valid_ep.is_none()) {
                return false;
            }
        }
        // was_into_check
        if let Some(k) = self.king(!self.turn) {
            if self.attackers(self.turn, k, occ) != 0 {
                return false;
            }
        }
        let checkers = match self.king(self.turn) {
            Some(k) => self.attackers(!self.turn, k, occ),
            None => 0,
        };
        let our_kings = kings & self.occ_co(self.turn);
        if checkers != 0 {
            if checkers.count_ones() > 2 {
                return false;
            }
            if let Some(v) = valid_ep {
                let pushed_to = v ^ 8;
                let pushed_from = v ^ 24;
                let occupied_before = (occ & !bit(pushed_to)) | bit(pushed_from);
                let attacked_for_king = {
                    let mut path = our_kings;
                    let mut any = false;
                    while path != 0 {
                        let s = msb(path) as u8;
                        path &= !bit(s);
                        if self.attackers(!self.turn, s, occupied_before) != 0 {
                            any = true;
                            break;
                        }
                    }
                    any
                };
                if checkers.count_ones() > 1 || (msb(checkers) as u8 != pushed_to && attacked_for_king) {
                    return false;
                }
            } else if checkers.count_ones() == 2 {
                let ray = attacks::ray(sq(lsb(checkers) as u8), sq(msb(checkers) as u8)).0;
                if ray & our_kings != 0 {
                    return false;
                }
            }
        }
        true
    }
    /// Orthodox legal move count (python-chess legal_moves.count()).
    fn legal_count(&self, fen: &str) -> usize {
        match orthodox(fen) {
            Some(pos) => pos.legal_moves().len(),
            None => 0,
        }
    }
    /// python-chess board.epd() key (legal en passant), for the caches.
    fn epd_key(&self, fen: &str) -> String {
        let ep = orthodox(fen)
            .and_then(|p| p.ep_square(EnPassantMode::Legal))
            .map(|s| s.to_string())
            .unwrap_or_else(|| "-".into());
        format!("{} {} {} {}", self.fields[0], self.fields[1], self.fields[2], ep)
    }
    /// python-chess Board.is_castling(move) for a UCI move from this board.
    fn is_castling(&self, uci: &str) -> bool {
        let b = uci.as_bytes();
        if b.len() < 4 {
            return false;
        }
        let from = (b[1] - b'1') * 8 + (b[0] - b'a');
        let to = (b[3] - b'1') * 8 + (b[2] - b'a');
        if self.role_bb(5) & bit(from) == 0 {
            return false;
        }
        let diff = (from % 8) as i32 - (to % 8) as i32;
        diff.abs() > 1 || self.role_bb(3) & self.occ_co(self.turn) & bit(to) != 0
    }
    fn material_value(&self, side: bool) -> f64 {
        const V: [i64; 6] = [100, 320, 330, 500, 900, 0];
        let mut cp = 0i64;
        for c in [true, false] {
            for r in 0..6 {
                let n = self.pieces[c as usize][r].count_ones() as i64;
                cp += if c == side { n * V[r] } else { -n * V[r] };
            }
        }
        (cp as f64 / TANH_SCALE_CP).tanh()
    }
}

fn orthodox(fen: &str) -> Option<Chess> {
    let f = Fen::from_ascii(fen.as_bytes()).ok()?;
    let r: Result<Chess, _> = f.into_position(CastlingMode::Standard);
    match r {
        Ok(p) => Some(p),
        Err(e) => e
            .ignore_invalid_castling_rights()
            .or_else(|e| e.ignore_invalid_ep_square())
            .or_else(|e| e.ignore_too_much_material())
            .or_else(|e| e.ignore_impossible_check())
            .ok(),
    }
}

fn lean_value(kind: &str, val: i64, board_turn: bool, perspective: bool) -> f64 {
    let mut cp = if kind == "mate" {
        if val > 0 { MATE_SCORE_CP - val } else { -MATE_SCORE_CP - val }
    } else {
        val
    };
    if board_turn != perspective {
        cp = -cp;
    }
    (cp as f64 / TANH_SCALE_CP).tanh()
}

// ---------------------------------------------------------------------------
// Lean UCI client (one process per evaluator; not shared across threads).

pub(crate) struct SfProcess {
    child: Child,
    stdin: ChildStdin,
    out: BufReader<ChildStdout>,
    multipv: usize,
    depth: u32,
    movetime: u32,
    pub(crate) name: String,
    /// Commands of the next query, written with its `go` in one write: each
    /// pipe write wakes Stockfish, which is costly under gVisor.
    pending: String,
}

/// Stockfish's MultiPV maximum. It searches min(MultiPV, legal root moves)
/// lines, so a children query asks for every legal move with one fixed
/// setting instead of re-sending the option whenever the move count changes.
const MULTIPV_ALL: usize = 500;

type PerMpv = HashMap<usize, (Option<String>, String, i64)>;

/// Records the score (and first PV move) of one UCI `info` line by MultiPV index.
fn parse_info(l: &str, per: &mut PerMpv) {
    if !l.starts_with("info ") {
        return;
    }
    let t: Vec<&str> = l.split_whitespace().collect();
    let Some(si) = t.iter().position(|&x| x == "score") else { return };
    let (Some(kind), Some(val)) = (t.get(si + 1), t.get(si + 2).and_then(|v| v.parse::<i64>().ok())) else {
        return;
    };
    let mpv = match t.iter().position(|&x| x == "multipv") {
        Some(i) => match t.get(i + 1).and_then(|v| v.parse::<usize>().ok()) {
            Some(v) => v,
            None => return,
        },
        None => 1,
    };
    let mv = match t.iter().position(|&x| x == "pv") {
        Some(i) => match t.get(i + 1) {
            Some(m) => Some(m.to_string()),
            None => return,
        },
        None => None,
    };
    per.insert(mpv, (mv, kind.to_string(), val));
}


impl SfProcess {
    pub(crate) fn start(path: &str, evalfile: Option<&str>, hash_mb: u32, threads: u32) -> Result<SfProcess, String> {
        let mut child = Command::new(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot start stockfish: {e}"))?;
        let stdin = child.stdin.take().unwrap();
        let out = BufReader::with_capacity(1 << 16, child.stdout.take().unwrap());
        let depth = std::env::var("FOW_SF_LEAF_DEPTH").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        let movetime = std::env::var("FOW_SF_LEAF_MOVETIME").ok().and_then(|v| v.parse().ok()).unwrap_or(500);
        let mut c = SfProcess { child, stdin, out, multipv: 1, depth, movetime, name: String::new(), pending: String::new() };
        c.send("uci")?;
        loop {
            let line = c.line()?;
            if let Some(n) = line.strip_prefix("id name ") {
                c.name = n.trim().to_string();
            }
            if line.split_whitespace().next() == Some("uciok") {
                break;
            }
        }
        c.send(&format!("setoption name Hash value {hash_mb}"))?;
        c.send(&format!("setoption name Threads value {threads}"))?;
        c.send("ucinewgame")?;
        c.send("isready")?;
        c.wait("readyok")?;
        if let Some(f) = evalfile {
            c.send(&format!("setoption name EvalFile value {f}"))?;
            c.send("isready")?;
            c.wait("readyok")?;
        }
        Ok(c)
    }
    fn send(&mut self, s: &str) -> Result<(), String> {
        self.stdin.write_all(s.as_bytes()).and_then(|_| self.stdin.write_all(b"\n"))
            .and_then(|_| self.stdin.flush()).map_err(|e| format!("stockfish write: {e}"))
    }
    fn line(&mut self) -> Result<String, String> {
        let mut s = String::new();
        let n = self.out.read_line(&mut s).map_err(|e| format!("stockfish read: {e}"))?;
        if n == 0 {
            return Err("stockfish closed".into());
        }
        Ok(s.trim_end_matches(['\n', '\r']).to_string())
    }
    fn wait(&mut self, token: &str) -> Result<(), String> {
        loop {
            let l = self.line()?;
            if l.split_whitespace().next() == Some(token) {
                return Ok(());
            }
        }
    }
    fn queue(&mut self, s: &str) {
        self.pending.push_str(s);
        self.pending.push('\n');
    }
    fn set_multipv(&mut self, n: usize) -> Result<(), String> {
        if n != self.multipv {
            self.queue(&format!("setoption name MultiPV value {n}"));
            self.multipv = n;
        }
        Ok(())
    }
    fn position(&mut self, fen: &str) -> Result<(), String> {
        if fen == STARTING_FEN {
            self.queue("position startpos");
        } else {
            self.queue(&format!("position fen {fen}"));
        }
        Ok(())
    }
    fn go_read(&mut self) -> Result<PerMpv, String> {
        let cmd = if self.movetime > 0 {
            format!("go depth {} movetime {}", self.depth, self.movetime)
        } else {
            format!("go depth {}", self.depth)
        };
        self.queue(&cmd);
        let batch = std::mem::take(&mut self.pending);
        self.stdin.write_all(batch.as_bytes()).and_then(|_| self.stdin.flush())
            .map_err(|e| format!("stockfish write: {e}"))?;
        let mut per: PerMpv = HashMap::new();
        loop {
            let l = self.line()?;
            if l.starts_with("bestmove") {
                return Ok(per);
            }
            parse_info(&l, &mut per);
        }
    }
    fn query(&mut self, fen: &str, multipv: usize) -> Result<PerMpv, String> {
        self.set_multipv(multipv)?;
        self.position(fen)?;
        self.go_read()
    }
}

impl Drop for SfProcess {
    fn drop(&mut self) {
        let _ = self.send("quit");
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// In-process Stockfish (bots/obscuro_native/stockfish_lib): a private copy of
// libsf.so per engine, because Stockfish keeps its engine in globals. Same
// search and output lines as the UCI process, without pipes or a second
// process (system calls are costly under the arena's gVisor sandbox).

#[cfg_attr(target_os = "linux", link(name = "dl"))]
extern "C" {
    fn dlopen(filename: *const std::os::raw::c_char, flag: std::os::raw::c_int) -> *mut std::os::raw::c_void;
    fn dlsym(handle: *mut std::os::raw::c_void, symbol: *const std::os::raw::c_char) -> *mut std::os::raw::c_void;
    fn dlerror() -> *const std::os::raw::c_char;
}
const RTLD_NOW: std::os::raw::c_int = 2;
#[cfg(target_os = "macos")]
const RTLD_LOCAL: std::os::raw::c_int = 4;
#[cfg(not(target_os = "macos"))]
const RTLD_LOCAL: std::os::raw::c_int = 0;

type SfInitFn = unsafe extern "C" fn(*const std::os::raw::c_char, i32, *const std::os::raw::c_char) -> i32;
type SfGoFn = unsafe extern "C" fn(*const std::os::raw::c_char, i32, i32, *mut u8, i32) -> i32;

pub(crate) struct SfLib {
    go: SfGoFn,
    depth: u32,
    buf: Vec<u8>,
    slot: usize,
}

// The library copy belongs to this engine alone; it is used by one thread at a time.
unsafe impl Send for SfLib {}

/// Library copies in use: an engine takes the lowest free slot and returns it
/// when dropped, so a later engine reuses that copy (after `ucinewgame`).
static LIB_SLOTS: std::sync::Mutex<Vec<bool>> = std::sync::Mutex::new(Vec::new());

fn take_slot() -> usize {
    let mut v = LIB_SLOTS.lock().unwrap();
    let k = v.iter().position(|used| !used).unwrap_or(v.len());
    if k == v.len() {
        v.push(true);
    } else {
        v[k] = true;
    }
    k
}

impl Drop for SfLib {
    fn drop(&mut self) {
        if let Some(used) = LIB_SLOTS.lock().unwrap().get_mut(self.slot) {
            *used = false;
        }
    }
}

/// dlopen with RTLD_LOCAL; Err carries dlerror().
fn open_local(path: &std::path::Path) -> Result<*mut std::os::raw::c_void, String> {
    let c = std::ffi::CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
    let handle = unsafe { dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
    if handle.is_null() {
        let err = unsafe { std::ffi::CStr::from_ptr(dlerror()) }.to_string_lossy().into_owned();
        return Err(format!("{}: {err}", path.display()));
    }
    Ok(handle)
}

impl SfLib {
    /// Each distinct file dlopen'ed gets its own Stockfish globals. Slot k
    /// uses `libsf-k.so` made by build.sh beside `libsf.so`; failing that, a
    /// copy beside it or in the temp directory (removed once mapped). Some
    /// sandboxes mount /tmp noexec, and the runtime directory may be
    /// read-only, hence the build-time copies.
    fn start(lib: &std::path::Path, binary: &str, evalfile: Option<&str>, hash_mb: u32) -> Result<SfLib, String> {
        use std::ffi::CString;
        let k = take_slot();
        let mut errors = Vec::new();
        let mut handle = None;
        let prebuilt = lib.with_file_name(format!("libsf-{k}.so"));
        if prebuilt.exists() {
            match open_local(&prebuilt) {
                Ok(h) => handle = Some(h),
                Err(e) => errors.push(e),
            }
        }
        if handle.is_none() {
            let name = format!("obscuro-libsf-{}-{}.so", std::process::id(), k);
            for copy in [lib.with_file_name(&name), std::env::temp_dir().join(&name)] {
                if let Err(e) = std::fs::copy(lib, &copy) {
                    errors.push(format!("copy to {}: {e}", copy.display()));
                    continue;
                }
                let r = open_local(&copy);
                let _ = std::fs::remove_file(&copy);
                match r {
                    Ok(h) => {
                        handle = Some(h);
                        break;
                    }
                    Err(e) => errors.push(e),
                }
            }
        }
        let release = |e: String| {
            if let Some(used) = LIB_SLOTS.lock().unwrap().get_mut(k) {
                *used = false;
            }
            e
        };
        let Some(handle) = handle else {
            return Err(release(format!("cannot load in-process stockfish: {}", errors.join("; "))));
        };
        let sym = |name: &str| -> Result<*mut std::os::raw::c_void, String> {
            let n = CString::new(name).unwrap();
            let p = unsafe { dlsym(handle, n.as_ptr()) };
            if p.is_null() { Err(format!("{name} missing in {}", lib.display())) } else { Ok(p) }
        };
        let init: SfInitFn = unsafe { std::mem::transmute(sym("sf_init").map_err(release)?) };
        let newgame: unsafe extern "C" fn() = unsafe { std::mem::transmute(sym("sf_newgame").map_err(release)?) };
        let go: SfGoFn = unsafe { std::mem::transmute(sym("sf_go").map_err(release)?) };
        let ef = CString::new(evalfile.unwrap_or("")).unwrap();
        let a0 = CString::new(binary).unwrap();
        if unsafe { init(ef.as_ptr(), hash_mb as i32, a0.as_ptr()) } != 0 {
            return Err(release("in-process stockfish: network not loaded".into()));
        }
        // A reused copy starts like a fresh process (empty hash table).
        unsafe { newgame() };
        let depth = std::env::var("FOW_SF_LEAF_DEPTH").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        Ok(SfLib { go, depth, buf: vec![0u8; 1 << 16], slot: k })
    }
    fn query(&mut self, fen: &str, multipv: usize) -> Result<PerMpv, String> {
        let f = std::ffi::CString::new(fen).map_err(|_| "bad FEN".to_string())?;
        loop {
            let n = unsafe { (self.go)(f.as_ptr(), multipv as i32, self.depth as i32, self.buf.as_mut_ptr(), self.buf.len() as i32) };
            if n < -1 {
                self.buf.resize((-n) as usize, 0);
                continue;
            }
            if n < 0 {
                return Err("in-process stockfish not initialised".into());
            }
            let text = std::str::from_utf8(&self.buf[..n as usize]).map_err(|e| e.to_string())?;
            let mut per: PerMpv = HashMap::new();
            for l in text.lines() {
                parse_info(l, &mut per);
            }
            return Ok(per);
        }
    }
}

/// The leaf engine: the in-process library when `libsf.so` sits next to the
/// Stockfish binary (unless OBSCURO_SF_INPROC=0), else the UCI process.
pub(crate) enum SfClient {
    Process(SfProcess),
    Lib(SfLib, String),
}

impl SfClient {
    pub(crate) fn start(path: &str, evalfile: Option<&str>, hash_mb: u32, threads: u32) -> Result<SfClient, String> {
        let lib = std::path::Path::new(path).with_file_name(if cfg!(target_os = "macos") { "libsf.dylib" } else { "libsf.so" });
        let lib = if lib.exists() { lib } else { std::path::Path::new(path).with_file_name("libsf.so") };
        if lib.exists() && threads == 1 && std::env::var("OBSCURO_SF_INPROC").map_or(true, |v| v != "0") {
            match SfLib::start(&lib, path, evalfile, hash_mb) {
                Ok(l) => return Ok(SfClient::Lib(l, "Stockfish 14 (in-process)".into())),
                // Same engine as a process: slower in a sandbox, never wrong.
                Err(e) => eprintln!("[obscuro] {e}; using the Stockfish process instead"),
            }
        }
        Ok(SfClient::Process(SfProcess::start(path, evalfile, hash_mb, threads)?))
    }
    pub(crate) fn name(&self) -> &str {
        match self {
            SfClient::Process(p) => &p.name,
            SfClient::Lib(_, n) => n,
        }
    }
    fn query(&mut self, fen: &str, multipv: usize) -> Result<PerMpv, String> {
        match self {
            SfClient::Process(p) => p.query(fen, multipv),
            SfClient::Lib(l, _) => l.query(fen, multipv),
        }
    }
    fn children_eval(&mut self, fen: &str, n: usize) -> Result<HashMap<String, (String, i64)>, String> {
        let per = self.query(fen, if n <= MULTIPV_ALL { MULTIPV_ALL } else { n })?;
        Ok(per.into_values().filter_map(|(m, k, v)| m.map(|m| (m, (k, v)))).collect())
    }
    fn single_eval(&mut self, fen: &str) -> Result<Option<(String, i64)>, String> {
        let per = self.query(fen, 1)?;
        if per.is_empty() {
            return Ok(None);
        }
        let e = per.get(&1).cloned().unwrap_or_else(|| {
            let k = *per.keys().max().unwrap();
            per[&k].clone()
        });
        Ok(Some((e.1, e.2)))
    }
}

// ---------------------------------------------------------------------------
// ChessEvaluator semantics.

pub(crate) struct SfEval {
    client: SfClient,
    material_fallback: bool,
    children_cache: HashMap<(String, bool), HashMap<String, f64>>,
    eval_cache: HashMap<(String, bool), f64>,
    /// Entries per cache before it is cleared; 0 = unbounded (the default).
    /// Set with OBSCURO_SF_CACHE_ENTRIES to bound a long game's memory.
    cache_cap: usize,
    pub(crate) batch_count: u64,
    pub(crate) fallback_count: u64,
    pub(crate) castling_child_queries: u64,
    pub(crate) upstream_failures: u64,
    /// Wall seconds inside Stockfish round trips (telemetry only).
    pub(crate) sf_seconds: f64,
}

impl SfEval {
    pub(crate) fn new(path: &str, evalfile: Option<&str>, material_fallback: bool) -> Result<SfEval, String> {
        let client = SfClient::start(path, evalfile, 1, 1)?;
        Ok(SfEval {
            client,
            material_fallback,
            children_cache: HashMap::new(),
            eval_cache: HashMap::new(),
            cache_cap: std::env::var("OBSCURO_SF_CACHE_ENTRIES").ok()
                .and_then(|v| v.parse().ok()).unwrap_or(0),
            batch_count: 0,
            fallback_count: 0,
            castling_child_queries: 0,
            upstream_failures: 0,
            sf_seconds: 0.0,
        })
    }

    /// StockfishLeafEval._evaluate_children (lean path).
    fn evaluate_children(&mut self, board: &VBoard, fen: &str, perspective: bool) -> Result<HashMap<String, f64>, String> {
        if !board.is_valid() {
            self.upstream_failures += 1;
            return Ok(HashMap::new());
        }
        let n = board.legal_count(fen);
        if n == 0 {
            return Ok(HashMap::new());
        }
        let key = (board.epd_key(fen), perspective);
        if let Some(c) = self.children_cache.get(&key) {
            return Ok(c.clone());
        }
        let t = crate::fastclock::FastInstant::now();
        let raw = self.client.children_eval(&fen_for_uci(fen), n);
        self.sf_seconds += t.secs();
        let raw = raw?;
        let out: HashMap<String, f64> = raw
            .into_iter()
            .map(|(m, (k, v))| (m, lean_value(&k, v, board.turn, perspective)))
            .collect();
        if self.cache_cap > 0 && self.children_cache.len() >= self.cache_cap {
            self.children_cache.clear();
        }
        self.children_cache.insert(key, out.clone());
        Ok(out)
    }

    /// StockfishLeafEval._evaluate (lean path) for a valid board.
    fn evaluate(&mut self, board: &VBoard, fen: &str, perspective: bool) -> Result<f64, String> {
        let key = (board.epd_key(fen), perspective);
        if let Some(v) = self.eval_cache.get(&key) {
            return Ok(*v);
        }
        let t = crate::fastclock::FastInstant::now();
        let single = self.client.single_eval(&fen_for_uci(fen));
        self.sf_seconds += t.secs();
        let v = match single? {
            None => 0.0,
            Some((k, val)) => lean_value(&k, val, board.turn, perspective),
        };
        if self.cache_cap > 0 && self.eval_cache.len() >= self.cache_cap {
            self.eval_cache.clear();
        }
        self.eval_cache.insert(key, v);
        Ok(v)
    }

    fn fallback(&mut self, board: &VBoard, side: bool) -> Result<f64, String> {
        if !self.material_fallback {
            return Err("SF14 has no score for FoW child; explicit material fallback opt-in required".into());
        }
        self.fallback_count += 1;
        Ok(board.material_value(side))
    }

    /// ChessEvaluator.children_for: values for the caller's nonterminal children.
    pub(crate) fn children_for(&mut self, parent_fen: &str, side: bool, children: &[(String, String)]) -> Result<Vec<f64>, String> {
        self.batch_count += 1;
        let parent = VBoard::parse(parent_fen).ok_or("bad parent FEN")?;
        let raw = self.evaluate_children(&parent, parent_fen, side)?;
        let mut out = Vec::with_capacity(children.len());
        for (uci, child_fen) in children {
            if let Some(v) = raw.get(uci) {
                out.push(*v);
                continue;
            }
            let child = VBoard::parse(child_fen).ok_or("bad child FEN")?;
            if parent.is_castling(uci) && child.is_valid() {
                self.castling_child_queries += 1;
                out.push(self.evaluate(&child, child_fen, side)?);
            } else {
                out.push(self.fallback(&child, side)?);
            }
        }
        Ok(out)
    }

    /// ChessEvaluator.__call__ (single-position root evaluation).
    pub(crate) fn value(&mut self, fen: &str, side: bool) -> Result<f64, String> {
        let b = VBoard::parse(fen).ok_or("bad FEN")?;
        if !b.is_valid() {
            return self.fallback(&b, side);
        }
        self.evaluate(&b, fen, side)
    }
}

/// python-chess sends fen(en_passant="fen"): the raw ep square as stored. Our
/// FENs already carry the raw square, so they pass through unchanged.
fn fen_for_uci(fen: &str) -> String {
    fen.to_string()
}

// ---------------------------------------------------------------------------
// Python surface (for differential tests and the Python expander path).

#[pyclass(unsendable)]
pub struct ObscuroSfEvaluator {
    pub(crate) inner: Option<SfEval>,
}

#[pymethods]
impl ObscuroSfEvaluator {
    #[new]
    #[pyo3(signature = (path, evalfile=None, material_fallback=false))]
    fn new(path: &str, evalfile: Option<&str>, material_fallback: bool) -> PyResult<Self> {
        let inner = SfEval::new(path, evalfile, material_fallback).map_err(PyRuntimeError::new_err)?;
        Ok(ObscuroSfEvaluator { inner: Some(inner) })
    }

    fn name(&self) -> String {
        self.inner.as_ref().map(|e| e.client.name().to_string()).unwrap_or_default()
    }

    fn children_for(&mut self, py: Python<'_>, parent_fen: &str, side: bool, children: Vec<(String, String)>) -> PyResult<Vec<f64>> {
        let e = self.inner.as_mut().ok_or_else(|| PyValueError::new_err("closed"))?;
        let r = py.detach(|| e.children_for(parent_fen, side, &children));
        r.map_err(PyRuntimeError::new_err)
    }

    fn value(&mut self, py: Python<'_>, fen: &str, side: bool) -> PyResult<f64> {
        let e = self.inner.as_mut().ok_or_else(|| PyValueError::new_err("closed"))?;
        let r = py.detach(|| e.value(fen, side));
        r.map_err(PyRuntimeError::new_err)
    }

    fn counters(&self) -> (u64, u64, u64, u64) {
        self.inner.as_ref().map(|e| (e.batch_count, e.fallback_count, e.castling_child_queries, e.upstream_failures))
            .unwrap_or_default()
    }

    fn close(&mut self) {
        self.inner = None;
    }
}

#[pyfunction]
pub fn python_chess_is_valid(fen: &str) -> bool {
    VBoard::parse(fen).map(|b| b.is_valid()).unwrap_or(false)
}
