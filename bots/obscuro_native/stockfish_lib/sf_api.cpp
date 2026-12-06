// In-process Stockfish 14 for Obscuro's leaf evaluator (GPL-3.0, as Stockfish).
//
// Built into libsf.so next to the stock sources (see make_submission.py and
// build.sh). Stockfish keeps its engine in globals, so the caller loads one
// private copy of the library per engine (RTLD_LOCAL); every object file is
// compiled with hidden visibility, so each copy binds only to its own globals.
//
// sf_go runs the same search as `position fen F` + `go depth D` over UCI, but on
// the caller's thread (ThreadPool::start_thinking with InlineSearch set calls
// MainThread::search directly), and returns the final `info` lines that UCI
// would have printed last for each PV, instead of writing them to a pipe.
#include <cstring>
#include <iostream>
#include <sstream>
#include <streambuf>
#include <string>

#include "bitboard.h"
#include "endgame.h"
#include "evaluate.h"
#include "misc.h"
#include "position.h"
#include "psqt.h"
#include "search.h"
#include "thread.h"
#include "tt.h"
#include "uci.h"
#include "syzygy/tbprobe.h"

using namespace Stockfish;

namespace {

struct NullBuf : std::streambuf {
  int overflow(int c) override { return c; }
  std::streamsize xsputn(const char*, std::streamsize n) override { return n; }
};
NullBuf nullbuf;
bool ready = false;
int current_multipv = 1;

int copy_out(const std::string& s, char* out, int cap) {
  if (int(s.size()) + 1 > cap)
      return -int(s.size()) - 1;
  std::memcpy(out, s.c_str(), s.size() + 1);
  return int(s.size());
}

} // namespace

extern "C" __attribute__((visibility("default")))
int sf_init(const char* evalfile, int hash_mb, const char* argv0) {
  if (ready)
      return 0;
  // UCI output (info lines, bestmove) is not wanted in-process. std::cout is
  // shared with the host process, which does not use it.
  std::cout.rdbuf(&nullbuf);
  // argv0 places the binary directory, where Stockfish looks for its network
  // when evalfile is empty.
  std::string a0 = argv0 && *argv0 ? argv0 : "stockfish";
  char* argv[] = {a0.data(), nullptr};
  CommandLine::init(1, argv);
  UCI::init(Options);
  Tune::init();
  PSQT::init();
  Bitboards::init();
  Position::init();
  Bitbases::init();
  Endgames::init();
  Threads.set(1);
  Options["Hash"] = std::to_string(hash_mb);
  Search::clear();
  if (evalfile && *evalfile)
      Options["EvalFile"] = std::string(evalfile);
  Eval::NNUE::init();
  if (Eval::useNNUE && Eval::eval_file_loaded != std::string(Options["EvalFile"]))
      return -1;
  InlineSearch = true;
  ready = true;
  return 0;
}

// Same as `ucinewgame`.
extern "C" __attribute__((visibility("default")))
void sf_newgame() {
  Search::clear();
}

// `setoption name MultiPV value multipv`, `position fen fen`, `go depth depth`.
// Writes the final info lines (one per PV, '\n'-separated) to out and returns
// their length, or -(needed size) if cap is too small, or -1 before sf_init.
extern "C" __attribute__((visibility("default")))
int sf_go(const char* fen, int multipv, int depth, char* out, int cap) {
  if (!ready)
      return -1;
  if (multipv != current_multipv) {
      Options["MultiPV"] = std::to_string(multipv);
      current_multipv = multipv;
  }
  Position pos;
  StateListPtr states(new std::deque<StateInfo>(1));
  pos.set(fen, bool(Options["UCI_Chess960"]), &states->back(), Threads.main());
  Search::LimitsType limits;
  limits.startTime = now();
  limits.depth = depth;
  Threads.start_thinking(pos, states, limits, false);
  MainThread* th = Threads.main();
  if (th->rootMoves.size() == 1 && th->rootMoves[0].pv[0] == MOVE_NONE)
      // No legal move: the "info depth 0" line of MainThread::search.
      return copy_out("info depth 0 score " + UCI::value(th->rootPos.checkers() ? -VALUE_MATE : VALUE_DRAW), out, cap);
  return copy_out(UCI::pv(th->rootPos, th->completedDepth, -VALUE_INFINITE, VALUE_INFINITE), out, cap);
}
