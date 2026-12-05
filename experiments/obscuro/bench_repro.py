"""Fixed-corpus replay benchmark for the integrated ``obscuro-repro`` search.

Counterpart of ``bench_replay.py`` (which runs v1.6-style profiles). Each corpus
game is replayed from one side through the same objects and loop as
``bots/obscuro_native/arena.py``: course-referee observations, ``ExactStateBelief``
and ``IncrementalChessSession``. At each of that side's turns the session
searches, but the recorded move is played, so every build sees identical
histories. A resource limit or other error ends that side and is recorded as an
event row rather than aborting the run.

    python -m experiments.obscuro.bench_repro --run-id r1 --budget 0.5 --workers 1

Writes ``out/obscuro/bench_repro/<run-id>/{decisions.jsonl,summary.json}``.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "vendor/misty/tests/fixtures/games/fow-eval-seed1"
_PROMO = {"queen": "q", "rook": "r", "bishop": "b", "knight": "n"}
EVAL_KEYS = ("eval_seconds", "batch_count", "fallback_count", "castling_child_queries",
             "peer_eval_seconds", "peer_batch_count", "peer_fallback_count")


def load_moves(path: Path) -> list[str]:
    moves = []
    for line in path.read_text().splitlines():
        event = json.loads(line) if line.strip() else {}
        if event.get("type") == "move-played":
            mv = event["move"]
            moves.append(mv["from"] + mv["to"] + (_PROMO[mv["promotion"].lower()] if mv.get("promotion") else ""))
    return moves


def phase(ply: int) -> str:
    return "opening" if ply <= 20 else "middlegame" if ply <= 60 else "endgame"


def replay_side(task) -> list[dict]:
    path, white, args = task
    sys.path[:0] = [str(ROOT), str(ROOT / "vendor/misty/src")]
    import chess
    from analysis.obscuro_chess_eval import ChessEvaluator
    from analysis.obscuro_incremental_live import IncrementalChessSession
    from analysis.obscuro_state_belief import ExactStateBelief, NativeStateBelief
    from referee import FowBoard, observation, outcome, position_key
    from starters.shared.moves import ObservationTracker, candidates

    side = chess.WHITE if white else chess.BLACK
    persp = "white" if white else "black"
    evaluator = ChessEvaluator(os.environ["FOW_STOCKFISH"], fallback=args.fallback)
    session = IncrementalChessSession(evaluator=evaluator, max_nodes=args.max_nodes, seed=args.seed,
                                      min_roots=args.min_roots, workers=args.workers)
    belief = (NativeStateBelief if args.belief_backend == 'native' else ExactStateBelief).initial(
        side, max_states=args.max_states)
    tracker = ObservationTracker(side)
    board, repetitions = FowBoard(), Counter()
    repetitions[position_key(board)] += 1
    rows, pending, initial, ply, last_move = [], [], True, 0, None
    try:
        for index, uci in enumerate(load_moves(path)[: args.max_plies]):
            if outcome(board, repetitions):
                break
            pending.append(observation(board, side))
            if board.turn != side:
                board.push(chess.Move.from_uci(uci))
                repetitions[position_key(board)] += 1
                continue
            started = time.monotonic()
            for view in pending:
                tracker.observe(view)
                if initial:
                    initial = False
                else:
                    own = (ply % 2 == 0) == side
                    belief = belief.advance(view, own_action=last_move if own else None)
                    ply += 1
            pending.clear()
            belief_seconds = time.monotonic() - started
            legal = [m.uci() for m in candidates(tracker.current, side, tracker.rights,
                                                 tracker.previous, apply_king_safety=False)[1]]
            uci = board.uci(chess.Move.from_uci(uci))  # corpus castles king-takes-rook (e1h1)
            before = evaluator.identity()
            result = session.choose(belief, legal, iterations=10_000_000, budget_seconds=args.budget)
            after = evaluator.identity()
            status = dict(getattr(session, "last_search_status", {}))
            rows.append({
                "game": path.name, "perspective": persp, "ply": index + 1, "phase": phase(index + 1),
                "belief_seconds": round(belief_seconds, 4),
                "possible_states": status.get("possible_states"), "belief_size": belief.size,
                "sampled_roots": status.get("sampled_roots"),
                "iterations": result.iterations, "model_nodes": result.model_nodes,
                "active_nodes": result.active_nodes,
                "choose_seconds": round(result.elapsed_seconds, 4),
                "phase_seconds": {k: round(v, 4) for k, v in status.get("phase_seconds", {}).items()},
                "worker_status": status.get("worker_status", {}),
                "search_resource_limited": status.get("search_resource_limited"),
                "eval": {k: round(after[k] - before[k], 4) for k in EVAL_KEYS},
                "proposal": result.move, "recorded": uci,
                "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            })
            if uci not in legal:
                rows.append({"game": path.name, "perspective": persp, "ply": index + 1,
                             "event": "recorded_move_not_candidate", "error": uci})
                break
            move = chess.Move.from_uci(uci)
            tracker.record_move(move)
            last_move = uci
            board.push(move)
            repetitions[position_key(board)] += 1
    except Exception as error:  # classify, don't abort the corpus
        rows.append({"game": path.name, "perspective": persp, "ply": len(board.move_stack) + 1,
                     "event": type(error).__name__, "error": str(error)[:300]})
    finally:
        evaluator.close()
    return rows


def _quantiles(values):
    if not values:
        return {}
    values = sorted(values)
    pick = lambda q: values[min(len(values) - 1, int(q * len(values)))]
    return {"n": len(values), "mean": round(statistics.fmean(values), 3),
            "median": pick(0.5), "p90": pick(0.9), "max": values[-1]}


def summarize(rows):
    events = [r for r in rows if "event" in r]
    rows = [r for r in rows if "event" not in r]
    metric = {
        "choose_s": lambda r: r["choose_seconds"],
        "belief_s": lambda r: r["belief_seconds"],
        "prepare_s": lambda r: r["phase_seconds"].get("prepare"),
        "setup_s": lambda r: r["phase_seconds"].get("setup"),
        "search_s": lambda r: r["phase_seconds"].get("search"),
        "commit_s": lambda r: r["phase_seconds"].get("commit"),
        "eval_s": lambda r: r["eval"]["eval_seconds"] + r["eval"]["peer_eval_seconds"],
        "iterations": lambda r: r["iterations"],
        "model_nodes": lambda r: r["model_nodes"],
        "possible_states": lambda r: r["possible_states"],
        "expansions": lambda r: r["eval"]["batch_count"] + r["eval"]["peer_batch_count"],
        "duplicates": lambda r: r["worker_status"].get("duplicates"),
        "fallbacks": lambda r: r["eval"]["fallback_count"] + r["eval"]["peer_fallback_count"],
        "peak_rss_mb": lambda r: r["peak_rss_mb"],
    }
    groups = {"all": rows} | {p: [r for r in rows if r["phase"] == p] for p in ("opening", "middlegame", "endgame")}
    out = {"events": [{k: e[k] for k in ("game", "perspective", "ply", "event", "error")} for e in events],
           "event_counts": dict(Counter(e["event"] for e in events))}
    for name, sel in groups.items():
        out[name] = {m: _quantiles([v for v in map(f, sel) if v is not None]) for m, f in metric.items()}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--workers", type=int, choices=(1, 3), required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--min-roots", type=int, default=256)
    ap.add_argument("--max-states", type=int, default=int(os.environ.get("FOW_BELIEF_EXACT_LIMIT", 100000)))
    ap.add_argument("--max-nodes", type=int, default=2_000_000)
    ap.add_argument("--belief-backend", choices=("native", "python"), default="native")
    ap.add_argument("--fallback", choices=("error", "material"), default="material")
    ap.add_argument("--games", nargs="*", type=Path, default=sorted(CORPUS.glob("*.jsonl")))
    ap.add_argument("--perspective", choices=("white", "black", "both"), default="both")
    ap.add_argument("--max-plies", type=int, default=200)
    ap.add_argument("--parallel", type=int, default=4, help="game sides replayed at once")
    args = ap.parse_args()
    if not os.environ.get("FOW_STOCKFISH"):
        print("ERROR: set FOW_STOCKFISH to the pinned Stockfish 14 binary", file=sys.stderr)
        return 2
    out = ROOT / "out/obscuro/bench_repro" / args.run_id
    if out.exists():
        print(f"ERROR: {out} exists; choose a new --run-id", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    sides = {"white": [True], "black": [False], "both": [True, False]}[args.perspective]
    tasks = [(g, w, args) for g in args.games for w in sides]
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    header = {"run_id": args.run_id, "argv": sys.argv[1:], "commit": git("rev-parse", "HEAD"),
              "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
              "cpus": os.cpu_count(), "stockfish": os.environ["FOW_STOCKFISH"],
              "parallel_sides": args.parallel, "budget_excludes_belief_update": True}
    rows = []
    with ProcessPoolExecutor(args.parallel) as pool, (out / "decisions.jsonl").open("w") as fh:
        for task, side_rows in zip(tasks, pool.map(replay_side, tasks)):
            for row in side_rows:
                fh.write(json.dumps(row, default=str) + "\n")
            rows += side_rows
            print(f"{task[0].name} {'white' if task[1] else 'black'}: {len(side_rows)} rows", flush=True)
    summary = summarize(rows)
    (out / "summary.json").write_text(json.dumps({"header": header, "summary": summary}, indent=2))
    print(json.dumps({"event_counts": summary["event_counts"], "all": summary["all"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
