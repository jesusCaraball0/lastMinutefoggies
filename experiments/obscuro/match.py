"""Colour-paired matches between two command bots under the course referee.

Torch-free counterpart of ``experiments/evaluate.py`` for the Obscuro-parity
ablations (M5). The roster is a JSON ``{"players": [a, b]}`` of ``command``
entries (``argv`` with ``{seed}`` and ``{root}`` placeholders), so engine
toggles are set per player through ``env``. Pair i plays seed ``seed + i``
twice, once with each colour. Scores are for the first player.

    python -m experiments.obscuro.match --roster experiments/obscuro/rosters/eq-pass-ablation.json \\
        --output out/obscuro/match/<run-id> --pairs 10 --seed 1 --workers 4
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
POINTS = {"1-0": (1.0, 0.0), "0-1": (0.0, 1.0), "1/2-1/2": (0.5, 0.5)}


def argv(entry, seed):
    return [a.replace("{seed}", str(seed)).replace("{root}", str(ROOT)) for a in entry["argv"]]


def play(task):
    from referee import run_match

    out, players, pair, seed, first_is_white, base, increment, max_plies = task
    a, b = players
    white, black = (a, b) if first_is_white else (b, a)
    path = Path(out) / f"pair{pair:03d}-{'a' if first_is_white else 'b'}white.json"
    if path.exists():  # --resume: a finished game is kept, not replayed
        replay = json.loads(path.read_text())
    else:
        replay = run_match(argv(white, seed), argv(black, seed), base, increment,
                           f"pair{pair}-{'a' if first_is_white else 'b'}-white",
                           white["label"], black["label"], max_plies)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(replay) + "\n")
        tmp.replace(path)
    w, bl = POINTS.get(replay["result"], (math.nan, math.nan))
    return {"pair": pair, "seed": seed, "first_is_white": first_is_white, "result": replay["result"],
            "reason": replay["reason"], "plies": len(replay["frames"]) - 1,
            "failed_side": replay.get("failedSide"), "first_score": w if first_is_white else bl}


def summarize(games):
    scored = [g for g in games if not math.isnan(g["first_score"])]
    pairs: dict[int, list[float]] = {}
    for g in scored:
        pairs.setdefault(g["pair"], []).append(g["first_score"])
    pair_means = [sum(v) / 2 for v in pairs.values() if len(v) == 2]
    n = len(pair_means)
    mean = statistics.fmean(pair_means) if n else math.nan
    sd = statistics.stdev(pair_means) if n > 1 else math.nan
    half = 1.96 * sd / math.sqrt(n) if n > 1 else math.nan
    return {
        "games": len(games), "unscored": len(games) - len(scored),
        "first_wins": sum(g["first_score"] == 1.0 for g in scored),
        "first_draws": sum(g["first_score"] == 0.5 for g in scored),
        "first_losses": sum(g["first_score"] == 0.0 for g in scored),
        "failures": sum(g["failed_side"] is not None for g in games),
        "complete_pairs": n, "first_score": mean,
        # normal interval over colour-pair means (pairs are the independent units)
        "ci95": [max(0.0, mean - half), min(1.0, mean + half)],
        "pair_sd": sd,
        "pairs_for_pm0.05": math.ceil((1.96 * sd / 0.05) ** 2) if n > 1 else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--roster", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--pairs", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--base-time", type=float, default=180.0)
    ap.add_argument("--increment", type=float, default=2.0)
    ap.add_argument("--max-plies", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--resume", action="store_true",
                    help="continue in an existing output with the same roster and settings")
    args = ap.parse_args()

    players = json.loads(args.roster.read_text())["players"]
    if len(players) != 2 or any(p.get("type") != "command" for p in players):
        print("ERROR: the roster needs exactly two command players", file=sys.stderr)
        return 2
    if args.output.exists() and not args.resume:
        print(f"ERROR: {args.output} exists; choose a new output or --resume", file=sys.stderr)
        return 2
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = [(str(args.output), players, i, args.seed + i, first_white,
              args.base_time, args.increment, args.max_plies)
             for i in range(args.pairs) for first_white in (True, False)]
    print(f"{len(tasks)} games, {args.workers} at a time; a line per finished game "
          f"(each can take ~5-10 min at {args.base_time:g}+{args.increment:g})", flush=True)
    games = [None] * len(tasks)
    score, done = 0.0, 0
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(play, t): i for i, t in enumerate(tasks)}
        for future in as_completed(futures):
            g = games[futures[future]] = future.result()
            done += 1
            if not math.isnan(g["first_score"]):
                score += g["first_score"]
            print(f"[{done}/{len(tasks)}] pair {g['pair']} first={'white' if g['first_is_white'] else 'black'}: "
                  f"{g['result']} ({g['reason']}, {g['plies']} plies)"
                  + (f" FAILED side {g['failed_side']}" if g["failed_side"] is not None else "")
                  + f"  first player total {score:g}/{done}", flush=True)
    summary = {"roster": players, "pairs": args.pairs, "seed": args.seed,
               "time_control": [args.base_time, args.increment],
               "first": players[0]["label"], "second": players[1]["label"], **summarize(games)}
    (args.output / "games.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "roster"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
