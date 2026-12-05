"""Translate the course's observation-only wire protocol for Misty."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import chess

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from starters.shared.moves import OBSERVATION_CHARACTERS, ObservationTracker, candidates

from fow_chess.engine_profile import PROFILES
from fow_chess.observation import Observation
from fow_chess.selfplay import PerspectiveView
from bots.misty.king_safe_prune import GUARD_POLICIES, PATCH_ID, install as install_king_safe_prune


def require_native():
    """Under FOW_REQUIRE_RUST, fail instead of silently using Python fallbacks.

    ``rust_health.require`` checks only the free functions; the live search
    path also falls back when the resident belief or tree classes are absent.
    """
    from fow_chess import rust_health

    rust_health.require()
    if os.environ.get("FOW_REQUIRE_RUST"):
        import fow_rust

        missing = [n for n in ("PEnumState", "EqEngine") if not hasattr(fow_rust, n)]
        if missing:
            raise RuntimeError(f"FOW_REQUIRE_RUST set but fow_rust lacks {missing}")


def misty_observation(view, previous, side, opponent_moved, last_move):
    pieces = {
        square: chess.Piece.from_symbol(symbol)
        for square, symbol in enumerate(view)
        if symbol not in "?-"
    }
    mask = chess.SquareSet(
        square for square, symbol in enumerate(view) if symbol != "?"
    )
    captured = landing = None
    if opponent_moved:
        own = "PNBRQK" if side else "pnbrqk"
        lost = [
            i
            for i, before in enumerate(previous)
            if before in own and view[i] not in own
        ]
        if len(lost) > 1:
            raise ValueError(
                "More than one own piece disappeared after an opponent move"
            )
        if lost:
            captured = lost[0]
            pawn_double_push = (
                previous[captured].lower() == "p"
                and last_move is not None
                and last_move.to_square == captured
                and abs(last_move.from_square - last_move.to_square) == 16
            )
            if not pawn_double_push or (
                captured in pieces and pieces[captured].color != side
            ):
                landing = captured
    return Observation(mask, pieces, captured, landing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="v1.6", choices=tuple(PROFILES) + ("obscuro-repro",))
    parser.add_argument("--budget", type=float, required=True)
    parser.add_argument(
        "--belief-cap", required=True,
        type=lambda v: None if v == "exact" else int(v),
        help="maximum belief size, or 'exact' to never truncate the belief",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--telemetry")
    parser.add_argument("--guard-policy", choices=GUARD_POLICIES, default=PATCH_ID)
    parser.add_argument("--tuning-config", type=Path)
    parser.add_argument("--fallback-checkpoint", type=Path)
    parser.add_argument("--value-checkpoint", type=Path)
    parser.add_argument("--value-weight", type=float, default=0.5)
    parser.add_argument("--repro-workers", type=int, choices=(1, 3), default=3)
    parser.add_argument("--repro-evaluator-fallback", choices=("error", "material"), default="error")
    parser.add_argument("--repro-max-nodes", type=int, default=2000000)
    args = parser.parse_args()
    require_native()
    if args.profile == "obscuro-repro":
        if args.tuning_config or args.fallback_checkpoint or args.value_checkpoint:
            parser.error("obscuro-repro uses its paper search/evaluator, without learned or tuning overrides")
        import fow_rust
        missing = [name for name in ("add_chance_node", "equilibrium_pass_frozen", "promote_node")
                   if not hasattr(fow_rust.EqEngine, name)]
        if missing:
            parser.error("Rebuild the integrated Rust extension; missing: " + ", ".join(missing))
        from bots.obscuro_native.arena import main as run_reproduction
        stockfish = os.environ.get("FOW_STOCKFISH", str(ROOT / "out/external/stockfish14/src/stockfish"))
        telemetry = args.telemetry or str(ROOT / "out/obscuro/repro" / (str(os.getpid()) + ".jsonl"))
        configured_limit = os.environ.get("FOW_BELIEF_EXACT_LIMIT")
        state_limit = args.belief_cap if args.belief_cap is not None else (int(configured_limit) if configured_limit else None)
        state_args = [] if state_limit is None else ["--max-states", str(state_limit)]
        return run_reproduction([
            "--stockfish", stockfish, "--seed", str(args.seed), "--search-seconds", str(args.budget),
            "--workers", str(args.repro_workers), *state_args,
            "--max-nodes", str(args.repro_max_nodes), "--evaluator-fallback", args.repro_evaluator_fallback,
            "--telemetry", telemetry])
    if args.value_checkpoint and not 0 < args.value_weight <= 1:
        parser.error("The learned value weight must be in (0, 1]")
    if sys.stdin.readline().strip() != "fow":
        raise ValueError("Expected fow wire header")
    color, base, increment = sys.stdin.readline().split()
    side = color == "w"
    tracker = ObservationTracker(side)
    fallback = None
    if args.fallback_checkpoint:
        from bots.misty.fallback import Best320Fallback

        fallback = Best320Fallback(args.fallback_checkpoint, args.seed)
        fallback.reset(side, float(base), float(increment))
    # Keep the benchmark's search cap fixed across decisions while measuring the
    # actual game clock, including belief updates, in the canonical referee.
    tuning = None
    profile = PROFILES[args.profile]
    if args.tuning_config:
        from bots.misty import tuning as tune
        if args.profile != 'v1.6':
            parser.error('Tuning configurations require v1.6')
        tuning = tune.validate(json.loads(args.tuning_config.read_text()))
        args.guard_policy = tuning.get('guard_policy', 'upstream')
        profile = tune.configure(profile, tuning)
        args.budget, args.belief_cap = tuning['budget'], tuning['belief_cap']
    else:
        os.environ["FOW_V2_CLOCK_TIME"] = "0"
    strategy = profile.build_strategy(
        seed=args.seed,
        time_budget_seconds=args.budget,
        p_max_size=args.belief_cap,
        capture_telemetry=args.telemetry is not None,
    )
    if args.telemetry:
        strategy.set_telemetry_sink(args.telemetry)
    exhausted = False
    try:
        strategy.reset(side)
        if args.guard_policy == PATCH_ID:
            install_king_safe_prune(strategy._engine)
        if args.telemetry:
            # Use the native sink: a second append handle would be overwritten
            # by its still-open, truncating writer at the next search record.
            log = strategy._telemetry_fh
            print(json.dumps(dict(kind="guard_policy", policy=args.guard_policy)), file=log, flush=True)
        tuning_counters = tune.attach(strategy, tuning, args.telemetry) if tuning else None
        if args.value_checkpoint:
            import torch
            from bots.misty.value_leaf import MistyValueLeaf

            torch.set_num_threads(1)
            engine = strategy._engine
            engine._stockfish = MistyValueLeaf(
                args.value_checkpoint, engine._stockfish, args.value_weight
            )
        print("ready", flush=True)
        pending = []
        ply, previous, last_move = 0, None, None
        for raw in sys.stdin:
            line = raw.strip()
            if len(line) == 64 and set(line) <= OBSERVATION_CHARACTERS:
                pending.append(line)
                continue
            remaining = float(line)
            started = time.monotonic()
            if not pending:
                raise ValueError("Clock prompt without a pending observation")
            for view in pending:
                tracker.observe(view)
                if fallback is not None:
                    fallback.observe(view, ply)
                if ply and not exhausted:
                    opponent_moved = ((ply - 1) % 2 == 0) != side
                    obs = misty_observation(
                        view, previous, side, opponent_moved, last_move
                    )
                    try:
                        if opponent_moved:
                            strategy.observe_opp_move(obs)
                        else:
                            strategy.observe_own_move(last_move, obs)
                    except RuntimeError as error:
                        if fallback is None or not str(error).startswith(
                            "P became empty after "
                        ):
                            raise
                        exhausted = True
                        strategy.close()
                        if args.telemetry:
                            with open(args.telemetry, "a") as log:
                                print(
                                    json.dumps(
                                        dict(
                                            kind="belief_exhausted",
                                            ply=ply,
                                            reason=str(error),
                                        )
                                    ),
                                    file=log,
                                )
                previous = view
                ply += 1
            pending.clear()
            legal = candidates(
                tracker.current,
                side,
                tracker.rights,
                tracker.previous,
                apply_king_safety=False,
            )[1]
            if exhausted:
                chosen = fallback.act(remaining)
                if args.telemetry:
                    with open(args.telemetry, "a") as log:
                        print(
                            json.dumps(
                                dict(
                                    kind="fallback_move", ply=ply - 1, move=chosen.uci()
                                )
                            ),
                            file=log,
                        )
            else:
                obs = misty_observation(tracker.current, None, side, False, None)
                available = max(0.001, remaining - (time.monotonic() - started) - 0.10)
                strategy.set_time_budget(min(args.budget, available))
                chosen = strategy.pick_move(
                    PerspectiveView(
                        side,
                        legal,
                        obs.visibility_mask,
                        obs.visible_pieces,
                        int((available if tuning else remaining) * 1000),
                        round(float(increment) * 1000),
                    )
                )
                if fallback is not None:
                    fallback.record_move(chosen)
                if tuning:
                    tune.record(args.telemetry, strategy, tuning_counters, ply - 1,
                                chosen, time.monotonic() - started)
            if chosen not in legal:
                raise ValueError(
                    f"Misty returned {chosen.uci()} outside the observation-derived move set"
                )
            tracker.record_move(chosen)
            last_move = chosen
            print("move " + chosen.uci(), flush=True)
    finally:
        strategy.close()


if __name__ == "__main__":
    main()
