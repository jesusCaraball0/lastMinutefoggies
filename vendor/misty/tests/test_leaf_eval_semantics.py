"""Stockfish leaf-evaluation semantics (Obscuro parity K3).

Pins sign, perspective, mate scaling, determinism and king-capture terminals.
Runs with whatever ``FOW_STOCKFISH`` points to; the pinned evaluator is
Stockfish 14 + nn-3475407dc199 (docs/obscuro_parity.md).
"""

from __future__ import annotations

import chess
import pytest

from fow_chess.cfr.leaf_eval_stockfish import StockfishLeafEval

fow_rust = pytest.importorskip("fow_rust")


@pytest.fixture
def sf():
    try:
        ev = StockfishLeafEval()
    except Exception as exc:  # pragma: no cover - no Stockfish on this machine
        pytest.skip(f"Stockfish unavailable: {exc}")
    yield ev
    ev.close()


@pytest.mark.parametrize("turn", ["w", "b"])
def test_sign_follows_perspective_not_side_to_move(sf, turn):
    board = chess.Board(f"4k3/8/8/8/8/8/8/3QK3 {turn} - - 0 1")  # white a queen up
    white = sf.evaluate(board, chess.WHITE)
    assert white > 0.5  # magnitude is version-specific (SF14 ~0.96, SF19 ~0.77)
    assert sf.evaluate(board, chess.BLACK) == pytest.approx(-white, abs=1e-12)


def test_children_are_scored_from_perspective(sf):
    board = chess.Board("4k3/8/8/8/8/8/3q4/4K3 w - - 0 1")  # Kxd2 saves the game
    for persp, sign in ((chess.WHITE, 1), (chess.BLACK, -1)):
        vals = sf.evaluate_children(board, persp)
        best = max(vals, key=lambda m: sign * vals[m])
        assert best == chess.Move.from_uci("e1d2")
        assert all(sign * v < -0.5 for m, v in vals.items() if m != best)


def test_mate_saturates(sf):
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    vals = sf.evaluate_children(board, chess.WHITE)
    assert vals[chess.Move.from_uci("a1a8")] > 0.99
    assert max(vals, key=vals.get) == chess.Move.from_uci("a1a8")


POSITIONS = [chess.STARTING_FEN,
             "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
             "8/5k2/8/3P4/8/8/5K2/8 w - - 0 1"]


@pytest.mark.parametrize("depth, movetime", [("1", None), ("5", "0")])
def test_two_evaluators_agree(monkeypatch, depth, movetime):
    monkeypatch.setenv("FOW_SF_LEAF_DEPTH", depth)
    if movetime is not None:
        monkeypatch.setenv("FOW_SF_LEAF_MOVETIME", movetime)
    try:
        a, b = StockfishLeafEval(), StockfishLeafEval()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"Stockfish unavailable: {exc}")
    try:
        for fen in POSITIONS:
            board = chess.Board(fen)
            assert a.evaluate_children(board, chess.WHITE) == b.evaluate_children(board, chess.WHITE)
    finally:
        a.close()
        b.close()


@pytest.mark.parametrize("persp_white, expected", [(True, 1.0), (False, -1.0)])
def test_king_capture_is_a_terminal_win(persp_white, expected):
    eng = fow_rust.EqEngine([0] * 624, 0)
    root = eng.add_root_from_fen("4k3/8/8/8/8/8/8/4R1K1 w - - 0 1")  # black king en prise
    children = eng.expand_node(root, persp_white)
    capture = [c for c in children if (c[0], c[1]) == (chess.E1, chess.E8)]
    assert len(capture) == 1
    _, _, _, _, is_terminal, value, _, _ = capture[0]
    assert is_terminal and value == expected
    assert all(not c[4] for c in children if c is not capture[0])


def test_lean_client_matches_python_chess_on_one_query_sequence(sf):
    """The lean UCI client (used by the obscuro-repro evaluator) returns the
    same values as python-chess over the same ordered single/MultiPV queries,
    and exposes the engine id and configure() that the evaluator uses."""
    import random

    rng, positions = random.Random(7), []
    for game in range(24):
        board = chess.Board()
        for _ in range(rng.randint(0, 30)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        if not board.is_game_over():
            positions.append((board.copy(stack=False), game % 3 == 0, game % 2 == 0))
    results = []
    for lean in (False, True):
        ev = StockfishLeafEval(path=sf.path, tanh_scale_cp=600.0, threads=1, use_lean=lean)
        try:
            ev._engine.configure({"Hash": ev.hash_mb})
            assert ev._engine.id["name"].startswith("Stockfish")
            results.append([ev.evaluate(b, side) if single else ev.evaluate_children(b, side)
                            for b, side, single in positions * 2])
        finally:
            ev.close()
    assert results[0] == results[1]
