"""Protocol-level checks of the tournament driver (bots/obscuro_native/tournament.py).

Each test plays a short game through the canonical referee and asserts that
Obscuro never loses by a failure (illegal move, time, exit, protocol).
"""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / 'bots/obscuro_native/tournament.py'
STOCKFISH = Path(os.environ.get('FOW_STOCKFISH', ROOT / 'out/external/stockfish14/src/stockfish'))
FAILURES = {'Illegal move', 'Time forfeit', 'Bot exited', 'Bot startup timed out',
            'Bot exited before completing startup', 'Model initialization timed out'}


SLOW_BASELINE = """
import subprocess, sys, threading, time
child = subprocess.Popen(sys.argv[2:], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
def pump():
    for line in sys.stdin:
        child.stdin.write(line); child.stdin.flush()
    child.stdin.close()
threading.Thread(target=pump, daemon=True).start()
for line in child.stdout:
    if line.startswith('move '):
        time.sleep(float(sys.argv[1]))   # a thinking opponent
    sys.stdout.write(line); sys.stdout.flush()
"""


def play(tmp_path, obscuro, color, *, base=60, increment=1, plies=30, think=0.0):
    baseline = [sys.executable, '-u', str(ROOT / 'baseline.py'), '--seed', '3']
    if think:
        baseline = [sys.executable, '-u', '-c', SLOW_BASELINE, str(think)] + baseline
    white, black = (obscuro, baseline) if color == 'w' else (baseline, obscuro)
    output = tmp_path / ('game-%s.json' % color)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / 'vendor/misty/src'), str(ROOT)]))
    subprocess.run([sys.executable, str(ROOT / 'referee.py'), '--trusted-local',
                    '--white', shlex.join(white), '--black', shlex.join(black),
                    '--base-time', str(base), '--increment', str(increment),
                    '--max-plies', str(plies), '--output', str(output)],
                   cwd=ROOT, env=env, check=True, capture_output=True, timeout=900)
    game = json.loads(output.read_text())
    sides = [e['side'] for e in game['protocol']['events']
             if e['direction'] == 'output' and e['text'].startswith('move ')]
    assert game['reason'] not in FAILURES or game['result'] == ('1-0' if color == 'w' else '0-1'), game['reason']
    return game, sides


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


@pytest.mark.parametrize('color', ['w', 'b'])
def test_missing_stockfish_still_plays_legal_moves(tmp_path, color):
    telemetry = tmp_path / 't.jsonl'
    game, _ = play(tmp_path, [sys.executable, '-u', str(DRIVER), '--stockfish', str(tmp_path / 'none'),
                              '--seed', '1', '--telemetry', str(telemetry)], color)
    log = rows(telemetry)
    assert log[0]['kind'] == 'disabled'
    assert {r['how'] for r in log if r['kind'] == 'commit'} == {'fallback'}


def test_stray_stdout_cannot_reach_the_protocol(tmp_path):
    code = ('import sys; sys.argv[0] = %r; sys.path.insert(0, %r)\n'
            'import bots.obscuro_native.tournament as t\n'
            'print("stray text on stdout"); sys.__stdout__.write("more\\n"); sys.__stdout__.flush()\n'
            't.main(["--stockfish", %r, "--seed", "2", "--telemetry", "-"])\n'
            % (str(DRIVER), str(ROOT), str(tmp_path / 'none')))
    game, _ = play(tmp_path, [sys.executable, '-u', '-c', code], 'w', plies=12)
    texts = [e['text'] for e in game['protocol']['events']
             if e['direction'] == 'output' and e['side'] == 'white']
    assert len(texts) > 3
    assert texts[0] == 'ready' and all(t.startswith('move ') for t in texts[1:])


@pytest.mark.skipif(not STOCKFISH.exists(), reason='needs the pinned Stockfish 14 build')
def test_low_clock_uses_emergency_moves_then_catches_up(tmp_path):
    telemetry = tmp_path / 't.jsonl'
    play(tmp_path, [sys.executable, '-u', str(DRIVER), '--stockfish', str(STOCKFISH), '--seed', '4',
                    '--search-seconds', '0.5', '--emergency-seconds', '9.4', '--telemetry', str(telemetry)],
         'w', base=9.5, increment=0.2, plies=40)
    how = [r['how'] for r in rows(telemetry) if r['kind'] == 'commit']
    assert 'fallback-emergency' in how
    first = how.index('fallback-emergency')
    assert 'search' in how[first:], how


@pytest.mark.skipif(not STOCKFISH.exists(), reason='needs the pinned Stockfish 14 build')
def test_memory_guard_plays_fallback_without_disabling_search(tmp_path):
    telemetry = tmp_path / 't.jsonl'
    play(tmp_path, [sys.executable, '-u', str(DRIVER), '--stockfish', str(STOCKFISH), '--seed', '5',
                    '--rss-soft-gb', '0.001', '--rss-hard-gb', '0.001', '--telemetry', str(telemetry)],
         'b', plies=16)
    commits = [r for r in rows(telemetry) if r['kind'] == 'commit']
    assert {r['how'] for r in commits} == {'fallback-memory'}
    assert all(r['search_ok'] for r in commits)
    assert commits[-1]['queued'] > 0


def test_every_time_allowance_fits_inside_the_clock():
    # v5 lost 8 arena games on time with 8-10 s left: a 3 s belief floor and a
    # resample allowed past the reserve. Every part of a move must now fit
    # inside remaining - emergency / 2, whatever the clock.
    saved = os.environ.get('OBSCURO_BELIEF_SAMPLE')
    from bots.obscuro_native.tournament import (   # its import opts in to belief sampling
        belief_allowance, move_ceiling, parse_args, rescue_allowance, search_budget)
    if saved is None:   # keep the belief tests' exact-limit behaviour
        os.environ.pop('OBSCURO_BELIEF_SAMPLE', None)
    else:
        os.environ['OBSCURO_BELIEF_SAMPLE'] = saved
    emergency = parse_args([]).emergency_seconds
    assert emergency >= 15
    for remaining in [emergency + d for d in (0.01, 0.5, 1, 2, 5, 10, 40, 160)]:
        ceiling = move_ceiling(remaining, emergency)
        belief = belief_allowance(remaining, emergency, 12.0)
        assert 0 < belief <= ceiling / 3
        rescue = rescue_allowance(remaining, belief, emergency, 60.0)
        spent = belief + (rescue or 0)
        assert spent <= ceiling
        for overrun in (0.0, 0.25, 2.0):
            budget = search_budget(remaining, spent, remaining / 20 + 1.6, 5.0, belief, overrun, emergency)
            assert spent + budget + overrun <= ceiling + 1e-9
    # Near the reserve there is no time to resample; with a full clock there is.
    assert rescue_allowance(emergency + 1, 0.5, emergency, 60.0) is None
    assert rescue_allowance(180, 3, emergency, 60.0) == 54


@pytest.mark.skipif(not STOCKFISH.exists(), reason='needs the pinned Stockfish 14 build')
def test_prefetch_scores_the_opponent_reply_ahead_of_time(tmp_path):
    pytest.importorskip('onnxruntime')
    torch = pytest.importorskip('torch')
    from opponent_model.model import ModelConfig, OpponentModel
    from opponent_model.export import export
    torch.manual_seed(0)
    cfg = ModelConfig(layers=2, dim=32, heads=4)
    torch.save(dict(model=OpponentModel(cfg).state_dict(), config=cfg.to_dict(), step=1, temperature=1.0),
               tmp_path / 'm.pt')
    export(tmp_path / 'm.pt', tmp_path / 'm.onnx')
    telemetry = tmp_path / 't.jsonl'
    play(tmp_path, [sys.executable, '-u', str(DRIVER), '--stockfish', str(STOCKFISH), '--seed', '6',
                    '--search-seconds', '0.5', '--opponent-model', str(tmp_path / 'm.onnx'),
                    '--telemetry', str(telemetry)], 'w', plies=20, think=1.0)
    log = rows(telemetry)
    assert log[0]['kind'] == 'identity' and log[0]['root_gadget'] == 'kl'
    commits = [r for r in log if r['kind'] == 'commit']
    assert {r['how'] for r in commits} == {'search'}
    later = commits[1:]
    assert later and all(r.get('prefetch') and 'error' not in r['prefetch'] for r in later), later
    # The model ran during the opponent's turn: the belief step found its
    # queries in the cache (prefetch covers the heaviest 512 states of a superset).
    steps = [r['opponent_model'] for r in later if r.get('opponent_model')]
    assert steps and all('cached' in s for s in steps), steps
    assert sum(s['cached'] for s in steps) >= 0.8 * sum(s['queries'] for s in steps), steps


def test_adaptive_time_plan_spends_the_clock_without_flagging():
    """Simulated 180+2 games: every move as critical as allowed (x2) or as
    cheap as allowed (x0.5); the plan must never drop below the emergency
    reserve ceiling, and over a typical 40-move game it should leave much less
    unused clock than the fixed 5 s cap does."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('tournament', DRIVER)
    t = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t)
    emergency, overrun, belief = 15.0, 0.25, 0.3

    def game(plan, factor, moves=90):
        remaining, low = 180.0, 180.0
        for n in range(moves):
            ply = 2 * n
            if remaining <= emergency:          # the driver plays instant fallback moves here
                remaining += 2.0 - 0.1
                low = min(low, remaining)
                continue
            available = remaining - 0.35
            if plan and remaining > 60:
                share, cap = t.planned_share(available, 2.0, ply, 20.0, factor), 12.0
            else:
                share, cap = available / 20 + 1.6, 5.0
            spent = belief + t.search_budget(remaining, belief, share, cap, belief, overrun, emergency) + overrun
            remaining = remaining - spent + 2.0
            low = min(low, remaining)
        return remaining, low

    for factor in (0.5, 1.0, 2.0):
        end, low = game(True, factor)
        assert low > emergency / 2, (factor, low)     # the hard per-move ceiling holds
    _, fixed_low = game(False, 1.0)
    assert game(True, 1.0)[1] >= fixed_low - 1.0       # no closer to flagging than today
    fixed_end, _ = game(False, 1.0, moves=40)
    plan_end, _ = game(True, 1.0, moves=40)
    assert plan_end < fixed_end - 15, (plan_end, fixed_end)   # spends what fixed leaves unused


def test_criticality_rewards_heavy_captures_and_king_danger():
    import importlib.util
    import chess
    spec = importlib.util.spec_from_file_location('tournament', DRIVER)
    t = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t)
    quiet = chess.Board('4k3/8/8/8/8/8/8/R3K3 w - - 0 1')
    capture = chess.Board('4k3/8/8/8/8/8/8/r2QK3 w - - 0 1')
    check = chess.Board('4k3/8/8/8/8/8/4r3/R3K3 w - - 0 1')
    f = lambda b, ply=20: t.move_criticality(b, list(b.legal_moves), chess.WHITE, ply, 100)[0]
    assert f(quiet) == 1.0
    assert f(capture) == 1.5
    assert f(check) > 1.5
    assert f(quiet, ply=2) == 0.6
