"""Strict actual-native Obscuro correctness gate (does not certify strength)."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'vendor/misty/src'))

REFERENCE = ('oracle', 'kluss', 'reuse', 'resolve', 'maxmargin', 'commit')
INTEGRATION = ('native_parity', 'native_adapter', 'chess_game', 'live', 'chess_eval',
               'partial', 'growing', 'growing_commit', 'promotion', 'state_belief', 'native_belief', 'workers', 'incremental_live')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    modules = ['analysis.test_obscuro_'+name for name in REFERENCE+INTEGRATION]
    suite = unittest.TestLoader().loadTestsFromNames(modules)
    log = args.output.with_suffix('.log')
    with log.open('w') as stream:
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    passed = (result.testsRun > 0 and result.wasSuccessful()
              and not (result.skipped or result.expectedFailures or result.unexpectedSuccesses))
    native_identity = {}
    try:
        native = importlib.import_module('fow_rust')
        origin = Path(native.__file__).resolve()
        binaries = list(origin.parent.glob('*.so')) + list(origin.parent.glob('*.pyd'))
        if origin.suffix in ('.so', '.pyd'):
            binaries = [origin]
        if not binaries:
            raise RuntimeError('No actual native extension binary found')
        native_identity = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in binaries}
    except Exception as error:
        native_identity = dict(error=str(error))
        passed = False
    sources = sorted((ROOT / 'analysis').glob('*obscuro*.py'))
    sources += [ROOT / 'bots/obscuro_native/arena.py', ROOT / 'bots/misty/arena.py', ROOT / 'vendor/misty/fow_rust/src/lib.rs',
                ROOT / 'vendor/misty/src/fow_chess/cfr/gt_cfr.py']
    report = dict(gate='passed' if passed else 'failed', tests_run=result.testsRun,
        failures=[str(t) for t, _ in result.failures], errors=[str(t) for t, _ in result.errors],
        skipped=[str(t) for t, _ in result.skipped],
        expected_failures=[str(t) for t, _ in result.expectedFailures],
        unexpected_successes=[str(t) for t in result.unexpectedSuccesses],
        python=sys.version, executable=sys.executable, native_sha256=native_identity,
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        log_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
        full_reproduction_verified=False, runtime_gate_passed=False, strength_verified=False)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('source_sha256',)}, indent=2))
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
