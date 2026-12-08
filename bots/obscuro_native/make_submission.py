"""Assemble the Obscuro course submission folder and ZIP.

    python bots/obscuro_native/make_submission.py [--output out/submission/obscuro]

The folder holds only what the tournament driver loads, the Rust extension
source with every crate vendored (the sandbox has no network), and Stockfish 14
source with its pinned network (its Makefile would otherwise download it).
``build.sh`` compiles both on the server and then deletes the sources.
"""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
NET = 'nn-3475407dc199.nnue'
NET_SHA256 = '3475407dc19973ea44467678634cce023d620e419770c111cc8937fe6689ec87'
LIMIT_COMPRESSED, LIMIT_EXPANDED, LIMIT_ENTRIES = 128 * 2**20, 512 * 2**20, 10000


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


# Under the arena's gVisor sandbox every clock read is a slow syscall, and
# Stockfish 14 reads the clock once per root move only to decide whether to
# print progress lines after 3 s. Skipping that check at depth 1 (our leaf
# searches never run 3 s) cut a MultiPV depth-1 query from 1.08 to 0.16 ms
# under gVisor; the UCI output is otherwise byte-identical (time/nps aside).
SF_PATCHES = (
    ('if (rootNode && thisThread == Threads.main() && Time.elapsed() > 3000)',
     'if (rootNode && depth > 1 && thisThread == Threads.main() && Time.elapsed() > 3000)'),
    ('(Threads.stop || pvIdx + 1 == multiPV || Time.elapsed() > 3000))',
     '(Threads.stop || pvIdx + 1 == multiPV || (rootDepth > 1 && Time.elapsed() > 3000)))'),
)


# In-process library (bots/obscuro_native/stockfish_lib): ThreadPool::start_thinking
# runs the main thread's search on the caller's thread when InlineSearch is set.
SF_LIB_PATCHES = {
    'thread.h': (('namespace Stockfish {\n',
                  'namespace Stockfish {\n\n/// Obscuro in-process library: search on the calling thread.\nextern bool InlineSearch;\n'),),
    'thread.cpp': (('namespace Stockfish {\n', 'namespace Stockfish {\n\nbool InlineSearch = false;\n'),
                   ('  main()->start_searching();\n}',
                    '  if (InlineSearch)\n      main()->search();\n  else\n      main()->start_searching();\n}')),
}


def _apply(path, patches):
    text = path.read_text()
    for old, new in patches:
        if text.count(old) != 1:
            raise SystemExit('Stockfish patch anchor not found in %s: %s' % (path.name, old))
        text = text.replace(old, new)
    path.write_text(text)


def patch_stockfish(src):
    """Apply SF_PATCHES and SF_LIB_PATCHES to a copied Stockfish 14 src/ and add sf_api.cpp."""
    _apply(src / 'search.cpp', SF_PATCHES)
    for name, patches in SF_LIB_PATCHES.items():
        _apply(src / name, patches)
    shutil.copyfile(ROOT / 'bots/obscuro_native/stockfish_lib/sf_api.cpp', src / 'sf_api.cpp')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--output', type=Path, default=ROOT / 'out/submission/obscuro')
    p.add_argument('--stockfish-src', type=Path, default=ROOT / 'out/external/stockfish14/src')
    p.add_argument('--opponent-model', type=Path, default=None,
                   help='ONNX opponent model (python -m opponent_model.export ...); run.sh then '
                        'weights the belief with it (the arena ships onnxruntime 1.24.2)')
    args = p.parse_args()
    if args.opponent_model is not None and args.opponent_model.suffix != '.onnx':
        raise SystemExit('--opponent-model must be an .onnx export')
    out = args.output.resolve()
    if out.exists():
        if not (out / 'run.sh').exists():
            raise SystemExit('Refusing to replace %s: not a previous submission folder' % out)
        shutil.rmtree(out)
    out.mkdir(parents=True)

    # Python: the tournament driver and everything it imports.
    files = ['referee.py', 'analysis/__init__.py', 'bots/__init__.py',
             'bots/obscuro_native/tournament.py', 'starters/shared/moves.py']
    files += [str(f.relative_to(ROOT)) for f in sorted((ROOT / 'analysis').glob('obscuro_*.py'))]
    if args.opponent_model is not None:
        files += ['opponent_model/__init__.py', 'opponent_model/dataset.py', 'opponent_model/scorer.py']
    for name in files:
        copy(ROOT / name, out / name)
    if args.opponent_model is not None:
        copy(args.opponent_model, out / 'models/opponent.onnx')
    shutil.copytree(ROOT / 'vendor/misty/src/fow_chess', out / 'vendor/misty/src/fow_chess',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.so', '*.dylib'))
    copy(ROOT / 'vendor/misty/LICENSE', out / 'LICENSES/misty-GPL-3.0.txt')
    for name in ('run.sh', 'build.sh'):
        copy(HERE / 'submission' / name, out / name)

    # Rust extension with vendored crates.
    rust = out / 'native/fow_rust'
    for name in ('Cargo.toml', 'Cargo.lock'):
        copy(ROOT / 'vendor/misty/fow_rust' / name, rust / name)
    shutil.copytree(ROOT / 'vendor/misty/fow_rust/src', rust / 'src')
    config = subprocess.run(['cargo', 'vendor', '--locked', '--versioned-dirs', 'vendor'],
                            cwd=rust, check=True, capture_output=True, text=True).stdout
    (rust / '.cargo').mkdir()
    (rust / '.cargo/config.toml').write_text(config)

    # Stockfish 14 source and pinned network.
    sf = args.stockfish_src.resolve()
    if 'const string Version = "14";' not in (sf / 'misc.cpp').read_text():
        raise SystemExit('%s is not Stockfish 14 source' % sf)
    if hashlib.sha256((sf / NET).read_bytes()).hexdigest() != NET_SHA256:
        raise SystemExit('Stockfish network hash mismatch')
    for f in sorted(sf.rglob('*')):
        if f.is_file() and (f.suffix in ('.cpp', '.h') or f.name in ('Makefile', 'UNLICENCE', NET)):
            copy(f, out / 'native/stockfish/src' / f.relative_to(sf))
    copy(sf.parent / 'Copying.txt', out / 'LICENSES/stockfish-GPL-3.0.txt')
    patch_stockfish(out / 'native/stockfish/src')

    # ZIP (no symlinks, no caches) and the course upload limits.
    entries = sorted(f for f in out.rglob('*') if f.is_file())
    if any(f.is_symlink() for f in out.rglob('*')):
        raise SystemExit('Symlinks are not accepted')
    archive = out.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=9,
                         strict_timestamps=False) as z:
        for f in entries:
            z.write(f, f.relative_to(out))
    expanded = sum(f.stat().st_size for f in entries)
    compressed = archive.stat().st_size
    print('%s: %d entries, %.1f MiB expanded, %.1f MiB compressed' % (
        archive, len(entries), expanded / 2**20, compressed / 2**20))
    if compressed > LIMIT_COMPRESSED or expanded > LIMIT_EXPANDED or len(entries) > LIMIT_ENTRIES:
        raise SystemExit('Over the course upload limits (128 MiB / 512 MiB / 10,000 entries)')


if __name__ == '__main__':
    sys.exit(main())
