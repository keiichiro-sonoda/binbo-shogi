#!/usr/bin/env python3
"""Task 305: the HalfKP training is byte-for-byte what it was before the --halfka-hm edits (CPU).

  python experiments/net_shape/same_as_before.py [--ref HEAD] [--scratch DIR]

Extracts trainer/ and experiments/alphazero/ of the reference commit (git archive, not touching the checkout),
builds the CPU PSV fixtures of trainer/test_psv_stream.py once, and runs the same small HalfKP trainings with the
reference tree and with the working tree (PSV base with --augment-mirror and the factorizer; a manifest finish from
it). nnue_final.pt, nnue_best.pt, model_config.json and the numerical history must be identical. Prints SAME_OK.
The fused GPU path (--fused-ft) is not covered here (no GPU); see reports/task305_net_shape.md.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import io
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

RUNNER = r'''
import contextlib, io, os, sys
from unittest.mock import patch
import torch
tree, argv = sys.argv[1], sys.argv[2:]
sys.path[:0] = [tree, os.path.join(tree, 'experiments/alphazero')]
from trainer import train_nnue as trainer
torch.set_num_threads(2)
with contextlib.ExitStack() as st:
    st.enter_context(patch.object(sys, 'argv', ['train_nnue', *argv]))
    st.enter_context(patch.object(trainer.time, 'time', return_value=1000.0))
    st.enter_context(patch.object(torch.cuda, 'is_available', return_value=False))
    code = trainer.main()
sys.exit(code or 0)
'''


def run(tree: Path, argv: list[str], env: dict, log: Path) -> None:
    r = subprocess.run([sys.executable, '-c', RUNNER, str(tree), *argv], env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True)
    log.write_text(r.stdout)
    if r.returncode != 0:
        raise SystemExit(f"training failed ({tree}): {log}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', default='HEAD')
    ap.add_argument('--scratch', required=True)
    ap.add_argument('--extra', default='', help="flags appended to every training (e.g. '--halfka-hm', or "
                    "'--halfka-hm --sfnn --feature-dim 64 --dropout 0'); both trees must know them")
    a = ap.parse_args()
    scratch = Path(a.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    old = scratch / 'ref_tree'
    if not old.exists():
        blob = subprocess.run(['git', '-C', str(REPO), 'archive', a.ref, 'trainer', 'experiments/alphazero'],
                              check=True, stdout=subprocess.PIPE).stdout
        tarfile.open(fileobj=io.BytesIO(blob)).extractall(old)
    ref_sha = subprocess.run(['git', '-C', str(REPO), 'rev-parse', a.ref], check=True, text=True,
                             stdout=subprocess.PIPE).stdout.strip()
    sys.path[:0] = [str(REPO)]
    os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    from trainer import test_psv_stream as fixtures
    fx = fixtures.PSVTest('test_cli_conflicts_and_decode_failure_cleanup')
    fx.setUp()
    try:
        env = dict(os.environ, DATA_ROOT=str(fx.root), BINBO=str(fixtures.BINARY), CUDA_VISIBLE_DEVICES='',
                   OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
        common = ['--device', 'cpu', '--psv-threads', '2', '--qat', '--qat-tie', '--factorize', '--fast',
                  '--lazy-ft-adam', '--feature-dim', '2', '--hidden-dim', '2', '--batch-size', '2', '--epochs', '2',
                  '--seed', '191', '--lr', '.00006', '--augment-mirror', '--mirror-cache',
                  str(fx.root / 'mirror.npy'), *a.extra.split()]
        outs = {}
        for name, tree in (('ref', old), ('new', REPO)):
            base, fin = fx.root / f'{name}_base', fx.root / f'{name}_fin'
            run(tree, ['--out', str(base), '--psv-chunks', fx.spec, '--val-psv', fx.val_psv, *common], env,
                scratch / f'{name}_base.log')
            run(tree, [fx.cache, '--out', str(fin), '--manifest', str(fx.paths[0]), '--init-weights',
                       str(base / 'nnue_final.pt'), *common], env, scratch / f'{name}_fin.log')
            outs[name] = (base, fin)
        bad = []
        for i in (0, 1):
            a_dir, b_dir = outs['ref'][i], outs['new'][i]
            for f in ('nnue_final.pt', 'nnue_best.pt', 'model_config.json'):
                if (a_dir / f).read_bytes() != (b_dir / f).read_bytes():
                    bad.append(f'{a_dir.name}/{f}')
            h = [json.loads((d / 'history.json').read_text()) for d in (a_dir, b_dir)]
            for x in h:
                x.pop('run_identity', None); x.pop('chunks', None)
                for e in x.get('history', []):
                    e.pop('train_secs', None)
            if json.dumps(h[0]) != json.dumps(h[1]):
                bad.append(f'{a_dir.name}/history.json')
        res = dict(ref=ref_sha, extra=a.extra, bad=bad, logs=str(scratch))
        print(('SAME_OK ' if not bad else 'SAME_NG ') + json.dumps(res))
        return 0 if not bad else 1
    finally:
        fx.doCleanups()


if __name__ == '__main__':
    raise SystemExit(main())
