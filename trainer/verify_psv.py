"""CPU oracle gates for Task 191; reads source data/caches, writes only scratch/evidence.

Run after source scripts/env.sh: $VENV_PY -m trainer.verify_psv.
Hashes cover array payload bytes in row order, excluding NPY headers.
"""
from __future__ import annotations
import os
os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import numpy as np
import cshogi
from . import kp


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--block-rows', type=int, default=2_000_000)
    args = p.parse_args()
    data = Path(os.environ.get('DATA_ROOT', Path.home() / 'binbo-shogi-data'))
    binary = os.environ.get('BINBO', str(Path(__file__).resolve().parents[1] / 'target/release/binbo-shogi'))
    public = data / 'public/nodchip_suisho5_depth9'
    evidence = data / 'work/task191/gates.json'
    evidence.parent.mkdir(parents=True, exist_ok=True)
    scratch = data / 'work/stream_scratch'
    scratch.mkdir(parents=True, exist_ok=True)
    result = dict(hash_scope='NPY array payload, C order, no header', chunks={}, speeds=[])
    def save():
        evidence.write_text(json.dumps(result, indent=2) + '\n')
    with tempfile.TemporaryDirectory(prefix='gate191-', dir=scratch) as temp:
        root = Path(temp)
        def decode(path, lo, hi, threads):
            out = root / 'decoded'
            before = time.monotonic()
            run = subprocess.run([binary, 'psv-compact', str(path), str(out), '--lo', str(lo),
                                  '--hi', str(hi), '--threads', str(threads)], capture_output=True, text=True, check=True)
            return out, time.monotonic()-before, run.stderr.strip()
        for key, filename, suffix in [('A', 'train_first64m.bin', ''), ('B', 'train_second64m.bin', '_b')]:
            path = public / filename
            n = path.stat().st_size // 40
            cache = data / f'caches/public_suisho5_train64m{suffix}'
            compact = Path(str(cache) + '_compact')
            refs = {name: np.load((compact if name in ('codes', 'kings') else cache) / f'train_{name}.npy', mmap_mode='r')
                    for name in ('codes', 'kings', 'evals', 'wdl')}
            expected = {name: hashlib.sha256() for name in refs}
            actual = {name: hashlib.sha256() for name in refs}
            started = time.monotonic()
            for lo in range(0, n, args.block_rows):
                hi = min(n, lo + args.block_rows)
                out, _, _ = decode(path, lo, hi, 8)
                for name, ref in refs.items():
                    arr = np.load(out / f'{name}.npy', mmap_mode='r')
                    for a in range(0, len(arr), 65536):
                        b = min(len(arr), a+65536)
                        want, got = ref[lo+a:lo+b], arr[a:b]
                        if not np.array_equal(want, got):
                            raise AssertionError(f'{key} {name} rows {lo+a}:{lo+b} differ')
                        expected[name].update(want.tobytes()); actual[name].update(got.tobytes())
                    del arr
                shutil.rmtree(out)
                print(f'gate {key} {hi}/{n} all arrays exact', flush=True)
            result['chunks'][key] = dict(rows=n, mismatches=0, escapes=0, seconds=time.monotonic()-started,
                arrays={name: dict(bytes=ref.nbytes, reference_sha256=expected[name].hexdigest(),
                                   decoded_sha256=actual[name].hexdigest()) for name, ref in refs.items()})
            save()
        path = public / 'train_first64m.bin'
        for threads in (4, 8, 16):
            out, seconds, log = decode(path, 0, 4_000_000, threads)
            result['speeds'].append(dict(threads=threads, rows=4_000_000, wall_seconds=seconds,
                                        rows_per_second=4_000_000/seconds, decoder_log=log))
            print(log, flush=True)
            shutil.rmtree(out); save()
        n = path.stat().st_size // 40
        out, seconds, log = decode(path, 0, n, 8)
        result['full_chunk_probe'] = dict(rows=n, threads=8, wall_seconds=seconds,
            scratch_bytes=sum(p.stat().st_size for p in out.iterdir()), decoder_log=log,
            peak_rss_kib=int(log.split('peak_rss_kib=')[1]))
        print(log, flush=True)
        shutil.rmtree(out); save()
        raw = np.memmap(public / 'shuffled.bin', dtype=cshogi.PackedSfenValue, mode='r')
        ids = np.random.default_rng(191).choice(len(raw), 100_000, replace=False)
        sample = root / 'random.bin'
        raw[ids].tofile(sample)
        out, _, _ = decode(sample, 0, len(ids), 4)
        codes, kings = [np.load(out / f'{name}.npy', mmap_mode='r') for name in ('codes', 'kings')]
        board = cshogi.Board()
        for i, row_id in enumerate(ids):
            c = codes[i].astype(np.int32)
            anchors = np.repeat(kings[i].astype(np.int32), [39, 38])
            row = np.where(c < kp.FEATURES_PER_KING, anchors*kp.FEATURES_PER_KING+c,
                           kp.VIEW_DIM+c-kp.FEATURES_PER_KING)
            board.set_psfen(raw[row_id]['sfen'])
            assert kp.canonical_shared_row_to_sfen(row).split()[:3] == board.sfen().split()[:3], row_id
        result['roundtrip'] = dict(file='shuffled.bin', rows=len(ids), seed=191, mismatches=0)
        result['max_decoder_rss_kib'] = max([int(s['decoder_log'].split('peak_rss_kib=')[1]) for s in result['speeds']] + [result['full_chunk_probe']['peak_rss_kib']])
        save()
        print(f'roundtrip {len(ids)} exact; evidence={evidence}', flush=True)


if __name__ == '__main__':
    main()
