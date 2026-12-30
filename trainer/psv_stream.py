"""Bounded, one-ahead PSV decode; chunk order is CLI order in every epoch.

Only derived NPY files live under DATA_ROOT/work/stream_scratch/<run id> (or BINBO_STREAM_SCRATCH, e.g. a
RAM disk, when the data disk is short of space: one chunk of 63.95M rows needs ~9.5 GiB there).
Resident tensors own their storage (including on CPU); source mmaps never escape.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading

import numpy as np
import torch
try:
    from .compact_cache import CompactCache, _resident
    from .multi_cache import file_stamp
    from . import psv_block_stamp
except ImportError:
    from compact_cache import CompactCache, _resident
    from multi_cache import file_stamp
    import psv_block_stamp


def parse_range(spec):
    fields = spec.rsplit(':', 2)
    if len(fields) == 1:
        path, lo, hi = fields[0], 0, None
    elif len(fields) == 3:
        path, lo, hi = fields[0], int(fields[1]), int(fields[2])
    else:
        raise ValueError('PSV range must be path or path:lo:hi')
    path = Path(path).expanduser().resolve()
    size = path.stat().st_size
    if size % 40:
        raise ValueError(f'{path}: PSV size must be a multiple of 40')
    hi = size // 40 if hi is None else hi
    if not 0 <= lo < hi <= size // 40:
        raise ValueError(f'{path}: invalid PSV range [{lo},{hi})')
    return path, lo, hi


def resident(directory, device):
    directory = Path(directory)
    info = json.loads((directory / 'decoded.json').read_text())
    result = CompactCache.__new__(CompactCache)
    result.device = torch.device(device)
    result.kings = _resident(directory / 'kings.npy', device)
    result.codes = _resident(directory / 'codes.npy', device, signed=True)
    result.shape = (info['rows'], 77)
    result.bases = result.escapes = None
    result.half = torch.tensor([0]*39 + [1]*38, dtype=torch.long, device=device)
    return result


class Chunk:
    def __init__(self, spec, stream, index):
        self.path, self.lo, self.hi = parse_range(spec)
        self.rows = self.hi-self.lo
        self.stream, self.index = stream, index
        self.directory = None

    def resident(self, device):
        return resident(self.directory, device)

    def vector(self, key):
        if key == 'mask':
            if self.stream.max_abs_cp is None:
                return np.ones(self.rows, dtype=np.bool_)
            # Task 231: train only on |score| <= N (int32 first: abs(-32768) overflows int16); validation never asks
            return np.abs(np.load(self.directory / 'evals.npy').astype(np.int32)) <= self.stream.max_abs_cp
        return np.load(self.directory / ('evals.npy' if key == 'labels' else 'wdl.npy')).astype(np.float32)


class Stream:
    def __init__(self, spec, threads=8, max_abs_cp=None, block_stamps=None):
        if not 1 <= threads <= 256:
            raise ValueError('PSV threads must be in 1..256')
        if max_abs_cp is not None and max_abs_cp < 0:
            raise ValueError('PSV max |score| must be >= 0')
        self.max_abs_cp = max_abs_cp
        self.binary = Path(os.environ.get('BINBO', Path(__file__).resolve().parents[1] / 'target/release/binbo-shogi')).resolve()
        if not self.binary.is_file():
            raise ValueError(f'{self.binary}: build the release decoder first')
        data = Path(os.environ.get('DATA_ROOT', Path.home() / 'binbo-shogi-data'))
        scratch = Path(os.environ.get('BINBO_STREAM_SCRATCH', data / 'work/stream_scratch'))
        scratch.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix='psv-', dir=scratch))
        self.threads = threads
        self.chunks = []
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='psv-decode')
        self.pending = None
        self.process = None
        self.lock = threading.Lock()
        self.closed = False
        self.blocks = {}   # 12/14: resolved data path -> BlockStamp (--psv-block-stamps); others are hashed whole
        try:
            if block_stamps is not None:
                self.blocks = psv_block_stamp.load_all(block_stamps)
            if spec is not None:
                specs = [s.strip() for s in spec.split(',')]
                if not all(specs):
                    raise ValueError('--psv-chunks requires nonempty ranges')
                self.chunks = [Chunk(s, self, i) for i, s in enumerate(specs)]
        except BaseException:
            self.close()
            raise

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, index):
        return self.chunks[index]

    def source_stamp(self, path):
        """file_stamp's fields; with a block list for the file, its recorded sha256 instead of a full read now
        (each range is then checked against the blocks when it is decoded)."""
        path = Path(path).expanduser().resolve()
        b = self.blocks.get(path)
        return b.source_stamp() if b is not None else file_stamp(path)

    def identities(self):
        stamps = {}
        result = []
        for c in self.chunks:
            if c.path not in stamps:
                stamps[c.path] = self.source_stamp(c.path)
            result.append(dict(source=stamps[c.path], lo=c.lo, hi=c.hi))
        return result

    def check_blocks_used(self, val_range=None):
        """Every given block list names a file that is trained or validated on (a list for another path, e.g. after
        the data moved, would otherwise leave that file hashed whole without notice)."""
        used = {c.path for c in self.chunks} | ({val_range[0]} if val_range else set())
        unused = sorted(str(p) for p in self.blocks if p not in used)
        if unused:
            raise ValueError(f'--psv-block-stamps for files not in --psv-chunks/--val-psv: {unused}')
        for p in sorted(used):   # at every start and resume: which list this launch checks against
            b = self.blocks.get(p)
            print(f"psv_source {p} check=" + (f'per-range blocks list={b.stamps} list_sha256={b.stamps_sha256}'
                                              if b is not None else 'whole file at start'), flush=True)

    def block_summary(self):
        return [b.summary() for b in self.blocks.values()]

    def decode(self, chunk, name):
        directory = self.root / name
        blocks = self.blocks.get(chunk.path)
        if blocks is None:
            return self._decode(chunk, directory, str(chunk.path))[0]
        # 12/14 (--psv-block-stamps): one open file is checked block by block (stops here, before decoding, on any
        # changed byte) and handed to the decoder as /proc/self/fd/N, so it reads the very file that was checked;
        # after the decoder, a rewrite or replacement in between stops training too.
        fd = os.open(chunk.path, os.O_RDONLY)
        try:
            token = blocks.token(fd)
            n, length, sec = blocks.verify(chunk.lo, chunk.hi, fd)
            directory, log = self._decode(chunk, directory, f'/proc/self/fd/{fd}', quiet=True, pass_fds=(fd,))
            blocks.same_file(token, fd)
        finally:
            os.close(fd)
        blocks.drop(chunk.lo, chunk.hi)
        # the decoder's line and the check's in one line (pre-run review: no other line can come between them; an unused
        # prefetch at a stop has the whole line or none of it)
        print(f'{log.strip()} psv_blocks_ok {name} rows=[{chunk.lo},{chunk.hi}) blocks={n} bytes={length} '
              f'check_seconds={sec:.1f}', flush=True)
        return directory

    def _decode(self, chunk, directory, source, quiet=False, **popen):
        with self.lock:
            if self.closed:
                raise RuntimeError('PSV stream closed')
            proc = subprocess.Popen([str(self.binary), 'psv-compact', source, str(directory),
                                     '--lo', str(chunk.lo), '--hi', str(chunk.hi), '--threads', str(self.threads)],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, **popen)
            self.process = proc
        _, log = proc.communicate()
        with self.lock:
            self.process = None
        if proc.returncode:
            raise RuntimeError(f'PSV decoder failed ({proc.returncode}): {log}')
        if not quiet:
            print(log.strip(), flush=True)
        if json.loads((directory / 'decoded.json').read_text()) != dict(rows=chunk.rows, escapes=0):
            raise ValueError('invalid decoded PSV marker')
        return directory, log

    def prepare(self, index):
        chunk = self.chunks[index]
        if self.pending is None:
            chunk.directory = self.decode(chunk, f'chunk-{index}')
        else:
            pending_index, future = self.pending
            if pending_index != index:
                raise RuntimeError('PSV prefetch cursor mismatch')
            chunk.directory = future.result()
            self.pending = None

    def release(self, index, ahead=True, wrap=False):
        chunk = self.chunks[index]
        # All copies have completed before unlinking (CUDA copies are blocking).
        shutil.rmtree(chunk.directory)
        chunk.directory = None
        # Still at most one chunk decoded ahead: the next one, or (wrap: another epoch follows) the first one.
        nxt = index+1 if index+1 < len(self) else (0 if wrap else None)
        if ahead and nxt is not None:
            self.pending = (nxt, self.executor.submit(self.decode, self.chunks[nxt], f'chunk-{nxt}'))

    def validation(self, spec, device):
        chunk = Chunk(spec, self, -1)
        chunk.directory = self.decode(chunk, 'validation')
        idx = chunk.resident(device)
        evals, wdl = chunk.vector('labels'), chunk.vector('wdl')
        shutil.rmtree(chunk.directory)
        return idx, torch.from_numpy(evals), wdl

    def close(self):
        with self.lock:
            self.closed = True
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()
        self.executor.shutdown(wait=True, cancel_futures=True)
        pool = getattr(self, 'stage_pool', None)       # Task 276 (--chunk-ahead): chunked_cache's helper thread
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        self.staged = None
        shutil.rmtree(self.root)
