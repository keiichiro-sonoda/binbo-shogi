"""Per-block sha256 list of a PSV file, so the trainer checks each range when it reads it (12/14).

Before, the trainer read the whole data file at every start and resume to take its sha256 (multi_cache.file_stamp:
179 GB from the external HDD took about an hour, the GPU idle). With a block list made once (by the data builder, or
afterwards by `make`, one full read that also gives the whole-file sha256), the trainer instead hashes the blocks
covering a --psv-chunks / --val-psv range just before the decoder reads that range, and stops on any mismatch.

Every byte the trainer decodes is still compared with a hash taken from the file whose whole sha256 is the recorded
one; only the moment of finding a difference moves from the start to the read of that range.

File format (JSON): format, file (resolved path), size, mtime_ns (at make), sha256 (whole file), block_bytes,
blocks (hex sha256 of bytes [i*B, min((i+1)*B, size)) for i = 0..ceil(size/B)-1), made_at.

    python -m trainer.psv_block_stamp make FILE --out PATH [--block-mib 16] [--expect-sha256 HEX]

Put the list outside the data's directory: some runners record that directory's mtime with the data's stamp
(data_stamp.json's dir_mtime_ns), and a new file there would change it.
    python -m trainer.psv_block_stamp check STAMPS [--lo ROW --hi ROW]     (no range: the whole file)
    python -m trainer.psv_block_stamp selftest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time

FORMAT = 'psv-block-sha256-v1'
ROW = 40
DEFAULT_BLOCK = 16 << 20
READ = 8 << 20


def _drop(fd, offset, length):
    if hasattr(os, 'posix_fadvise') and length > 0:   # a 179 GB pass must not fill the page cache
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)


def make(path, out, block_bytes=DEFAULT_BLOCK, expect_sha256=None, progress_bytes=10 << 30):
    """One pass over the file: the whole-file sha256 and the per-block list. Writes `out` atomically and returns
    the record; with expect_sha256, a different whole sha256 raises and nothing is written. Everything that can be
    checked without reading (the output's directory is writable, the expected sha256's form) is checked first."""
    if block_bytes <= 0:
        raise ValueError('block size must be positive')
    if expect_sha256 is not None and not re.fullmatch('[0-9a-f]{64}', expect_sha256):
        raise ValueError(f'expected sha256 must be 64 lowercase hex digits: {expect_sha256!r}')
    path = Path(path).expanduser().resolve()
    out = Path(out).expanduser()
    if out.resolve() == path or (out.exists() and os.path.samefile(out, path)):
        raise ValueError(f'{out}: the output is the data file itself (nothing read)')
    if not out.parent.is_dir():
        raise ValueError(f'{out.parent}: the output directory does not exist (nothing read)')
    # a temporary file of our own (not a shared name), so two makes to one output never mix their bytes
    fd, tmp = tempfile.mkstemp(prefix=out.name + '.', suffix='.tmp', dir=out.parent)
    os.close(fd)
    tmp = Path(tmp)
    try:
        record = _read(path, block_bytes, expect_sha256, progress_bytes)
        tmp.write_text(json.dumps(record, indent=0) + '\n', encoding='utf-8')
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return record


def _read(path, block_bytes, expect_sha256, progress_bytes):
    t0, next_report = time.time(), progress_bytes
    before = path.stat()
    whole, blocks = hashlib.sha256(), []
    with path.open('rb') as f:
        offset = 0
        while True:
            block = hashlib.sha256()
            n = 0
            while n < block_bytes:
                piece = f.read(min(READ, block_bytes - n))
                if not piece:
                    break
                block.update(piece)
                whole.update(piece)
                n += len(piece)
            if not n:
                break
            blocks.append(block.hexdigest())
            _drop(f.fileno(), offset, n)
            offset += n
            if progress_bytes and offset >= next_report:
                print(f'psv_blocks_progress bytes={offset} of {before.st_size} seconds={time.time() - t0:.0f}',
                      flush=True)
                next_report += progress_bytes
    after = path.stat()
    if offset != before.st_size or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f'{path}: changed while it was read')
    digest = whole.hexdigest()
    if expect_sha256 is not None and digest != expect_sha256:
        raise ValueError(f'{path}: sha256 {digest} is not the expected {expect_sha256}; nothing written')
    return dict(format=FORMAT, file=str(path), size=offset, mtime_ns=after.st_mtime_ns, sha256=digest,
                block_bytes=block_bytes, blocks=blocks, made_at=time.strftime('%F %T'))


class BlockStamp:
    """A loaded block list, checked against the file's current path and size (not its content: that is checked
    range by range in `verify`)."""

    def __init__(self, stamps):
        self.stamps = Path(stamps).expanduser().resolve()
        raw = self.stamps.read_bytes()
        self.stamps_sha256 = hashlib.sha256(raw).hexdigest()
        rec = json.loads(raw)
        if rec.get('format') != FORMAT:
            raise ValueError(f'{self.stamps}: not a {FORMAT} file')
        self.path, self.size, self.sha256 = Path(rec['file']), int(rec['size']), rec['sha256']
        self.block_bytes, self.blocks = int(rec['block_bytes']), list(rec['blocks'])
        if (self.block_bytes <= 0 or len(self.sha256) != 64 or
                len(self.blocks) != -(-self.size // self.block_bytes) or any(len(b) != 64 for b in self.blocks)):
            raise ValueError(f'{self.stamps}: malformed block list')
        size = self.path.stat().st_size
        if size != self.size:
            raise ValueError(f'{self.path}: size {size} differs from the block list ({self.size}, {self.stamps})')

    def source_stamp(self):
        """The same fields as multi_cache.file_stamp (so run identities and resume match either way), with the
        recorded whole-file sha256 instead of reading the file now."""
        stat = self.path.stat()
        if stat.st_size != self.size:
            raise ValueError(f'{self.path}: size {stat.st_size} differs from the block list ({self.size})')
        return dict(path=str(self.path), size=stat.st_size, mtime_ns=stat.st_mtime_ns, sha256=self.sha256)

    def span(self, lo, hi):
        """Rows [lo, hi) -> (first block, end block, byte offset, byte length) of the covering blocks."""
        if not 0 <= lo < hi or hi * ROW > self.size:
            raise ValueError(f'{self.path}: rows [{lo},{hi}) outside the block list')
        first, end = lo * ROW // self.block_bytes, -(-hi * ROW // self.block_bytes)
        offset = first * self.block_bytes
        return first, end, offset, min(end * self.block_bytes, self.size) - offset

    def token(self, fd=None):
        """What would change if the file were rewritten or replaced (taken before `verify`, compared by `same_file`
        after the decoder has read the range: a change between the check and the read stops training too). With an
        open descriptor, both the open file and the path (still the same file)."""
        def key(st):
            return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
        path = key(self.path.stat())
        return path if fd is None else (key(os.fstat(fd)), path)

    def same_file(self, token, fd=None):
        if self.token(fd) != token:
            raise ValueError(f'{self.path}: the file changed while a range was checked and decoded; training stops')

    def verify(self, lo, hi, fd=None):
        """Hash the blocks covering rows [lo, hi); raise on the first mismatch. Leaves them in the page cache for
        the decoder that reads the range next. With fd, reads through that open file (the one the decoder is given).
        Returns (blocks, bytes, seconds)."""
        t0 = time.time()
        first, end, offset, length = self.span(lo, hi)
        with (self.path.open('rb') if fd is None else os.fdopen(os.dup(fd), 'rb')) as f:
            f.seek(offset)
            for i in range(first, end):
                want = min(self.block_bytes, self.size - i * self.block_bytes)
                h, n = hashlib.sha256(), 0
                while n < want:
                    piece = f.read(min(READ, want - n))
                    if not piece:
                        raise ValueError(f'{self.path}: block {i} is short ({n} of {want} bytes)')
                    h.update(piece)
                    n += len(piece)
                if h.hexdigest() != self.blocks[i]:
                    raise ValueError(f'{self.path}: block {i} (bytes {i * self.block_bytes}..'
                                     f'{i * self.block_bytes + want}) differs from the block list {self.stamps}; '
                                     'the data changed, training stops')
        return end - first, length, time.time() - t0

    def drop(self, lo, hi):
        _, _, offset, length = self.span(lo, hi)
        with self.path.open('rb') as f:
            _drop(f.fileno(), offset, length)

    def summary(self):
        return dict(file=str(self.path), stamps=str(self.stamps), stamps_sha256=self.stamps_sha256,
                    sha256=self.sha256, block_bytes=self.block_bytes, blocks=len(self.blocks))


def load_all(spec):
    """Comma list of block-list files -> {resolved data path: BlockStamp}; one list per data file."""
    result = {}
    for s in (x.strip() for x in spec.split(',')):
        if not s:
            raise ValueError('--psv-block-stamps requires nonempty paths')
        b = BlockStamp(s)
        if b.path in result:
            raise ValueError(f'{b.path}: two block lists')
        result[b.path] = b
    return result


def selftest():
    import random
    with tempfile.TemporaryDirectory(prefix='psv-block-test-') as d:
        d = Path(d)
        rng = random.Random(1214)
        data = bytes(rng.getrandbits(8) for _ in range(ROW * 1000))   # 40,000 bytes
        p = d / 'a.bin'
        p.write_bytes(data)
        for bb in (READ, 2 * READ):
            rec = make(p, d / f'a{bb}.json', block_bytes=bb)
            assert rec['sha256'] == hashlib.sha256(data).hexdigest() and len(rec['blocks']) == 1
        # small blocks to exercise the edges
        rec = make(p, d / 'a.json', block_bytes=4096)
        assert len(rec['blocks']) == 10 and rec['blocks'][-1] == hashlib.sha256(data[36864:]).hexdigest()
        b = BlockStamp(d / 'a.json')
        assert b.source_stamp()['sha256'] == hashlib.sha256(data).hexdigest()
        assert b.span(0, 1) == (0, 1, 0, 4096) and b.span(102, 103) == (0, 2, 0, 8192)
        assert b.span(999, 1000) == (9, 10, 36864, 40000 - 36864)
        for lo, hi in ((0, 1000), (0, 7), (500, 600), (999, 1000)):
            b.verify(lo, hi)
        fd = os.open(p, os.O_RDONLY)
        try:
            for k, f in ((1, None), (2, fd)):
                t = b.token(f)
                b.same_file(t, f)
                assert b.verify(0, 1000, f)[0] == 10
                os.utime(p, ns=(k, k))
                try:
                    b.same_file(t, f)
                except ValueError as e:
                    assert 'changed' in str(e)
                else:
                    raise AssertionError('token')
            # the path replaced by another file: the open file is still the checked one, the token sees the swap
            t = b.token(fd)
            os.rename(p, d / 'moved.bin')
            (d / 'a.bin').write_bytes(data)
            b.verify(0, 1000, fd)
            try:
                b.same_file(t, fd)
            except ValueError:
                pass
            else:
                raise AssertionError('swap')
        finally:
            os.close(fd)
        for bad in ((-1, 3), (3, 3), (0, 1001)):
            try:
                b.span(*bad)
            except ValueError:
                pass
            else:
                raise AssertionError(bad)
        for out, want in ((d / 'x.json', '0' * 64), (d / 'x.json', 'ABC'), (d / 'no' / 'x.json', None), (p, None)):
            try:
                make(p, out, expect_sha256=want)
            except ValueError:
                assert not out.exists() or (out == p and p.read_bytes() == data)
            else:
                raise AssertionError((out, want))
        assert sorted(x.name for x in d.iterdir() if x.suffix == '.tmp') == []
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            make(p, d / 'progress.json', block_bytes=4096, progress_bytes=16384)
        assert buf.getvalue().count('psv_blocks_progress') == 2, buf.getvalue()
        # one changed byte in row 520 (block 5): ranges over block 5 stop, others still pass
        q = bytearray(data)
        q[520 * ROW + 3] ^= 1
        p.write_bytes(bytes(q))
        b.verify(0, 500)
        for lo, hi in ((510, 530), (0, 1000), (400, 513)):
            try:
                b.verify(lo, hi)
            except ValueError as e:
                assert 'block 5' in str(e), e
            else:
                raise AssertionError((lo, hi))
        p.write_bytes(data + bytes(ROW))
        try:
            BlockStamp(d / 'a.json')
        except ValueError as e:
            assert 'size' in str(e)
        else:
            raise AssertionError('size')
        p.write_bytes(data)
        try:
            load_all(f'{d / "a.json"},{d / "a.json"}')
        except ValueError:
            pass
        else:
            raise AssertionError('two lists')
    print('psv_block_stamp selftest ok')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('make')
    m.add_argument('file')
    m.add_argument('--out', required=True)
    m.add_argument('--block-mib', type=int, default=DEFAULT_BLOCK >> 20)
    m.add_argument('--expect-sha256')
    c = sub.add_parser('check')
    c.add_argument('stamps')
    c.add_argument('--lo', type=int)
    c.add_argument('--hi', type=int)
    sub.add_parser('selftest')
    a = ap.parse_args(argv)
    if a.cmd == 'selftest':
        selftest()
    elif a.cmd == 'make':
        t0 = time.time()
        rec = make(a.file, a.out, a.block_mib << 20, a.expect_sha256)
        print(f"PSV_BLOCKS_MADE file={rec['file']} size={rec['size']} blocks={len(rec['blocks'])} "
              f"sha256={rec['sha256']} seconds={time.time() - t0:.1f}", flush=True)
    else:
        b = BlockStamp(a.stamps)
        lo = 0 if a.lo is None else a.lo
        hi = b.size // ROW if a.hi is None else a.hi
        n, length, sec = b.verify(lo, hi)
        print(f'PSV_BLOCKS_OK file={b.path} rows=[{lo},{hi}) blocks={n} bytes={length} seconds={sec:.1f}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
