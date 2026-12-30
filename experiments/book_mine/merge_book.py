#!/usr/bin/env python3
"""The public book with the mined book's positions put in (reports/task304_book_exits.md §4): every position of the
mined book (export_book.py's file, one move per position, binbo's values) replaces the public book's entry for the same
position (board, side to move, hands), or is added when the public book has none; every other public entry is kept as
it is. Both files are sorted by the position's text, and so is the output (BookOnTheFly needs that). Same inputs, same
bytes. No engine.

    $VENV_PY -I experiments/book_mine/merge_book.py --public <user_book1.db> --mined <user_book2.db> --out <dir>/user_book3.db
    $VENV_PY -I experiments/book_mine/merge_book.py selftest
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

HEADER = "#YANEURAOU-DB2016 1.00"
WHITE_LIMIT = -140      # the engine's BookEvalWhiteLimit default (the production settings leave it): white's book moves below it are not played


def blocks(path):
    """(key, [lines]) in file order; key = board, side to move, hands of the 'sfen' line. Comment lines are dropped."""
    key, cur = None, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("sfen "):
                if key is not None:
                    yield key, cur
                key, cur = " ".join(line.split()[1:4]), [line]
            elif line and not line.startswith("#") and key is not None:
                cur.append(line)
    if key is not None:
        yield key, cur


def merge(public, mined, out):
    m = list(blocks(mined))
    keys = [k for k, _ in m]
    if keys != sorted(keys) or len(set(keys)) != len(keys):
        raise SystemExit("the mined book is not sorted by position, or has a position twice")
    mi, counts, prev = 0, {"public_kept": 0, "replaced": 0, "added": 0}, None
    # the mined positions whose move the engine will not play with the production settings (white to move, the value
    # below BookEvalWhiteLimit): there it searches (report §4); counted, so that §5 counts only moves that are played
    counts["mined_below_white_limit"] = sum(1 for k, lines in m if k.split()[1] == "w" and int(lines[1].split()[2]) < WHITE_LIMIT)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(out).with_name(Path(out).name + f".tmp{os.getpid()}")
    h = hashlib.sha256()
    with open(tmp, "w", encoding="utf-8") as f:
        def put(lines):
            text = "\n".join(lines) + "\n"
            f.write(text)
            h.update(text.encode())
        put([HEADER])
        for k, lines in blocks(public):
            if prev is not None and k <= prev:
                raise SystemExit(f"the public book is not sorted by position (at {k})")
            prev = k
            while mi < len(m) and m[mi][0] < k:
                put(m[mi][1]); counts["added"] += 1; mi += 1
            if mi < len(m) and m[mi][0] == k:
                put(m[mi][1]); counts["replaced"] += 1; mi += 1
            else:
                put(lines); counts["public_kept"] += 1
        while mi < len(m):
            put(m[mi][1]); counts["added"] += 1; mi += 1
    os.replace(tmp, out)
    return counts, h.hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    if sys.argv[1:] == ["selftest"]:
        return selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", required=True)
    ap.add_argument("--mined", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out).name not in ("user_book1.db", "user_book2.db", "user_book3.db"):
        raise SystemExit("the engine's BookFile takes user_book1.db .. user_book3.db: name the file so")
    counts, sha = merge(a.public, a.mined, a.out)
    mined_meta = Path(a.mined + ".json")
    meta = dict(counts, public=str(a.public), mined=str(a.mined), sha256=sha,
                mined_sha256=file_sha(a.mined), public_sha256=file_sha(a.public),
                mined_meta_sha256=file_sha(mined_meta) if mined_meta.exists() else None,
                tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    Path(a.out + ".json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"MERGED {json.dumps(counts)} sha256={sha[:16]} -> {a.out}")
    return 0


def selftest():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        pub = d / "pub.db"
        pub.write_text(HEADER + "\nsfen a b - 1\n7g7f none 10 3 1\n2g2f none 5 3 1\nsfen c w - 2\n3c3d none 0 1 1\n"
                       "sfen e w - 2\n8c8d none 0 1 1\n", encoding="utf-8")
        mined = d / "mined.db"
        mined.write_text(HEADER + "\nsfen b0 w - 2\n1c1d none -3 1 1\nsfen c w - 2\n4c4d none -8 2 1\n"
                         "sfen z w - 2\n9c9d none 1 1 1\n", encoding="utf-8")
        out = d / "user_book3.db"
        counts, sha = merge(pub, mined, out)
        assert counts == {"public_kept": 2, "replaced": 1, "added": 2, "mined_below_white_limit": 0}, counts
        got = out.read_text(encoding="utf-8")
        want = (HEADER + "\nsfen a b - 1\n7g7f none 10 3 1\n2g2f none 5 3 1\nsfen b0 w - 2\n1c1d none -3 1 1\n"
                "sfen c w - 2\n4c4d none -8 2 1\nsfen e w - 2\n8c8d none 0 1 1\nsfen z w - 2\n9c9d none 1 1 1\n")
        assert got == want, got
        assert merge(pub, mined, out)[1] == sha                              # same inputs, same bytes
        low = d / "low.db"
        low.write_text(HEADER + "\nsfen c w - 2\n4c4d none -141 2 1\nsfen d w - 2\n5c5d none -140 2 1\n", encoding="utf-8")
        c2, _ = merge(pub, low, d / "new" / "user_book2.db")                  # a folder not made yet is made
        assert c2["mined_below_white_limit"] == 1 and (d / "new" / "user_book2.db").exists(), c2
        bad = d / "bad.db"
        bad.write_text(HEADER + "\nsfen z w - 2\n1c1d none 0 1 1\nsfen a w - 2\n2c2d none 0 1 1\n", encoding="utf-8")
        for args in ((pub, bad), (bad, mined)):
            try:
                merge(*args, d / "user_book1.db")
                raise AssertionError("an unsorted book was merged")
            except SystemExit:
                pass
    print("MERGE_SELFTEST ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
