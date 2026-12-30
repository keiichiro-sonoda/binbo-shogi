#!/usr/bin/env python3
"""Regression test for compare_same.py (reviews 1 and 2, middle): extra rows, missing keys, nulls and short files must not count as equal."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_same import compare  # noqa: E402

row = {"sfen": "s", "bestmove": "7g7f", "depth": 3, "seldepth": 4, "nodes": 10, "score": "cp 1", "pv": "7g7f"}


def raises(f):
    try:
        f()
    except ValueError:
        return True
    return False


assert compare("static", {"results": [1, 2]}, {"results": [1, 2]}) == (2, 2)
assert compare("static", {"results": [1, 2]}, {"results": [1, 3]}) == (1, 2)
assert raises(lambda: compare("static", {"results": [1, 2]}, {"results": [1, 2, 3]}))  # extra row
assert raises(lambda: compare("static", {"results": []}, {"results": []}))  # empty
assert compare("search", {"results": [row]}, {"results": [dict(row)]}) == (1, 1)
no_score = {k: v for k, v in row.items() if k != "score"}
assert raises(lambda: compare("search", {"results": [no_score]}, {"results": [no_score]}))  # missing on both sides
assert compare("search", {"results": [row]}, {"results": [dict(row, nodes=11)]}) == (0, 1)
null_score = dict(row, score=None)
assert raises(lambda: compare("search", {"results": [null_score]}, {"results": [null_score]}))  # null on both sides (review 2)
assert raises(lambda: compare("static", {"results": [1]}, {"results": [1]}, expect=5000))  # both equally short (review 2)
assert compare("static", {"results": [1, 2]}, {"results": [1, 2]}, expect=2) == (2, 2)
assert raises(lambda: compare("static", {"results": [1, 2]}, {"results": [True, 2]}))  # bool for int (review 3)
empty = dict(row, score="", pv="")
assert raises(lambda: compare("search", {"results": [empty]}, {"results": [empty]}))  # empty strings on both sides (review 3)
assert raises(lambda: compare("search", {"results": [dict(row, nodes=True)]}, {"results": [dict(row, nodes=True)]}))
print("TEST_COMPARE_SAME ok")
