#!/usr/bin/env python3
"""Regression tests for the opt-in 128 MB hash path of the judging tools (xeon_frame.with_hash and friends).

Each case is one way the two hash settings could be mixed up:
a 128 MB record and a default-hash record must never be read as one arm. Offline (no ssh), a few seconds.

    $VENV_PY experiments/alphazero/test_xeon_frame_hash.py        -> XEON_FRAME_HASH_TEST ok (N cases)
"""
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import std_frame  # noqa: E402
import xeon_frame as x  # noqa: E402

A, F, E = std_frame.ANCHORS_TASK203, std_frame.FV_DEFAULT, "task279_fin_c64x4-fx"
HSET, DSET = {"t9h128_c": [1, 2]}, {"t9_c": [1, 2]}
N = 0


def raises(kind, call, what):
    global N
    N += 1
    try:
        call()
    except kind:
        return
    raise AssertionError(f"not refused: {what}")


def same(got, want, what):
    global N
    N += 1
    assert got == want, f"{what}: {got!r} != {want!r}"


def record(directory, name, a, b):
    path = Path(directory) / name
    path.write_text(f"yane-vs-yane-ex seed=1\nyane_options=Threads:1 extra_a=[{a}] extra_b=[{b}] go_a='go nodes 1'\n"
                    "elapsed_ms=1\n", encoding="utf-8")
    return path


def main():
    # the default path: names, commands and parallelism are what they were
    default = x.chunk_list(E, DSET, A, F)
    same(std_frame.hash_mark("std"), None, "std is a default-hash prefix")
    same([std_frame.hash_mark(p) for p in ("conf123", "t283_cf794", "t287_cf807", "h128p28")], [None] * 4,
         "existing prefixes declare no hash")
    same(any("USI_Hash" in str(a) for cmd, _ in default for a in cmd), False, "default commands carry no hash option")
    same((x.PARALLEL, x.GB_PER_GAME), (20, 2.6), "default parallelism and memory estimate")

    # with_hash: both engines get the option, nothing else changes (r1 check 1)
    marked = x.chunk_list(E, HSET, A, F, hash_mb=128)
    hashed = x.with_hash(marked, 128, remote_check=False)
    same([cmd[:len(m)] for (cmd, _), (m, _) in zip(hashed, marked)], [m for m, _ in marked], "command prefix unchanged")
    same({tuple(cmd[-4:]) for cmd, _ in hashed}, {("--a-opt", "USI_Hash=128", "--b-opt", "USI_Hash=128")}, "options")

    # names: an h128 name only through the hash path, and the hash path only with an h128 name (r1 high, r3 high 1)
    raises(ValueError, lambda: x.chunk_list(E, HSET, A, F), "default chunk_list builds an h128 name")
    raises(ValueError, lambda: std_frame.measure_sets(E, sets=HSET, which=A), "default measure_sets reads an h128 set")
    raises(ValueError, lambda: std_frame.tsv_names(Path("."), E, "tanuki", F, [1], "t9h128_c", 56000),
           "tsv_names builds an h128 name without hash_mb")
    raises(ValueError, lambda: x.chunk_list(E, DSET, A, F, hash_mb=128), "hash path with an unmarked set")
    raises(ValueError, lambda: x.with_hash(default, 128, remote_check=False), "with_hash on unmarked names")
    raises(ValueError, lambda: x.with_hash(marked, 64, remote_check=False), "an unmeasured hash size")
    raises(ValueError, lambda: x.with_hash(hashed, 128, remote_check=False), "USI_Hash given twice")

    # option names as the engine matches them: caseless, blanks ignored (r2 high 2, r3 high 2)
    for extra in ("usi_hash=1024", "usi_hash =1024", " USI_HASH=1024"):
        bad = [([*marked[0][0], "--a-opt", extra], marked[0][1])]
        raises(ValueError, lambda bad=bad: x.with_hash(bad, 128, remote_check=False), f"a second hash option {extra!r}")
    with tempfile.TemporaryDirectory() as d:
        ok = record(d, "t9h128_ok.tsv", "USI_Hash:128", "USI_Hash:128")
        same(x.hash_of(ok), (128, 128), "header parse")
        same(x.hash_of(record(d, "t9_default.tsv", "", "")), (None, None), "default header parse")
        x.check_hash([ok], 128)
        raises(ValueError, lambda: x.check_hash([ok], None), "a 128 MB record read as default")
        raises(ValueError, lambda: x.check_hash([record(d, "t9h128_1g.tsv", "", "")], 128), "a default record read as 128")
        raises(ValueError, lambda: x.check_hash([record(d, "t9h128_half.tsv", "USI_Hash:128", "")], 128), "one side only")
        for later in ("usi_hash:1024", "usi_hash :1024", "USI_HASH:1024"):
            two = record(d, "t9h128_two.tsv", f"USI_Hash:128,{later}", "USI_Hash:128")
            raises(ValueError, lambda two=two: x.check_hash([two], 128), f"a later override {later!r} in the header")

        # option files next to an engine or in an eval directory override the command line (r3 high 3, r4 high)
        (Path(d) / "eval_options.txt").write_text("USI_Hash 1024\n", encoding="utf-8")
        cmd = list(marked[0][0])
        cmd[cmd.index("--a-eval") + 1] = Path(d)
        raises(RuntimeError, lambda: x.with_hash([(cmd, marked[0][1])], 128, remote_check=False), "eval_options.txt")
    same(x.local_option_files(marked), [], "no option files next to the real engines and evals")
    real_ssh = x.ssh
    try:   # the same two files on the Xeon (r3 high 3), with a faked ssh answer
        x.ssh = lambda cmd, check=True, capture=False: types.SimpleNamespace(
            stdout="/fake/eval_dirs/e/eval_options.txt\nOPTION_FILES_CHECKED\n")
        raises(RuntimeError, lambda: x.with_hash(marked, 128), "an option file on the Xeon")
        x.ssh = lambda cmd, check=True, capture=False: types.SimpleNamespace(stdout="OPTION_FILES_CHECKED\n")
        same(len(x.with_hash(marked, 128)), len(marked), "no option file on the Xeon")
        x.ssh = lambda cmd, check=True, capture=False: types.SimpleNamespace(stdout="")
        raises(RuntimeError, lambda: x.with_hash(marked, 128), "the Xeon check gave no answer")
    finally:
        x.ssh = real_ssh

    # a file cut short before its header is replayed, not a reason to stop (r6 mid)
    with tempfile.TemporaryDirectory() as d:
        cut = Path(d) / "t9h128_cut.tsv"
        cut.write_text("yane-vs-yane-ex seed=1\n", encoding="utf-8")
        x.check_hash([cut], 128)

    # the reading entry refuses a default-hash record sitting under an h128 name (r1 high, r6 low)
    real_paths = std_frame.paths
    with tempfile.TemporaryDirectory() as d:
        try:
            std_frame.paths = lambda: (*real_paths()[:2], Path(d), *real_paths()[3:])
            one = {"t9h128_c": [1]}
            names = [n for a, nodes in A.items() for n in std_frame.tsv_names(Path(d), E, a, F, [1], "t9h128_c", nodes, 128)]
            for n in names:
                record(d, n.name, "USI_Hash:128", "USI_Hash:128")
            record(d, names[0].name, "", "")
            raises(ValueError, lambda: x.measure_sets_hash(E, 128, one, A), "a default-hash record in a 128 MB arm")
        finally:
            std_frame.paths = real_paths

    # reading: never plays, never falls back to default sets or anchors (r1 high, r2 high 1)
    raises(ValueError, lambda: x.measure_sets_hash(E, 128, HSET, {}), "empty anchors")
    raises(ValueError, lambda: x.measure_sets_hash(E, 128, {}, A), "empty sets")
    raises(ValueError, lambda: x.measure_sets_hash(E, 128, {"t9h128_c": []}, A), "a set without seeds")
    raises(ValueError, lambda: x.measure_sets_hash(E, 128, DSET, A), "an unmarked set")
    raises(RuntimeError, lambda: x.measure_sets_hash(E, 128, HSET, A), "missing chunks (must not play them)")

    # memory estimate and parallelism move together, and can be put back (r1 mid, r2 mid)
    same((x.hash_setup(128), x.GB_PER_GAME), (40, 0.9), "hash_setup(128)")
    same((x.hash_setup(None), x.GB_PER_GAME), (20, 2.6), "hash_setup(None)")
    print(f"XEON_FRAME_HASH_TEST ok ({N} cases)")


if __name__ == "__main__":
    main()
