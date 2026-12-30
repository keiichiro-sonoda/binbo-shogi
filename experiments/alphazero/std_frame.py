#!/usr/bin/env python3
"""Standard anchor frame (docs/evaluation_protocol.md): reusable per-eval anchor games.

Every eval is played at 100,000 nodes against tanuki- Hao @20,000 and AobaNNUE @10,000
nodes (Task 127; Task 108's yardstick was @10,000 / @5,000) on the standard seeds 20272001-08 (8 chunks x 100 games per anchor). Node-fixed
games reproduce, so an eval's games are played once and reused by every later
comparison: TSVs are named std_<eval>_<anchor><nodes>_c<i>_seed<s>_n100.tsv. For the
adopted eval of Task 113 (`task109_student_64m_e24`) the existing Task 113 games are
used as-is (same seeds, same eval, same budgets). The node count is in every file name,
so the old yardstick's games stay on disk and are never mixed into the new one.

Task 118: the eval side may run with a non-default FV_SCALE (`fv`); those games are
named std_<eval>_fv<fv>_... . Confirmation games on fresh seeds use another prefix.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import t106_filter as t106  # noqa: E402
from t103_absolute import paired_series_delta  # noqa: E402

NODES = 100_000
# 2026-12-30: COCO is replaced by NAGISA_V4 and the node counts follow the adopted eval of 12/25. nagisa: the node count
# where the line through five rungs (208 games each) crosses 0.65, not a rung that was played; aoba: 0.659 on its rung.
ANCHORS = {"nagisa": 46_000, "aoba": 160_000}
ANCHORS_TASK318 = {"coco": 112_000, "aoba": 80_000}   # 2026-12-08 .. 12-30 (Task 318; task313_fin_dk15b-full-sfnn1536-e8 0.683 / 0.724, ladder)
# The finished scripts that read the Task 318 values (Tasks 318-347) read the *_TASK318 names instead (a mechanical rename).
# Task 318 (its report §7): tanuki- is replaced by COCO v1.10.2 (the author's decision of 11/29);
# the finished scripts that read the Task 302 values (Tasks 302-316) read the *_TASK302 names below instead (a
# mechanical rename: same names and behaviour); a new task passes ANCHORS / CONFIRM_ANCHORS / NEXT_REF explicitly.
ANCHORS_TASK302 = {"tanuki": 160_000, "aoba": 56_000}   # 2026-11-27 .. 12-08 (Task 302; task299_fin_dl15b-k175-x8-e8-fx 0.618 / 0.663)
# Task 302: every default inside this file, t219_wide, xeon_frame and the scripts of Tasks <= 299 reads the Task 203b
# yardstick below, so a finished task's names and selftests stay as they were; a new task passes ANCHORS explicitly.
ANCHORS_TASK203 = {"tanuki": 56_000, "aoba": 20_000}   # 2026-10-27 .. 11-27 (Task 203b; task202_D16_new 0.632 / 0.666)
ANCHORS_TASK186 = {"tanuki": 40_000, "aoba": 14_000}   # 2026-10-24 .. 10-27; games stay under their own names
ANCHORS_TASK127 = {"tanuki": 20_000, "aoba": 10_000}   # 2026-10-10 .. 10-24; games stay under their own names
OLD_ANCHORS = {"tanuki": 10_000, "aoba": 5_000}   # Task 108 yardstick (Tasks 108-126)
SEEDS = tuple(20272001 + i for i in range(8))
CHUNK = 100
FV_DEFAULT = 16   # YaneuraOu's default; our export folds the cp scale so that out/16 = trained cp
LEGACY = {"task109_student_64m_e24": "task113_frame_adopted"}   # games already on the standard seeds
t106.PARALLEL = int(os.environ.get("FRAME_PARALLEL", "8"))  # Task 141: 8 verified on Xubuntu (identical games, 83°C)
# Task 141 (protocol A, 2026-10-19): the decision pools three seed sets (2,400 paired games per anchor) so the
# adopted eval's frozen games are not one lucky/unlucky 800-game sample (Task 138: its standard-set score was
# ~16 Elo below the other two sets). The adopted eval has all three already; candidates play all three.
# Task 143 (2026-10-19, Codex review of Task 142): yane-vs-yane-ex draws the opening from seed + game/2, so
# chunk seeds 1 apart share almost every opening -- an 8-chunk set had only 57 distinct openings. The sets
# below space chunk seeds 100 apart (each chunk uses 50 openings), giving 400 distinct openings per set.
OLD_SEED_SETS = {"std": SEEDS,
                 "conf135": tuple(20273501 + i for i in range(8)),
                 "conf138": tuple(20273601 + i for i in range(8))}
SEED_SETS = {f"s{b // 1000 % 1000}": tuple(b + 100 * i for i in range(8)) for b in (20280000, 20281000, 20282000)}


# Task 151 (2026-10-21, author's decision): つようら王11micro (MIT, SFNN ka2 + progress8, another lineage than
# tanuki-) is used ONLY for adoption confirmation, not in the routine 3-set frame (it would add ~50% game time).
# Calibrated: the adopted task142 @100k scores 0.673 against micro @11,000 nodes (reports/task151_tsuyou_ladder.md).
CONFIRM_ANCHORS = {"micro": 104_000}   # 2026-12-30 (the adopted eval of 12/25 0.618, ladder)
CONFIRM_ANCHORS_TASK318 = {"micro": 62_000}   # 2026-12-08 .. 12-30 (Task 318, task313_fin_dk15b-full-sfnn1536-e8 0.736, ladder)
CONFIRM_ANCHORS_TASK302 = {"micro": 44_000}   # 2026-11-27 .. 12-08 (Task 302, task299_fin_dl15b-k175-x8-e8-fx 0.649, ladder)
CONFIRM_ANCHORS_TASK203 = {"micro": 22_000}   # 2026-10-27 .. 11-27 (Task 203b, task202_D16_new 0.620); 15_500 (Task 186), 11_000 before

# No reference games at the present yardstick yet: every name is None, so a tool that reads NEXT_REF stops
# (check_next_ref). The next verdict plays both sides itself; whoever plays reference games for reuse fills this in.
NEXT_REF = dict(task=None, ref=None, prefix=None, engine=None, nodes=NODES, sets={}, confirm={},
                anchors=dict(ANCHORS), confirm_anchors={**ANCHORS, **CONFIRM_ANCHORS})
# NEXT_REF_TASK318 (NEXT_REF from 12-08 to 12-30). Task 318 (its report §1): the adopted eval's games at the new yardstick, played once on the
# Xeon with the SFNN 1536 build (`engine`, 820940e unmodified, the frame of Task 313's verdict) at 100k nodes. Only the
# first verdict against this adopted eval pre-registered after the switch commit uses `sets` (it names them as its own
# and does not play the adopted side again), and only the first pre-adoption confirmation against it uses `confirm`;
# "first" is by pre-registration commit order. Not using them is allowed only for the report's machine reasons (the
# adopted eval changed first; the frame's pins, the yardsticks' budgets or the sha256 of the records in
# work/task318/done_sha/ differ). Until that first verdict the frame's engines and target/release/binbo-shogi stay.
# `frame_pins` (under DATA_ROOT) is the frame's sha256 record of Task 318; while the key is here, the pre-push
# yardstick check warns when a pinned engine, net or binbo-shogi differs from it. The commit that
# pre-registers the first verdict removes the key (from then on the verdict's own checks hold the frame). Removed
# 2026-12-10 after Task 322's verdict (NOT_SHOWN, no confirmation games; that experiment's pre-registration §10, §11).
NEXT_REF_TASK318 = dict(task="task318", ref="task313_fin_dk15b-full-sfnn1536-e8", prefix="t318_",
                        engine="engines/net_shape/SFNN_halfkahm2_1536_15_32_k3k3-linux-avx2", nodes=NODES,
                        sets={f"cf{k}": tuple(20_000_000 + 1000 * k + 100 * i for i in range(8)) for k in range(872, 884)},
                        confirm={"cf884": tuple(20_884_000 + 100 * i for i in range(8))},
                        anchors={"coco": 112_000, "aoba": 80_000}, confirm_anchors={"coco": 112_000, "aoba": 80_000,
                                                                                   "micro": 62_000})
# Task 302 (reports/task302_recalibrate.md §1; NEXT_REF from 11-27 to 12-08): the adopted eval's games at the
# yardstick of that time, played once. Only the first verdict against that adopted eval pre-registered after Task 302
# used `sets`, and only the first pre-adoption confirmation against it used `confirm` (Task 313's verdict and
# confirmation); "first" is by pre-registration commit order.
NEXT_REF_TASK302 = dict(task="task302", ref="task299_fin_dl15b-k175-x8-e8-fx", prefix="t302_",
                        sets={f"cf{k}": tuple(20_000_000 + 1000 * k + 100 * i for i in range(8)) for k in range(846, 858)},
                        confirm={"cf858": tuple(20_858_000 + 100 * i for i in range(8))},
                        anchors={"tanuki": 160_000, "aoba": 56_000}, confirm_anchors={"tanuki": 160_000, "aoba": 56_000,
                                                                                     "micro": 44_000})


def check_next_ref(adopted_eval, ref_sets, ref, prefix, current=None):
    """Task 318 (stats review of the switch commit, mid 2): a verdict or confirmation against the adopted eval reads
    NEXT_REF. A tool copied from an older one may still read NEXT_REF_TASK302 (the previous adopted eval's sets,
    already used) and pass its own selftest. Such a tool calls this at its start with the adopted eval named in the
    project map's §1 (the pre-push yardstick check's `adopted`), the reference dict it actually reads, and the
    reference eval name and TSV prefix it actually builds names from; every one of the four is required, and a mismatch
    stops. `current`: only for the finished tools of an earlier yardstick, the *_TASKnnn dict that was NEXT_REF in their
    time (the adopted eval still has to be that dict's, so a copy made for a later adopted eval stops)."""
    now = NEXT_REF if current is None else current
    if now["ref"] is None:
        raise SystemExit("STD_FRAME_NO_NEXT_REF no reference games exist at the present yardstick (NEXT_REF is empty)")
    if ref_sets is not now or now["ref"] != adopted_eval or ref != now["ref"] or prefix != now["prefix"]:
        raise SystemExit(f"STD_FRAME_NEXT_REF_STALE the tool reads {ref_sets.get('task')} ({ref}, {prefix}), "
                         f"NEXT_REF is {now['task']} ({now['ref']}, {now['prefix']}), "
                         f"the adopted eval is {adopted_eval}")


def spaced_set(base):
    """Task 143: a fresh confirmation set whose 8 chunks do not share openings (seeds 100 apart)."""
    return tuple(base + 100 * i for i in range(8))


def paths():
    repo = Path(os.path.realpath(__file__)).parents[2]
    data = Path(os.environ.get("DATA_ROOT", Path.home() / "binbo-shogi-data"))
    logs = Path(os.environ.get("LOGS_DIR", data / "logs"))
    yane = data / "engines/yaneuraou/source/YaneuraOu-by-gcc"
    aoba = data / "engines/aobannue/AobaNNUE"
    anchors = {"tanuki": (yane, data / "engines/yaneuraou/eval"),
               # Task 306 / 318: COCO v1.10.2 (MIT) on tanuki-'s 256 build; its eval dir holds nn.bin and eval_options.txt
               "coco": (yane, data / "engines/coco_v1.10.2/eval"),
               # NAGISA_V4 (keinoda's YaneuraOu release nagisa-v4) on an unmodified upstream 6a8dc2bd build; its eval dir holds
               # the net without its unused 9th stack, progress.bin and the distributed eval_options.txt (FV_SCALE 28)
               "nagisa": (data / "engines/nagisa_v4/YaneuraOu-SFNN_halfkahm2_2304_15_64_progress8-6a8dc2bd-linux-avx2",
                          data / "engines/nagisa_v4/eval"),
               "aoba": (aoba / "source/YaneuraOu-by-gcc", aoba / "eval"),
               # Task 151: built from YaneuraOu GitHub 32165a8 (progress buckets), confirmation only
               "micro": (data / "engines/yaneuraou980/source/YaneuraOu-SFNN_ka2_2048_8_64_progress8",
                         next((data / "public/tsuyouraou11").glob("TuyouraOu11micro-*/"), None))}
    return repo, data, logs, repo / "target/release/binbo-shogi", yane, anchors


def hash_mark(prefix):
    """The hash size (MB) a set prefix declares: its first "_"-separated part ends in h<digits> (t288h128_cf820 -> 128);
    None for the default hash. 11/21: records of another hash size are other games and are read only through
    xeon_frame.measure_sets_hash (reports/judge_speed_hash128.md)."""
    m = re.search(r"h(\d+)$", str(prefix).split("_")[0])
    return int(m.group(1)) if m else None


def tsv_names(logs, eval_name, anchor, fv=FV_DEFAULT, seeds=SEEDS, prefix="std", nodes=None, hash_mb=None):
    if hash_mark(prefix) != hash_mb:   # the default path never builds (plays, reuses, reads) an h<N> name
        raise ValueError(f"set prefix {prefix!r} declares hash {hash_mark(prefix)}, the caller asked for {hash_mb}")
    # Task 186: the file name must carry the budget actually played (a recalibration plays other budgets)
    nodes = nodes or {**ANCHORS_TASK203, **CONFIRM_ANCHORS_TASK203}[anchor]
    if prefix == "std" and fv == FV_DEFAULT and tuple(seeds) == SEEDS and nodes == OLD_ANCHORS.get(anchor):
        stem = LEGACY.get(eval_name, f"std_{eval_name}")
    else:
        stem = f"{prefix}_{eval_name}" + ("" if fv == FV_DEFAULT else f"_fv{fv}")
    return [logs / f"{stem}_{anchor}{nodes}_c{i:02d}_seed{s}_n{CHUNK}.tsv" for i, s in enumerate(seeds)]


def measure(eval_name, env=None, fv=FV_DEFAULT, seeds=SEEDS, prefix="std"):
    """Play (or reuse) the standard frame of `eval_name` (eval side at FV_SCALE `fv`);
    returns {anchor: rows}, failures."""
    repo, data, logs, binbo, yane, anchors = paths()
    eval_dir = data / "eval_dirs" / eval_name
    env = env or dict(os.environ)
    out, failures = {}, []
    for anchor, nodes in ANCHORS_TASK203.items():
        bin_b, eval_b = anchors[anchor]
        tsvs = tsv_names(logs, eval_name, anchor, fv, seeds, prefix, nodes)
        fv_opt = [] if fv == FV_DEFAULT else ["--a-opt", f"FV_SCALE={fv}"]
        commands = [[binbo, "yane-vs-yane-ex", "--a-bin", yane, "--a-eval", eval_dir, *fv_opt, "--a-nodes", NODES,
                     "--b-bin", bin_b, "--b-eval", eval_b, "--b-nodes", nodes, "--seed", s, "--games", CHUNK,
                     "--opening-plies", "6", "--max-plies", "320"] for s in seeds]
        print(f"=== STD_FRAME {eval_name} fv={fv} {prefix} vs {anchor}@{nodes} ===", flush=True)
        t106.run_chunks(commands, tsvs, env, repo)
        rows, bad = t106.combine(tsvs, CHUNK)
        out[anchor] = rows
        failures += bad
    return out, failures


def measure_sets(eval_name, env=None, fv=FV_DEFAULT, sets=None, which=None):
    """Task 141: play (or reuse) `eval_name` on every seed set and anchor, all chunks submitted together so
    `FRAME_PARALLEL` games run at once; returns {set: {anchor: rows}}, failures."""
    repo, data, logs, binbo, yane, anchors = paths()
    sets = sets or SEED_SETS
    use = which or ANCHORS_TASK203  # {anchor: nodes}; CONFIRM_ANCHORS for the micro confirmation (Task 151)
    eval_dir = data / "eval_dirs" / eval_name
    env = env or dict(os.environ)
    fv_opt = [] if fv == FV_DEFAULT else ["--a-opt", f"FV_SCALE={fv}"]
    commands, tsvs, index = [], [], []
    for set_name, seeds in sets.items():
        for anchor, nodes in use.items():
            bin_b, eval_b = anchors[anchor]
            names = tsv_names(logs, eval_name, anchor, fv, seeds, set_name, nodes)
            for s, tsv in zip(seeds, names):
                commands.append([binbo, "yane-vs-yane-ex", "--a-bin", yane, "--a-eval", eval_dir, *fv_opt,
                                 "--a-nodes", NODES, "--b-bin", bin_b, "--b-eval", eval_b, "--b-nodes", nodes,
                                 "--seed", s, "--games", CHUNK, "--opening-plies", "6", "--max-plies", "320"])
                tsvs.append(tsv)
            index.append((set_name, anchor, names))
    print(f"=== STD_FRAME_SETS {eval_name} fv={fv} sets={list(sets)} parallel={t106.PARALLEL} ===", flush=True)
    t106.run_chunks(commands, tsvs, env, repo)
    out, failures = {}, []
    for set_name, anchor, names in index:
        rows, bad = t106.combine(names, CHUNK)
        out.setdefault(set_name, {})[anchor] = rows
        failures += bad
    return out, failures


def delta_sets(cand, base, label):
    """Task 141: pooled (cand - base) over all seed sets and both anchors, paired on shared openings;
    also per anchor and per set (descriptive)."""
    sets = list(base)
    names = list(base[sets[0]])
    pooled = {n: [r for s in sets for r in cand[s][n]] for n in names}
    pooled_b = {n: [r for s in sets for r in base[s][n]] for n in names}
    total, per, bad = delta(pooled, pooled_b, label)
    per_set = {s: delta(cand[s], base[s], f"{label} {s}")[0] for s in sets}
    return total, per, per_set, bad


def delta(cand, base, label):
    """Pooled (cand - base) over both anchors, paired on the shared openings."""
    names = list(base)  # the anchors that were played (ANCHORS, or CONFIRM_ANCHORS)
    a = [r for n in names for r in cand[n]]
    b = [r for n in names for r in base[n]]
    bad = [] if len(a) == len(b) and all(p["opening"] == q["opening"] and p["color"] == q["color"]
                                         for p, q in zip(a, b)) else [f"{label}: openings differ"]
    per = {n: paired_series_delta(cand[n], base[n], label=f"{label} {n}") for n in names}
    return paired_series_delta(a, b, label=label), per, bad
