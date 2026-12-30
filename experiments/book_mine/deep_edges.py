#!/usr/bin/env python3
"""The deep re-reading of the edges of the mined book (reports/task300_book_mine.md §15, the gate (c) of §7.6 and §9.2).

The book is the file export_book.py wrote from the tree, played as the engine plays it (positions by their key alone):
our side plays the book's move, the opponent plays as mine.py's weights(). An *edge* is a position where the book
ends (see edges()); its weight is the reach there, its book value b what the tree believes there (book side's view,
TEMPO = 8 off, as in the tree). Its deep value d: the position read once more, alone, at NODES (400 M) nodes,
MultiPV 1, with T400 off (below) and turned to the book side's view (a mate score is only turned). The gap is
min(d, CAP) - min(b, CAP): a drop that stays above CAP (a won position that is a little less won) is no gap.

T400: a reading sees its own side to move better than the reading one ply later; at 30 M nodes the tree takes 8 off.
For 400 M nodes it is measured on the dev half before the check half is read: pairs (parent, edge), CALIB_N of them,
fixed before any reading: the dev-half edges the opponent reaches by its parent's first line, most reached first
(drawn or not); both positions are read at 400 M. When the parent's deep best move is that move (and neither value is
a mate), the pair says (C + c) / 2, C and c the two raw deep values each from its side to move. T400 = the rounded
mean over those pairs. With fewer than MIN_PAIRS of them there is no T400: the gate is not decided (report §15.4).

  plan       the edges, the split (sha256 of the key: even first byte -> dev, odd -> check), the draws (per half DRAWS
             with replacement, probability proportional to the weight, seeded by the tree's sha256; 2 x DRAWS when the
             check half has fewer than MIN_DISTINCT distinct positions), the calibration pairs. Writes draws.json,
             dev/plan.jsonl (the dev draws + the calibration parents), check/plan.jsonl. Made once.
  run        reads one plan (<out>/dev or <out>/check): one engine per CPU, one thread, a fresh engine per position
             (the number of workers changes nothing). STOP file / SIGTERM stops; remove STOP, the same command goes on.
             The check half is refused before calib.json is there.
  calibrate  every dev row read -> calib.json (T400 and its pairs). Made once.
  judge      every draw read. Per half: share(gap <= GAP_BAD), share(d <= DEEP_BAD), means (clipped to +-CLIP).
             The gate (report §15.4) on the check half only: PASS when share(gap <= GAP_BAD) <= G1 and
             share(d <= DEEP_BAD) <= G2. The dev half is described only.
  selftest   no engine.
"""
import argparse
import hashlib
import json
import os
import random
import signal
import statistics as stt
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mine  # noqa: E402
import export_book  # noqa: E402

rp, bp = mine.rp, mine.bp
NODES, MULTIPV, HASH_MB = 400_000_000, 1, 512
DRAWS, MIN_DISTINCT, MIN_PAIRS, CALIB_N = 100, 50, 5, 30
GAP_BAD, DEEP_BAD, CAP = -100, -200, 100   # report §15.4
G1, G2 = 0.15, 0.10
CLIP = 2000
LIMIT_S = 2400                          # one position: about 8 minutes are expected
MAX_STEPS = 10_000                      # edges(): moves a line may take before what is left counts as `repeat`


def tree_sha(folder):
    h = hashlib.sha256()
    for p in sorted((Path(folder) / "results").glob("*.jsonl")):
        h.update(p.read_bytes())
    return h.hexdigest()


def edges(tree, db):
    """([{key, moves, reach, kind, b, legal}] sorted by key, {where the rest of the reach went}) of the book `db` (the
    file export_book.py wrote: {key: (ply, move, value, depth)}) played on the tree, as the engine plays it: positions
    go by their key alone (IgnoreBookPly), whatever ply the tree read them at.
      our position in the book            -> the book's move
      our position not in the book         -> an edge: `out` (read: b = the tree's value) or `unread` (b: see below)
      the opponent's read position, live   -> the moves of tree.weights() (as mine.py mines)
      the opponent's read position, not live (|V| > EVAL_LIMIT or ply >= MAX_PLY at its read ply) -> `stopped`
      the opponent's unread position       -> `unread`
    b of an unread edge: the value of the move that leads there at its parent on the smallest path, from the book
    side: our parent -> the book's value of its move; the opponent's parent -> its line value of the move, or (a move
    in none of its lines) the tree's value of that parent. A move that leaves no legal move ends the game (`mate`). A
    line may come back to a position (a repetition) and go round again; the reach is pushed until it has left, and
    what is still going round after MAX_STEPS moves is `repeat`."""
    N = tree.nodes
    V = tree.values()

    def bview(v, own):
        return v if own else -v

    def live(n):
        return n.ply < tree.max_ply and abs(V[n.key]) <= mine.EVAL_LIMIT

    def going_on(k, own):
        n = N.get(k)
        return (k in db) if own else (n is not None and live(n))

    def moves_of(k, own):
        if own:
            return {db[k][1]: 1.0}
        return tree.weights(N[k], V)

    def kid(k, m):
        b = mine.cshogi.Board(k + " 1")
        b.push_usi(m)
        return bp.key(b.sfen()), len(list(b.legal_moves))
    start = mine.START_KEY
    own0 = tree.is_own(0)
    if not going_on(start, own0):
        raise ValueError("the start position does not go on")
    # the positions that go on, level by level from the start (a level = the number of moves): the smallest path
    # (length, then text) of every position, and every move out of it
    def end_of(k, own, m, ck):
        n_c = N.get(ck)
        if n_c is not None:
            return ("out" if not own else "stopped"), bview(V[ck], not own)
        if own:
            return "unread", db[k][2]
        lv = N[k].line_val.get(m)
        return "unread", (bview(lv, False) if lv is not None else bview(V[k], False))
    path, side, ms_of = {start: []}, {start: own0}, {}
    level = [start]
    while level:
        nxt = {}
        for k in level:
            own = side[k]
            ms = []
            for m, w in sorted(moves_of(k, own).items()):
                ck, nleg = kid(k, m)
                ms.append((m, w, ck, nleg))
                if nleg and going_on(ck, not own) and ck not in path:
                    p = path[k] + [m]
                    if ck not in nxt or (len(p), p) < (len(nxt[ck][0]), nxt[ck][0]):
                        nxt[ck] = (p, not own)
            ms_of[k] = ms
        for ck, (p, own) in nxt.items():
            path[ck], side[ck] = p, own
        level = sorted(nxt)
    # the reach: mass pushed along the moves until it has left the positions that go on (an absorbing chain; a
    # line that comes back to a position goes round again). What is still inside after MAX_STEPS is `repeat`
    ends, rest = {}, {"mate": 0.0, "repeat": 0.0}
    for k, (own, ms) in ((k, (side[k], ms_of[k])) for k in sorted(ms_of)):
        for m, w, ck, nleg in ms:
            if nleg and not going_on(ck, not own):
                kind, b = end_of(k, own, m, ck)
                p = path[k] + [m]
                e = ends.get(ck)
                if e is None:
                    ends[ck] = {"key": ck, "moves": p, "reach": 0.0, "kind": kind, "b": b, "legal": nleg,
                                "parent": k, "move": m}
                elif (len(p), p) < (len(e["moves"]), e["moves"]):
                    e.update(moves=p, kind=kind, b=b, parent=k, move=m)
    mass = {start: 1.0}
    for _ in range(MAX_STEPS):
        new = {}
        for k, r in mass.items():
            for m, w, ck, nleg in ms_of[k]:
                x = r * w
                if nleg == 0:
                    rest["mate"] += x
                elif ck in path:
                    new[ck] = new.get(ck, 0.0) + x
                else:
                    ends[ck]["reach"] += x
        mass = {k: r for k, r in new.items() if r > 0.0}
        if sum(mass.values()) < 1e-15:
            break
    rest["repeat"] += sum(mass.values())
    ends = {k: e for k, e in ends.items() if e["reach"] > 0.0}
    out = sorted(ends.values(), key=lambda e: e["key"])
    total = sum(e["reach"] for e in out) + rest["mate"] + rest["repeat"]
    assert abs(total - 1.0) < 1e-9, (total, rest)
    return out, rest


def _board(moves):
    b = mine.cshogi.Board()
    for m in moves:
        b.push_usi(m)
    return b


def half_of(key):
    return "dev" if hashlib.sha256(key.encode()).digest()[0] % 2 == 0 else "check"


def draw(es, n, seed):
    """n keys drawn with replacement, probability proportional to reach (a fixed order of es, a seeded generator)."""
    rng = random.Random(seed)
    return rng.choices([e["key"] for e in es], weights=[e["reach"] for e in es], k=n) if es else []


def row_of(tree, key, moves, reach, legal):
    return {"id": mine.row_id(key), "key": key, "moves": moves, "side": tree.side,
            "kind": "own" if tree.is_own(len(moves)) else "opp", "ply": len(moves), "reach": reach, "legal": legal}


def make_plan(tree, db, seed):
    es, rest = edges(tree, db)
    N = tree.nodes
    halves = {h: [e for e in es if half_of(e["key"]) == h] for h in ("dev", "check")}
    n = DRAWS
    draws = {h: draw(halves[h], n, f"{seed}:{h}") for h in halves}
    rule = "draws per half = DRAWS"
    if len(set(draws["check"])) < MIN_DISTINCT:
        n = 2 * DRAWS
        draws = {h: draw(halves[h], n, f"{seed}:{h}") for h in halves}
        rule = "the check half had fewer than MIN_DISTINCT distinct positions: 2 x DRAWS per half"
    by = {e["key"]: e for e in es}
    calib = []                      # dev edges the opponent reaches by its parent's first line (the parent was read)
    for e in sorted(halves["dev"], key=lambda e: (-e["reach"], e["key"])):
        p = N.get(e["parent"])
        if e["kind"] == "unread" and p is not None and not p.own and p.raw[0][0] == e["move"]:
            calib.append({"edge": e["key"], "parent": p.key, "move": e["move"], "parent_moves": e["moves"][:-1]})
        if len(calib) == CALIB_N:
            break
    plans = {"check": [row_of(tree, k, by[k]["moves"], by[k]["reach"], by[k]["legal"])
                       for k in sorted(set(draws["check"]))]}
    dev = {k: row_of(tree, k, by[k]["moves"], by[k]["reach"], by[k]["legal"]) for k in sorted(set(draws["dev"]))}
    for c in calib:
        e = by[c["edge"]]
        if c["edge"] not in dev:
            dev[c["edge"]] = row_of(tree, c["edge"], e["moves"], e["reach"], e["legal"])
        if c["parent"] not in dev:
            dev[c["parent"]] = row_of(tree, c["parent"], c["parent_moves"], 0.0,
                                      len(mine.legal_usi(_board(c["parent_moves"]))))
    plans["dev"] = [dev[k] for k in sorted(dev)]
    meta = {"edges": len(es), "reach_total": sum(e["reach"] for e in es), "rest": rest,
            "by_kind": {k: sum(1 for e in es if e["kind"] == k) for k in ("unread", "out", "stopped")},
            "reach_by_kind": {k: sum(e["reach"] for e in es if e["kind"] == k) for k in ("unread", "out", "stopped")},
            "halves": {h: {"edges": len(halves[h]), "reach": sum(e["reach"] for e in halves[h]),
                           "draws": len(draws[h]), "distinct": len(set(draws[h]))} for h in halves},
            "draws_per_half": n, "rule": rule, "calib_pairs": len(calib),
            "rows": {h: len(plans[h]) for h in plans}}
    return plans, {"edges": es, "draws": draws, "calib": calib, "meta": meta}


def raw_value(res):
    return rp.value(res["lines"]["1"])


def is_mate(v):
    return abs(v) >= mine.MATE - 1000


def calibrate(info, results):
    """(T400 or None, the pairs used, how): see the module text. results: {key: result} of the dev rows."""
    pairs = []
    for c in info["calib"]:
        pr, er = results[c["parent"]], results[c["edge"]]
        C, cc = raw_value(pr), raw_value(er)
        if not is_mate(C) and not is_mate(cc):
            pairs.append({"edge": c["edge"], "parent": c["parent"], "ply": len(c["parent_moves"]) + 1, "C": C, "c": cc,
                          "half_sum": (C + cc) / 2, "same_move": pr["lines"]["1"]["pv"][0] == c["move"]})
    used = [x for x in pairs if x["same_move"]]
    if len(used) < MIN_PAIRS:
        return None, used, "fewer than MIN_PAIRS pairs with the same move: no T400, the gate is not decided"
    return round(stt.mean(u["half_sum"] for u in used)), used, "same move"


def deep_value(res, ply, tree, t400):
    """The deep reading's value from the book side's view, t400 off (a mate score is only turned)."""
    v = raw_value(res)
    v = v if is_mate(v) else v - t400
    return v if tree.is_own(ply) else -v


def judge(info, results, tree, t400):
    """results: {key: result} of every row of both halves."""
    by = {e["key"]: e for e in info["edges"]}
    out = {"t400": t400}
    clip = lambda x: max(-CLIP, min(CLIP, x))  # noqa: E731
    for h, keys in info["draws"].items():
        missing = {k for k in keys if k not in results}
        if missing:
            raise SystemExit(f"{len(missing)} drawn positions of the {h} half are not read")
        gaps, deeps = [], []
        for k in keys:
            e = by[k]
            d = deep_value(results[k], len(e["moves"]), tree, t400)
            gaps.append(min(d, CAP) - min(e["b"], CAP))
            deeps.append(d)
        n = len(keys)
        out[h] = {"draws": n, "distinct": len(set(keys)),
                  "share_gap_bad": sum(g <= GAP_BAD for g in gaps) / n,
                  "share_deep_bad": sum(d <= DEEP_BAD for d in deeps) / n,
                  "mean_gap": sum(map(clip, gaps)) / n, "mean_deep": sum(map(clip, deeps)) / n,
                  "mean_b": sum(clip(by[k]["b"]) for k in keys) / n}
    c = out["check"]
    out["gate"] = "PASS" if c["share_gap_bad"] <= G1 and c["share_deep_bad"] <= G2 else "FAIL"
    return out


def load_tree(a):
    folder = Path(os.path.expanduser(a.tree))
    sha = tree_sha(folder)
    if sha != a.expect:
        raise SystemExit(f"the tree's results are not the registered ones ({sha[:16]})")
    frozen = json.loads((folder / "run.json").read_text(encoding="utf-8"))["frozen"]
    fg, _ = mine.load_fg(os.path.expanduser(a.fg))
    book = bp.load_book(os.path.expanduser(a.book)) if a.book else None
    t = mine.Tree(frozen["side"], fg, book, multipv=int(frozen["options"]["MultiPV"]), node_limit=frozen["nodes"])
    took, torn = mine.load_results(folder / "results", t)
    if torn:
        raise SystemExit("a torn line in the tree's results")
    db_path = Path(os.path.expanduser(a.db))
    if rp.sha256(db_path) != a.expect_db:
        raise SystemExit("the book file is not the registered one")
    return t, sha, took, export_book.read_db(db_path)


def cmd_plan(a):
    t, sha, took, db = load_tree(a)
    plans, info = make_plan(t, db, sha)
    out = Path(os.path.expanduser(a.out))
    if (out / "draws.json").exists():
        raise SystemExit(f"{out / 'draws.json'} is there: a plan is made once")
    info["meta"] |= {"tree_sha256": sha, "db_sha256": a.expect_db, "positions": took, "tempo": t.tempo,
                     "tool_sha256": rp.sha256(__file__), "mine_sha256": rp.sha256(mine.__file__),
                     "made": time.strftime("%F %T")}
    shas = {}
    for h, rows in plans.items():
        (out / h).mkdir(parents=True, exist_ok=True)
        body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        (out / h / "plan.jsonl").write_text(body, encoding="utf-8")
        shas[h] = hashlib.sha256(body.encode()).hexdigest()
    info["meta"]["plan_sha256"] = shas
    rp.write_json(out / "draws.json", info)
    m = info["meta"]
    print(f"DEEP_PLAN edges={m['edges']} by_kind={json.dumps(m['by_kind'])} "
          f"reach_by_kind={json.dumps({k: round(v, 4) for k, v in m['reach_by_kind'].items()})} "
          f"rest={json.dumps({k: round(v, 4) for k, v in m['rest'].items()})} reach_total={m['reach_total']:.4f} "
          f"halves={json.dumps(m['halves'])} draws_per_half={m['draws_per_half']} calib_pairs={m['calib_pairs']} "
          f"rows={json.dumps(m['rows'])} draws_sha256={rp.sha256(out / 'draws.json')[:16]} "
          f"plan_sha256={json.dumps({h: v[:16] for h, v in shas.items()})} -> {out}")
    return 0


def frozen_of(a, rows, plan_sha):
    got = (rp.sha256(a.engine), rp.sha256(Path(a.eval_dir) / "nn.bin"))
    if got != (mine.ENGINE_SHA, mine.EVAL_SHA):
        raise SystemExit("the engine or the evaluation file is not the one the tree was read with")
    return {"plan_sha256": plan_sha, "rows": len(rows), "engine_sha256": got[0], "eval_sha256": got[1],
            "nodes": NODES, "options": rp.options(a.eval_dir, HASH_MB, MULTIPV), "reader_sha256": mine.reader_sha()}


def cmd_run(a):
    """read_positions.cmd_run with the reader of mine.py (the position alone) and this plan's numbers."""
    out = Path(os.path.expanduser(a.out))
    run_id = f"{os.getpid()}.{int(time.time() * 1000)}"
    own = out / "runs" / f"{run_id}.log"
    own.parent.mkdir(parents=True, exist_ok=True)

    def log(x):
        with open(own, "a", encoding="utf-8") as f:
            f.write(x + "\n")
        print(x, flush=True)
    log(f"DEEP_TRY run={run_id} out={out} cpus={a.cpus} nodes={NODES} {time.strftime('%F %T')}")
    lockdir, locked, rc = out / "lock", False, "error"
    try:
        if out.name == "check" and not (out.parent / "calib.json").exists():
            raise SystemExit("the check half is read after calib.json is made (report §15.2)")
        if out.name not in ("dev", "check"):
            raise SystemExit("--out is <plan dir>/dev or <plan dir>/check")
        rows, plan_sha = rp.load_plan(out / "plan.jsonl")
        if plan_sha != a.expect_plan:
            raise SystemExit("plan.jsonl is not the registered one")
        calib_sha = None
        if out.name == "check":
            calib_sha = rp.sha256(out.parent / "calib.json")
            if calib_sha != a.expect_calib:
                raise SystemExit("calib.json is not the committed one")
        cpus = rp.parse_cpus(a.cpus)
        frozen = frozen_of(a, rows, plan_sha) | {"calib_sha256": calib_sha}
        try:
            lockdir.mkdir()
        except FileExistsError:
            raise SystemExit(f"{lockdir} exists: another run is on this directory (or one was killed: remove it by hand)")
        locked = True
        rec = out / "run.json"
        if rec.exists():
            if json.loads(rec.read_text(encoding="utf-8"))["frozen"] != frozen:
                raise SystemExit(f"{rec} was made with other settings; a continuation needs the same ones")
        else:
            rp.write_json(rec, {"frozen": frozen, "started": time.strftime("%F %T")})
        have = rp.load_results(out / "pos", rows)
        todo = sorted((r for r in rows if r["id"] not in have), key=lambda r: (-r["reach"], r["id"]))
        log(f"DEEP_START run={run_id} out={out.name} plan={len(rows)} plan_sha256={plan_sha[:16]} already={len(have)} "
            f"todo={len(todo)} workers={len(cpus)} cpus={a.cpus} nodes={NODES} multipv={MULTIPV} hash_mb={HASH_MB} "
            f"up_since={rp.uptime_since().replace(' ', 'T')} {time.strftime('%F %T')}")
        run = mine.Reader(todo, out, {"engine": a.engine, "options": frozen["options"], "nodes": NODES}, cpus, log)
        rc = run.run(limit_s=LIMIT_S) if todo else 0
        log(f"DEEP_STOP_REASON run={run_id} read={run.done if todo else 0} errors={run.errors if todo else 0} "
            f"{time.strftime('%F %T')}")
        rc = 143 if rp.SIGNALLED else rc
        return rc
    except SystemExit as e:
        rc = f"refused: {e}"
        raise
    finally:
        log(f"DEEP_END run={run_id} rc={rc} {time.strftime('%F %T')}")
        if locked:
            lockdir.rmdir()


def checked_results(out, h, expect_plan, calib_sha=None):
    """{key: result} of a half, after checking its plan and its run's settings against the registered ones."""
    d = out / h
    if rp.sha256(d / "plan.jsonl") != expect_plan:
        raise SystemExit(f"{h}/plan.jsonl is not the registered one")
    rows, plan_sha = rp.load_plan(d / "plan.jsonl")
    fz = json.loads((d / "run.json").read_text(encoding="utf-8"))["frozen"]
    want = {"plan_sha256": plan_sha, "rows": len(rows), "engine_sha256": mine.ENGINE_SHA, "eval_sha256": mine.EVAL_SHA,
            "nodes": NODES, "reader_sha256": mine.reader_sha(), "calib_sha256": calib_sha}
    if {k: fz.get(k) for k in want} != want or fz["options"]["MultiPV"] != str(MULTIPV) \
            or fz["options"]["USI_Hash"] != str(HASH_MB) or fz["options"]["Threads"] != "1":
        raise SystemExit(f"the run of {h} has other settings than the registered ones")
    res = rp.load_results(d / "pos", rows)
    if len(res) != len(rows):
        raise SystemExit(f"{len(rows) - len(res)} rows of {h} are not read")
    key = {r["id"]: r["key"] for r in rows}
    return {key[i]: r for i, r in res.items()}


def info_of(a, sha):
    out = Path(os.path.expanduser(a.out))
    if rp.sha256(out / "draws.json") != a.expect_draws:
        raise SystemExit("draws.json is not the registered one")
    info = json.loads((out / "draws.json").read_text(encoding="utf-8"))
    if info["meta"]["tree_sha256"] != sha or info["meta"]["db_sha256"] != a.expect_db:
        raise SystemExit("the plan was made from another tree or book")
    return out, info


def cmd_calibrate(a):
    t, sha, _, _ = load_tree(a)
    out, info = info_of(a, sha)
    if (out / "calib.json").exists():
        raise SystemExit("calib.json is there: it is made once")
    res = checked_results(out, "dev", info["meta"]["plan_sha256"]["dev"])
    t400, used, how = calibrate(info, res)
    sums = [u["half_sum"] for u in used]
    bands = {b: [u["half_sum"] for u in used if (u["ply"] < 12) == (b == "ply<12")] for b in ("ply<12", "ply>=12")}
    rec = {"t400": t400, "how": how, "pairs": len(info["calib"]), "used": used, "mean": stt.mean(sums) if sums else None,
           "sd": stt.stdev(sums) if len(sums) > 1 else None,
           "by_ply_described_only": {b: [len(x), stt.mean(x) if x else None] for b, x in bands.items()},
           "made": time.strftime("%F %T"), "tool_sha256": rp.sha256(__file__)}
    rp.write_json(out / "calib.json", rec)
    print(f"DEEP_CALIB t400={t400} how={how!r} pairs={len(info['calib'])} used={len(used)} mean={rec['mean']} sd={rec['sd']} "
          f"calib_sha256={rp.sha256(out / 'calib.json')[:16]}")
    return 0


def cmd_judge(a):
    t, sha, _, _ = load_tree(a)
    out, info = info_of(a, sha)
    if rp.sha256(out / "calib.json") != a.expect_calib:
        raise SystemExit("calib.json is not the registered one")
    cal = json.loads((out / "calib.json").read_text(encoding="utf-8"))
    if cal["tool_sha256"] != rp.sha256(__file__):
        raise SystemExit("calib.json was made by another version of this tool")
    t400 = cal["t400"]
    if t400 is None:
        raise SystemExit("calib.json has no T400 (too few pairs): the gate is not decided (report §15.4)")
    res = checked_results(out, "dev", info["meta"]["plan_sha256"]["dev"])
    res |= checked_results(out, "check", info["meta"]["plan_sha256"]["check"], a.expect_calib)
    r = judge(info, res, t, t400)
    for h in ("check", "dev"):
        x = r[h]
        print(f"DEEP_JUDGE half={h} draws={x['draws']} distinct={x['distinct']} share_gap_le_{GAP_BAD}="
              f"{x['share_gap_bad']:.3f} share_deep_le_{DEEP_BAD}={x['share_deep_bad']:.3f} mean_gap={x['mean_gap']:.1f} "
              f"mean_deep={x['mean_deep']:.1f} mean_book={x['mean_b']:.1f} t400={t400}")
    print(f"DEEP_GATE {r['gate']} (check half: share_gap <= {G1} and share_deep <= {G2})")
    rp.write_json(out / "judge.json", r | {"made": time.strftime("%F %T"), "tool_sha256": rp.sha256(__file__)})
    return 0


def selftest():
    res, key = mine._res, mine._key

    def book_of(t):
        return export_book.parse_db(export_book.book_text(export_book.entries(t)[0]))
    t = mine.Tree("white", {}, tempo=8)
    t.add(res([], [("7g7f", 20), ("2g2f", 18)]))                       # black
    t.add(res(["7g7f"], [("3c3d", -10), ("8c8d", -30)]))               # white
    t.add(res(["2g2f"], [("8c8d", 500), ("3c3d", 480)]))               # white: 2g2f is now far below 7g7f for black
    t.add(res(["7g7f", "3c3d"], [("2g2f", 25)]))                       # black: its move leads to an unread position
    db = book_of(t)
    es, rest = edges(t, db)
    es = {e["key"]: e for e in es}
    k_un = key(["7g7f", "3c3d", "2g2f"])
    # black follows 7g7f only (2g2f is far below once read); the book plays 3c3d; black's best leads to an unread
    # position: one edge. Its value: black's line 25 - 8 = 17 for black -> -17 for white
    assert set(es) == {k_un} and es[k_un]["kind"] == "unread" and es[k_un]["b"] == -17, es
    assert abs(es[k_un]["reach"] - 1.0) < 1e-12 and rest == {"mate": 0.0, "repeat": 0.0}
    # our position not in the book: an `out` edge with the tree's value
    db2 = dict(db)
    db2.pop(key(["7g7f"]))
    es2 = {e["key"]: e for e in edges(t, db2)[0]}
    assert set(es2) == {key(["7g7f"])} and es2[key(["7g7f"])]["kind"] == "out" and es2[key(["7g7f"])]["b"] == -17
    # an opponent's read position beyond the limit: `stopped`
    t3 = mine.Tree("white", {}, max_ply=2, tempo=0)                   # the tree stops at ply 2
    t3.add(res([], [("7g7f", 0)]))
    t3.add(res(["7g7f"], [("3c3d", 0)]))
    t3.add(res(["7g7f", "3c3d"], [("2g2f", 30)]))
    es3 = {e["key"]: e for e in edges(t3, book_of(t3))[0]}
    assert set(es3) == {key(["7g7f", "3c3d"])} and es3[key(["7g7f", "3c3d"])]["kind"] == "stopped"
    assert es3[key(["7g7f", "3c3d"])]["b"] == -30
    # positions go by their key: a position the tree read at another ply is followed (the reviewer's case). The kings
    # go out and back: after 5i5h 5a5b 5h5i 5b5a black is at the start position again (read at ply 0): a repetition
    t4 = mine.Tree("white", {mine.START_KEY: {"5i5h": 1, "7g7f": 1}}, tempo=0)
    t4.add(res([], [("7g7f", 10)]))
    t4.add(res(["7g7f"], [("3c3d", 0)]))
    t4.add(res(["5i5h"], [("5a5b", 0)]))
    t4.add(res(["5i5h", "5a5b"], [("5h5i", 0)]))
    t4.add(res(["5i5h", "5a5b", "5h5i"], [("5b5a", 0)]))
    t4.add(res(["7g7f", "3c3d"], [("5i5h", 0)]))
    k_j = key(["7g7f", "3c3d", "5i5h"])                              # white to move, not read
    es4, rest4 = edges(t4, book_of(t4))
    by4 = {e["key"]: e for e in es4}
    # the line that goes round leaves through 7g7f in the end: everything reaches the edge, nothing is `repeat`
    assert rest4["repeat"] < 1e-12 and abs(sum(e["reach"] for e in es4) - 1) < 1e-12, (es4, rest4)
    assert k_j in by4 and by4[k_j]["kind"] == "unread"
    # a line that only goes round: everything is `repeat`
    t5 = mine.Tree("white", {}, tempo=0)
    t5.add(res([], [("5i5h", 0)]))
    t5.add(res(["5i5h"], [("5a5b", 0)]))
    t5.add(res(["5i5h", "5a5b"], [("5h5i", 0)]))
    t5.add(res(["5i5h", "5a5b", "5h5i"], [("5b5a", 0)]))
    es5, rest5 = edges(t5, book_of(t5))
    assert es5 == [] and abs(rest5["repeat"] - 1) < 1e-12, (es5, rest5)
    # two lines that meet (7g7f 3c3d 2g2f 8c8d and 2g2f 8c8d 7g7f 3c3d): the reach of both arrives at one edge
    t6 = mine.Tree("white", {}, tempo=0)
    t6.add(res([], [("7g7f", 0), ("2g2f", 0)]))
    t6.add(res(["7g7f"], [("3c3d", 0)]))
    t6.add(res(["2g2f"], [("8c8d", 0)]))
    t6.add(res(["7g7f", "3c3d"], [("2g2f", 0)]))
    t6.add(res(["2g2f", "8c8d"], [("7g7f", 0)]))
    t6.add(res(["7g7f", "3c3d", "2g2f"], [("8c8d", 0)]))
    t6.add(res(["2g2f", "8c8d", "7g7f"], [("3c3d", 0)]))
    es6, rest6 = edges(t6, book_of(t6))
    k_meet = key(["7g7f", "3c3d", "2g2f", "8c8d"])
    assert [e["key"] for e in es6] == [k_meet] and abs(es6[0]["reach"] - 1) < 1e-12, (es6, rest6)
    assert es6[0]["moves"] == ["2g2f", "8c8d", "7g7f", "3c3d"], es6[0]["moves"]        # same length: the text order
    # an opponent's move outside its lines: the parent's value from the book side
    t2 = mine.Tree("white", {mine.START_KEY: {"5g5f": 3}}, tempo=0)
    t2.add(res([], [("7g7f", 20)]))
    e2 = {e["moves"][-1]: e for e in edges(t2, {})[0]}
    assert e2["5g5f"]["b"] == -20 and e2["7g7f"]["b"] == -20, e2
    # the split and the draws are fixed by the keys and the seed
    assert {half_of(key(m)) for m in (["7g7f"], ["2g2f"], [], ["5g5f"], ["7g7f", "3c3d"], ["2g2f", "8c8d"])} == {"dev", "check"}
    es_l = edges(t2, {})[0]
    assert draw(es_l, 50, "s") == draw(es_l, 50, "s") and draw(es_l, 50, "s") != draw(es_l, 50, "u")
    plans, info = make_plan(t2, {}, "seed")
    assert info["meta"]["draws_per_half"] in (DRAWS, 2 * DRAWS)
    assert {r["key"] for r in plans["check"]} == set(info["draws"]["check"])
    assert {r["key"] for r in plans["dev"]} == (set(info["draws"]["dev"]) | {c["parent"] for c in info["calib"]}
                                                | {c["edge"] for c in info["calib"]})
    assert len(info["calib"]) <= CALIB_N and all(half_of(c["edge"]) == "dev" for c in info["calib"])
    # T400: pairs where the parent's deep best move is the edge's move, no mates; fewer than MIN_PAIRS -> none
    line = lambda v, m: {"lines": {"1": {"cp": v, "mate": None, "pv": [m]}}}  # noqa: E731
    info = {"calib": [{"edge": f"e{i}", "parent": f"p{i}", "move": "7g7f"} for i in range(12)]}
    res = {f"p{i}": line(30 + i, "7g7f") for i in range(12)} | {f"e{i}": line(-10, "x") for i in range(12)}
    for c in info["calib"]:
        c["parent_moves"] = ["7g7f"]
    t4, used, how = calibrate(info, res)
    assert len(used) == 12 and how == "same move" and t4 == round(sum((30 + i - 10) / 2 for i in range(12)) / 12)
    res["p0"] = line(30, "2g2f")                                    # the deep best move is another move: not used
    res["p1"]["lines"]["1"]["mate"] = 5                             # a mate: never used
    assert len(calibrate(info, res)[1]) == 10
    for i in range(2, 9):                                           # 3 with the same move left (< MIN_PAIRS = 5)
        res[f"p{i}"] = line(30 + i, "2g2f")
    t5, used5, how5 = calibrate(info, res)
    assert t5 is None and len(used5) == 3 and how5.startswith("fewer"), (t5, how5)   # never back to 8 nor mixed
    # the deep value: the book side's view, t400 off, a mate only turned
    assert deep_value(line(-150, "x"), 1, t, 10) == -160 and deep_value(line(-150, "x"), 2, t, 10) == 160
    mate = {"lines": {"1": {"cp": None, "mate": -3, "pv": ["x"]}}}
    assert deep_value(mate, 1, t, 10) == -(mine.MATE - 3)
    # the judge: the gap is capped at CAP (a won position a little less won is no gap); the gate on the check half
    fake = {"edges": [{"key": "kw", "moves": ["x"], "b": 0}, {"key": "kb", "moves": ["x"], "b": 0},
                      {"key": "kwin", "moves": ["x"], "b": 475}],
            "draws": {"check": ["kw"] * 2 + ["kb"] * 8 + ["kwin"] * 10, "dev": ["kw"] * 20}}
    results = {"kw": line(-290, "x"), "kb": line(10, "x"), "kwin": line(370, "x")}
    j = judge(fake, results, t, 10)
    # kw: d = -300 -> gap -300, deep bad. kwin: d = 360 > CAP: gap min(360, 100) - min(475, 100) = 0, not a gap
    assert abs(j["check"]["share_gap_bad"] - 0.1) < 1e-12 and abs(j["check"]["share_deep_bad"] - 0.1) < 1e-12
    assert j["gate"] == "PASS" and j["dev"]["share_gap_bad"] == 1.0
    fake["draws"]["check"] = ["kw"] * 4 + ["kb"] * 16
    assert judge(fake, results, t, 10)["gate"] == "FAIL"
    try:
        judge(fake, {"kw": results["kw"]}, t, 10)
        raise AssertionError("a judge with unread draws")
    except SystemExit:
        pass
    print("DEEP_SELFTEST ok")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "calibrate", "judge"):
        p = sub.add_parser(name)
        p.add_argument("--tree", required=True)
        p.add_argument("--expect", required=True, help="the sha256 of the tree's results files (report §12)")
        p.add_argument("--fg", required=True)
        p.add_argument("--book", required=True)
        p.add_argument("--db", required=True, help="the book file export_book.py wrote from the tree")
        p.add_argument("--expect-db", required=True, help="its sha256 (report §15.3)")
        p.add_argument("--out", required=True)
        if name != "plan":
            p.add_argument("--expect-draws", required=True)
        if name == "judge":
            p.add_argument("--expect-calib", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True, help="<plan dir>/dev or <plan dir>/check")
    r.add_argument("--cpus", required=True)
    r.add_argument("--expect-plan", required=True, help="the sha256 of this half's plan.jsonl (report §15.2)")
    r.add_argument("--expect-calib", default=None, help="check half: the sha256 of the committed calib.json")
    r.add_argument("--engine", default=str(Path.home() / "binbo-shogi-data/engines/yaneuraou_wide/wide-avx2"))
    r.add_argument("--eval-dir", default=str(Path.home() / "binbo-shogi-data/eval_dirs/task294_fin_full-both-e10-fx"))
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "run":
        signal.signal(signal.SIGTERM, lambda *_: rp.SIGNALLED.append(1))
        signal.signal(signal.SIGINT, lambda *_: rp.SIGNALLED.append(1))
        return cmd_run(a)
    return {"plan": cmd_plan, "calibrate": cmd_calibrate, "judge": cmd_judge}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
