#!/usr/bin/env python3
"""Task 304 §12: what the mined white book swapped in the public book (description only, no games).

(1) For each position of the exported book: is the engine's public choice the same move, one of tied moves, below the
    white limit, or a different move; for a different move, binbo's value of its move minus binbo's value of the public
    move(s) (Tree.move_value, white's view, tempo taken off), with the arm walk's weight of reaching the position.
(2) At the exits of the base walk (both sides on the public book) that end on white's side: white's value by the public
    book and by the tree.
`extra` (optional): a jsonl of extra reads {key, value} (the value of the position after the public move, from the side
to move there, raw engine value) for public moves the tree has no value for.
"""
import argparse
import collections
import json
import os
import statistics
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import book_walk as bw  # noqa: E402
import mine  # noqa: E402
import cshogi  # noqa: E402

bp = bw.bp
CAP = 60


def board_of(moves):
    b = cshogi.Board()
    for m in moves:
        b.push_usi(m)
    return b


def mined_moves(path):
    out, k = {}, None
    for line in Path(os.path.expanduser(path)).read_text(encoding="utf-8").splitlines():
        if line.startswith("sfen "):
            k = bp.key(line[5:])
        elif line and not line.startswith(("#", "//")) and k is not None:
            out[k] = line.split()[0]
            k = None
    return out


def arm_weights(public, merged, tree, V, ops):
    """{white position key: weight of coming there} on the arm walk (book_walk.walk_arm's moves, to ply CAP)."""
    seen = collections.defaultdict(Fraction)
    for seq, w0 in ops:
        b = board_of(seq)
        layer, ply = {bp.key(b.sfen()): [b, Fraction(1)]}, len(seq)
        while layer and ply < CAP:
            nxt = {}
            for k, (bb, w) in layer.items():
                if bb.turn == cshogi.WHITE:
                    seen[k] += w0 * w
                    ms = bw.playable(merged, bb)
                else:
                    ms = bw.playable(public, bb)
                    if not ms:
                        m = bw.black_tree_move(tree, V, bb)
                        ms = [m] if m else []
                for m in ms:
                    nb = bb.copy()
                    nb.push_usi(m)
                    nk = bp.key(nb.sfen())
                    if nk in nxt:
                        nxt[nk][1] += w / len(ms)
                    else:
                        nxt[nk] = [nb, w / len(ms)]
            layer, ply = nxt, ply + 1
    return seen


def part1(tree, V, public, mined, weights, extra):
    rows, need = [], []
    for k, m in sorted(mined.items()):
        n = tree.nodes[k]
        b = board_of(n.moves)
        legal = {cshogi.move_to_usi(x) for x in b.legal_moves}
        e = [x for x in (public.lookup(b) or []) if x[0] in legal]
        r = {"key": k, "ply": n.ply, "move": m, "value": tree.move_value(n, m, V), "w": float(weights.get(k, 0))}
        if not e:
            r["kind"] = "not_in_public"
        else:
            ms = bw.playable(public, b)
            r["public"] = ms
            if not ms:
                r["kind"] = "public_below_limit"
            elif m in ms:
                r["kind"] = "same" if len(ms) == 1 else "tie_pick"
            else:
                r["kind"] = "different"
                vals, srcs = [], []
                for pm in ms:
                    v, src = None, None
                    if pm in n.kids:
                        ck = n.kids[pm][0]
                        c = tree.nodes.get(ck)
                        if c is not None and c.ply == n.ply + 1:
                            v, src = -V[ck], "child_read"
                        elif pm in n.line_val:
                            v, src = n.line_val[pm], "multipv_line"
                    if v is None:
                        nb = b.copy()
                        nb.push_usi(pm)
                        ck = bp.key(nb.sfen())
                        if ck in extra:
                            v, src = -tree.adjusted(extra[ck]), "extra_read"
                        else:
                            need.append({"key": ck, "moves": n.moves + [pm], "sfen": nb.sfen()})
                    vals.append(v)
                    srcs.append(src)
                r["public_values"], r["sources"] = vals, srcs
                r["diff"] = None if None in vals else r["value"] - sum(vals) / len(vals)
        rows.append(r)
    return rows, need


def part2(public, tree, V, ops, base):
    """[(weight, public value or None, tree value or None)] for the base's white exits, split by the black move in."""
    out = []
    for i, (seq, w0) in enumerate(ops):
        if base[i][0] != "white":
            continue
        b = board_of(seq)
        layer, ply = {(bp.key(b.sfen()), None): [b, Fraction(1)]}, len(seq)
        while layer:
            nxt = {}
            for (k, lastv), (bb, w) in layer.items():
                ms = bw.playable(public, bb)
                if not ms:
                    assert bb.turn == cshogi.WHITE, (i, ply)
                    legal = {cshogi.move_to_usi(x) for x in bb.legal_moves}
                    e = [x for x in (public.lookup(bb) or []) if x[0] in legal]
                    pv = max(v for _, v, _ in e) if e else (None if lastv is None else -lastv)
                    tv = V.get(k) if k in tree.nodes else None
                    out.append((w0 * w, pv, tv))
                    continue
                vals = {}
                if bb.turn == cshogi.BLACK:
                    vals = {mm: v for mm, v, _ in public.lookup(bb) or []}
                for m in ms:
                    nb = bb.copy()
                    nb.push_usi(m)
                    nk = (bp.key(nb.sfen()), vals.get(m) if bb.turn == cshogi.BLACK else None)
                    if nk in nxt:
                        nxt[nk][1] += w / len(ms)
                    else:
                        nxt[nk] = [nb, w / len(ms)]
            layer, ply = nxt, ply + 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", required=True)
    ap.add_argument("--mined", required=True)
    ap.add_argument("--merged", required=True)
    ap.add_argument("--tree", required=True)
    ap.add_argument("--fg", required=True)
    ap.add_argument("--openings", required=True)
    ap.add_argument("--extra")
    ap.add_argument("--out", required=True)
    ap.add_argument("--need-out")
    a = ap.parse_args()
    public, merged, ops = bw.SortedBook(a.public), bw.SortedBook(a.merged), bw.openings(a.openings)
    tree, V, tinfo = bw.load_tree(a.tree, a.fg, a.public, 60, a.merged)
    extra = {}
    if a.extra:
        for line in Path(a.extra).read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                extra[d["key"]] = d["value"]
    mined = mined_moves(a.mined)
    weights = arm_weights(public, merged, tree, V, ops)
    rows, need = part1(tree, V, public, mined, weights, extra)
    base = bw.walk_base(public, ops)
    exits = part2(public, tree, V, ops, base)

    kinds = collections.Counter(r["kind"] for r in rows)
    kw = collections.defaultdict(float)
    for r in rows:
        kw[r["kind"]] += r["w"]
    diff = [r for r in rows if r["kind"] == "different" and r["diff"] is not None]
    ds = [r["diff"] for r in diff]
    src = collections.Counter(str(s) for r in rows if r["kind"] == "different" for s in r["sources"])
    lines = {f">={t}": (sum(d >= t for d in ds), sum(r["w"] for r in diff if r["diff"] >= t)) for t in (30, 50, 100)}
    lines["<=0"] = (sum(d <= 0 for d in ds), sum(r["w"] for r in diff if r["diff"] <= 0))
    den = sum(w for w, _, _ in exits)
    p2 = {}
    for name, idx in (("public", 1), ("binbo", 2)):
        p2[name] = {"missing_w": float(sum(x[0] for x in exits if x[idx] is None))}
        for t in (-50, -100, -140):
            ww = sum(x[0] for x in exits if x[idx] is not None and x[idx] <= t)
            p2[name][f"<={t}"] = {"w": float(ww), "share_of_exits": float(ww / den)}
        vs = [x[idx] for x in exits if x[idx] is not None]
        p2[name]["n_lines"], p2[name]["median_unweighted"] = len(vs), statistics.median(vs) if vs else None
    d = {"positions": len(rows), "kinds": dict(kinds), "kinds_weight": dict(kw),
         "different_with_value": len(ds), "different_missing_value": kinds["different"] - len(ds),
         "need_reads": len(need), "diff_median": statistics.median(ds) if ds else None,
         "diff_lines_count_weight": lines, "sources": dict(src),
         "arm_white_weight_total": float(sum(weights.values())),
         "exits": {"weight": float(den), "lines": len(exits), **p2},
         "tree_positions": len(tree.nodes), **tinfo, "rows": rows}
    Path(a.out).write_text(json.dumps(d, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    if a.need_out:
        seen = {}
        for x in need:
            seen.setdefault(x["key"], x)
        Path(a.need_out).write_text("".join(json.dumps(x) + "\n" for x in seen.values()), encoding="utf-8")
    print("SWAP", json.dumps({k: v for k, v in d.items() if k != "rows"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
