#!/usr/bin/env python3
"""usi_probe.py の出力 (jsonl) を, 手本の 1 本とほかの何本かで 1 局面ずつ比べる。

  python3 compare_probe.py <手本.jsonl> <比べる.jsonl> [...] [--table <出力.tsv>]

比べる欄: position (同じ局面を同じ順で読んだこと), bestmove, score, nodes, depth, info_sha (途中の読み筋の列の指紋)。
頭の行の評価関数の指紋・局面のファイルの指紋・ノード数・エンジンの設定も同じであることを見る。
1 つでも違えば終了コード 1。--table には手本の局面ごとの値と, 各ファイルの一致 (1/0) を書く。
"""
from __future__ import annotations

import argparse
import json
import sys

FIELDS = ("position", "bestmove", "score", "nodes", "depth", "info_sha")
HEAD_SAME = ("nn_sha256", "positions_sha256", "nodes", "n_positions", "options")


def load(path: str):
    head, rows, foot = None, [], None
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["kind"] == "header":
                head = d
            elif d["kind"] == "pos":
                rows.append(d)
            else:
                foot = d
    if head is None or foot is None:
        raise SystemExit(f"{path}: no header or footer (the run did not finish)")
    return head, rows, foot


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("others", nargs="+")
    ap.add_argument("--table", default="")
    a = ap.parse_args()

    rh, rr, rf = load(a.ref)
    print(f"REF  {rh['tag']:<22} {rh['engine']:<26} sha256 {rh['engine_sha256'][:12]}… {rh['platform']:<6} "
          f"positions {len(rr)} nodes {rf['total_nodes']} rc {rf['engine_rc']}")
    bad = 0
    cols = []
    for path in a.others:
        h, r, f = load(path)
        head_diff = [k for k in HEAD_SAME if h.get(k) != rh.get(k)]
        diff = {k: 0 for k in FIELDS}
        same_rows = []
        if len(r) != len(rr):
            head_diff.append(f"rows {len(r)} != {len(rr)}")
        for x, y in zip(rr, r):
            ok = True
            for k in FIELDS:
                if x.get(k) != y.get(k):
                    diff[k] += 1
                    ok = False
            same_rows.append(1 if ok else 0)
        n_same = sum(same_rows)
        verdict = "SAME" if (n_same == len(rr) == len(r) and not head_diff and f["engine_rc"] == 0) else "DIFFERENT"
        bad += verdict != "SAME"
        print(f"{verdict:<4} {h['tag']:<22} {h['engine']:<26} sha256 {h['engine_sha256'][:12]}… {h['platform']:<6} "
              f"all fields same {n_same}/{len(rr)}  differing: " + " ".join(f"{k}={v}" for k, v in diff.items())
              + f"  nodes {f['total_nodes']} rc {f['engine_rc']}" + (f"  HEADER DIFF {head_diff}" if head_diff else ""))
        cols.append((h["tag"], same_rows))
    if a.table:
        with open(a.table, "w", encoding="utf-8") as t:
            t.write("idx\tposition\tbestmove\tscore\tnodes\tdepth\tinfo_sha\t" + "\t".join(f"same:{c}" for c, _ in cols) + "\n")
            for i, x in enumerate(rr):
                t.write(f"{i}\t{x['position']}\t{x['bestmove']}\t{x['score']}\t{x['nodes']}\t{x['depth']}\t{x['info_sha']}\t"
                        + "\t".join(str(s[i]) if i < len(s) else "" for _, s in cols) + "\n")
    print("COMPARE_" + ("OK" if bad == 0 else f"NG different_files={bad}"))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
