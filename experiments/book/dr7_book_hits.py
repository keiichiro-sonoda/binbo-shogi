#!/usr/bin/env python3
"""How long the games of the 7th Denryusen (public record archive, KIF) stay inside a public book. Reads only.

For each game and each side: the number of that side's moves, counted from its first move, played from positions that
are in the book (IgnoreBookPly, FlippedBook), until its first position that is not. Also whether the move played was
the book's best. Grouped by the event part of the file name (y1 = qualifier day, f1 = final, b1 = B class, others =
test rounds). The records are untrusted text: parsed, never executed (run with -I).

    $VENV_PY -I experiments/book/dr7_book_hits.py --kif ~/binbo-shogi-data/public/denryusen7_kifu/kif --book <db>
"""
import argparse
import collections
import glob
import json
import os
import re
import statistics as st
import sys
from pathlib import Path

import cshogi
import cshogi.KIF

sys.path.insert(0, str(Path(__file__).resolve().parent))
import book_probe as bp  # noqa: E402

EVENT = re.compile(r"dr7prd([a-z])(\d+)-")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kif", required=True)
    ap.add_argument("--book", required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    book = bp.load_book(a.book)
    rows, bad = [], 0
    for path in sorted(glob.glob(os.path.join(os.path.expanduser(a.kif), "*.kif"))):
        name = os.path.basename(path)
        m = EVENT.search(name)
        event = (m.group(1) + m.group(2)) if m else "other"
        try:
            k = cshogi.KIF.Parser.parse_file(path)
            b = cshogi.Board(k.sfen)
            start_is_hirate = " ".join(b.sfen().split()[:3]) == " ".join(cshogi.Board().sfen().split()[:3])
            hits, best, alive = [0, 0], [0, 0], [True, True]
            for mv in k.moves:
                side = 0 if b.turn == cshogi.BLACK else 1
                if alive[side]:
                    e = bp.lookup(book, b)
                    if e:
                        hits[side] += 1
                        best[side] += cshogi.move_to_usi(mv) == max(e, key=lambda x: x[1])[0]
                    else:
                        alive[side] = False
                b.push(mv)
            rows.append({"file": name, "event": event, "hirate": start_is_hirate, "plies": len(k.moves), "win": k.win,
                         "names": list(k.names), "hits": hits, "best": best})
        except Exception:
            bad += 1
    print(f"DR7_BOOK games={len(rows)} unreadable={bad} hirate_start={sum(r['hirate'] for r in rows)}")
    by = collections.defaultdict(list)
    for r in rows:
        if r["hirate"] and r["plies"] >= 20:
            by[r["event"]].append(r)
    for event, rs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        dec = [r for r in rs if r["win"] in (1, 2)]
        sb, sw = [r["hits"][0] for r in rs], [r["hits"][1] for r in rs]
        share = sum(r["best"][0] + r["best"][1] for r in rs) / max(1, sum(sb) + sum(sw))
        print(f"DR7_BOOK event={event} games={len(rs)} black_win_rate={sum(r['win'] == 1 for r in dec) / max(1, len(dec)):.3f} "
              f"(decided {len(dec)}) book_moves_black median={st.median(sb)} q25-75={sorted(sb)[len(sb) // 4]}-{sorted(sb)[3 * len(sb) // 4]} "
              f">=10: {sum(x >= 10 for x in sb)} | white median={st.median(sw)} q25-75={sorted(sw)[len(sw) // 4]}-{sorted(sw)[3 * len(sw) // 4]} "
              f">=10: {sum(x >= 10 for x in sw)} | played_book_best={share:.3f}")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print("DR7_BOOK_DONE")


if __name__ == "__main__":
    main()
