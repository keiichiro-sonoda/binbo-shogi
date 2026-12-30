#!/usr/bin/env python3
"""やねうら王形式の定跡 (YANEURAOU-DB2016) が, 実際の対局の序盤にどこまで当たるかを調べる。

  book_probe.py --book user_book1.db mainline              平手 (ブイの 4 手のあと) から, 両者が定跡の最善手を指したときの手順
  book_probe.py --book user_book1.db games <棋譜.csa ...>  実際の対局で, 何手目まで定跡に載っていたか (局面が定跡にあり, 指した手も定跡の候補)
  book_probe.py --book user_book1.db exits --n 200 --seed 1 > exits.tsv
                                                           定跡の候補を無作為にたどり, 定跡を抜けた局面 (SFEN) と定跡の最後の評価値を出す

やねうら王の設定 IgnoreBookPly (手数を無視) と FlippedBook (盤を 180° 回した局面も引く) と同じ引き方をする。
電竜戦のブイ (玉の屈伸 4 手) は平手の局面に戻るので, 手数を無視すれば平手と同じに引ける。
python は ~/binbo-shogi-data/venv (cshogi 入り) を使う。
"""
import argparse
import random
import re
import sys

import cshogi
import cshogi.CSA

FILES = "123456789"
RANKS = "abcdefghi"


def key(sfen):
    return " ".join(sfen.split()[:3])  # 盤・手番・持ち駒 (手数は無視)


def flip_sfen(sfen):
    board, turn, hand = sfen.split()[:3]
    rows = board.split("/")
    out = []
    for r in reversed(rows):
        toks = re.findall(r"\+?[A-Za-z]|\d", r)
        out.append("".join(t.swapcase() for t in reversed(toks)))
    hand2 = "-" if hand == "-" else hand.swapcase()
    # 持ち駒の並びは先手 (大文字) → 後手 (小文字) の順に揃える
    if hand2 != "-":
        toks = re.findall(r"\d*[A-Za-z]", hand2)
        hand2 = "".join([t for t in toks if t[-1].isupper()] + [t for t in toks if t[-1].islower()])
    return f"{'/'.join(out)} {'w' if turn == 'b' else 'b'} {hand2}"


def flip_sq(sq):
    return FILES[8 - FILES.index(sq[0])] + RANKS[8 - RANKS.index(sq[1])]


def flip_move(m):
    if m[1] == "*":
        return m[:2] + flip_sq(m[2:4])
    return flip_sq(m[0:2]) + flip_sq(m[2:4]) + m[4:]



def load_book(path):
    book = {}
    cur = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("sfen "):
                cur = []
                book[key(line[5:])] = cur
            elif cur is not None and line and not line.startswith("#"):
                t = line.split()
                if len(t) >= 3:
                    cur.append((t[0], int(t[2]), int(t[3]) if len(t) > 3 else 0))
    return book


def lookup(book, board):
    """定跡の候補 [(USI の手, 評価値, 深さ)]。見つからなければ盤を 180° 回して引く。"""
    s = board.sfen()
    e = book.get(key(s))
    if e:
        return e
    e = book.get(key(flip_sfen(s)))
    if e:
        return [(flip_move(m), v, d) for m, v, d in e]
    return None


def start_board():
    b = cshogi.Board()
    for m in ("5i5h", "5a5b", "5h5i", "5b5a"):  # 電竜戦のブイ
        b.push_usi(m)
    return b


def cmd_mainline(book, a):
    b = start_board()
    line = []
    while True:
        e = lookup(book, b)
        if not e:
            break
        m, v, d = max(e, key=lambda x: x[1])
        line.append(f"{m}({v})")
        b.push_usi(m)
        if len(line) > 400:
            break
    print(f"定跡の最善手どうしの手順: {len(line)} 手 (ブイの後から)")
    print(" ".join(line))


def csa_moves(path):
    parser = cshogi.CSA.Parser.parse_file(path)[0]
    return parser.moves, parser.sfen


def cmd_games(book, a):
    rows = []
    for p in a.kifu:
        moves, sfen = csa_moves(p)
        b = cshogi.Board(sfen)
        n_in = 0  # 局面が定跡にあり, 指した手も候補だった手数 (ブイの後)
        pos_in = 0  # 局面が定跡にある手数
        played = 0
        skipped = 0
        out_reason = "終局まで定跡"
        for k, mv in enumerate(moves):
            usi = cshogi.move_to_usi(mv)
            if k < 4 and usi in ("5i5h", "5a5b", "5h5i", "5b5a"):
                b.push(mv)
                skipped += 1
                continue
            e = lookup(book, b)
            if not e:
                out_reason = "局面がない"
                break
            pos_in += 1
            if usi not in [x[0] for x in e]:
                out_reason = "指した手が候補にない"
                break
            n_in += 1
            b.push(mv)
            played += 1
        rows.append((n_in, out_reason, p))
        print(f"{n_in}\t{out_reason}\t{p.split('/')[-1]}")
    ns = sorted(r[0] for r in rows)
    if ns:
        print(f"# {len(ns)} 局: 定跡に載っていた手数 中央値 {ns[len(ns) // 2]}, 25% {ns[len(ns) // 4]}, 75% {ns[3 * len(ns) // 4]}, 最小 {ns[0]}, 最大 {ns[-1]}")
        for th in (10, 20, 30, 40):
            print(f"#   {th} 手以上: {sum(n >= th for n in ns)} 局")


def cmd_exits(book, a):
    rng = random.Random(a.seed)
    print("ply\tbook_eval_stm\tsfen")
    for _ in range(a.n):
        b = start_board()
        ply, last = 0, None
        while True:
            e = lookup(book, b)
            if not e:
                break
            best = max(x[1] for x in e)
            cand = [x for x in e if x[1] >= best - a.eval_diff]  # 定跡の最善手から eval_diff 以内を等確率で
            m, v, d = rng.choice(cand)
            last = -v  # 指した後の局面は相手の手番 = 手番側から見た値は符号が逆
            b.push_usi(m)
            ply += 1
            if ply > 300:
                break
        print(f"{ply}\t{last}\t{b.sfen()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("mainline")
    g = sub.add_parser("games")
    g.add_argument("kifu", nargs="+")
    x = sub.add_parser("exits")
    x.add_argument("--n", type=int, default=200)
    x.add_argument("--seed", type=int, default=1)
    x.add_argument("--eval-diff", type=int, default=30)
    a = ap.parse_args()
    print(f"# 定跡を読んでいる: {a.book}", file=sys.stderr)
    book = load_book(a.book)
    print(f"# {len(book)} 局面", file=sys.stderr)
    {"mainline": cmd_mainline, "games": cmd_games, "exits": cmd_exits}[a.cmd](book, a)


if __name__ == "__main__":
    main()
