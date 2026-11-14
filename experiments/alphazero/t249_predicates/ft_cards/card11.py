"""card 11 (FT 439): 自分の飛車が右翼の 2〜3 段目 (1〜3筋の七・八段: 1八・2八・2七 など) にいて, その前の 3七・4七の歩は突いてあり,
自陣の右翼の奥 (1〜3筋の六〜八段) に相手の駒が入っていない。自玉が左 (7〜9筋) に囲っているときに強い。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fc import pieces, king
W_EN = {1: 1.5, 2: 1, 3: 0.5, 4: 3, 7: 3.5, 9: 3.5, 10: 3.5, 11: 3.5, 12: 3.5, 5: 3, 6: 3, 13: 4, 14: 4}


def feature(board, kw=4.0):
    kf, kr = king(board)
    left = kf >= 6
    s = 0.0
    for own, t, f, r in pieces(board):
        if t == 8:
            continue
        if not own and f <= 3 and r >= 5:
            s -= W_EN.get(t, 0) * (1.0 if f <= 2 else 0.6) * (0.6 if r == 8 else 1.0)
        if own and t in (6, 14) and f <= 2 and r in (6, 7):
            s += kw * (1.3 if left else 1.0)
        elif own and t in (6, 14) and f <= 3 and 3 <= r <= 7:
            s += 1.0
        if own and t == 1 and f in (2, 3) and r == 6:
            s -= 1.0                   # 3七・4七 の歩がまだ突いていない
    return s
