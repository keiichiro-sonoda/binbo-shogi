"""card 6 (FT 167): 自玉が左 (7〜9筋) に囲っていて, 自陣の左翼 (6〜9筋の六〜九段) を自分の金・銀・大駒が固め, 相手の駒がいない。
右翼 (1〜4筋) では逆 (自分の駒は少し引き, 相手の小駒は少し足す)。振り飛車の右玉 (2八など) や居玉の 5八 では低い。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fc import pieces, king
W_OWN = {1: 0.3, 2: 0.3, 3: 0.3, 4: 0.7, 7: 1.2, 9: 1.2, 10: 1.2, 11: 1.2, 12: 1.2, 5: 1, 6: 1, 13: 1.5, 14: 1.5}
W_EN = {1: 1.5, 2: 1.5, 3: 2, 4: 3.5, 7: 5, 9: 5, 10: 5, 11: 5, 12: 5, 5: 2.5, 6: 2, 13: 4, 14: 4}


def feature(board, kw=2.0):
    s = 0.0
    for own, t, f, r in pieces(board):
        if t == 8 or r < 5:
            continue
        side = 1 if f >= 5 else (-0.4 if f <= 3 else 0)
        w = W_OWN[t] if own else -W_EN[t]
        if not own and t in (6, 14):
            side = 1 if f >= 4 else 0.6
        s += side * w
    kf, kr = king(board)
    return s + kw * (kf - 4)      # 自玉の筋: 9筋 +4 .. 1筋 -4
