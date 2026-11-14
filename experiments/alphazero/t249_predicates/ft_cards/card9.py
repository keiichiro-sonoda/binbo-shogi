"""card 9 (FT 391): 自分の飛車が右翼の下段 (1〜4筋の八・九段, 2八・2九 など) にいて, 自陣の右翼 (1〜4筋の六〜九段) に
相手の駒 (特に金・成駒・馬・竜) が入っておらず, 相手の飛車が持ち駒や自陣の竜になっていない。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fc import pieces, hands
W_EN = {1: 1, 2: 1.2, 3: 1, 4: 2.5, 7: 3.5, 9: 3.5, 10: 3.5, 11: 3.5, 12: 3.5, 5: 2.5, 6: 3, 13: 3.5, 14: 4.5}


def feature(board, kw=4.0):
    s = 0.0
    for own, t, f, r in pieces(board):
        if t == 8:
            continue
        if not own and r >= 5:
            if f <= 3:
                s -= W_EN.get(t, 0)
            elif t in (6, 14):
                s -= 2.5
        if own and t in (6, 14) and f <= 3 and r >= 7:
            s += kw                    # 自分の飛車が右翼の下段
        if own and t == 1 and f == 1 and r in (5, 6):
            s -= 1.2                   # 2六・2七の自分の歩 (2筋の歩が切れていない)
    hu, ht = hands(board)
    s -= 3 * (ht[6] >= 1)
    s += 1 * (hu[6] >= 1)
    return s
