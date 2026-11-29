"""card 10 (FT 19): 自分の側の攻めがまだ始まっていない。自分の持ち駒 (特に飛車) がなく, 自分の金・成駒・銀・角・飛・竜が
敵陣に入っていないほど高い。相手の角・馬・竜が相手の陣にいると足し, 自分の飛車が自陣の中央寄りにいると少し足す。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fc import pieces, hands
OWN_H = [0.15, 0.4, 0.3, 0.5, 0.6, 0.45, 1.2]
OWN_ADV = {4: 0.5, 7: 0.6, 9: 0.6, 10: 0.6, 11: 0.6, 12: 0.6, 5: 0.45, 6: 0.75, 13: 0.5, 14: 0.75}


def feature(board, kw=1.0):
    hu, ht = hands(board)
    s = 0.0
    for i in range(7):
        n = min(hu[i], 6) if i == 0 else min(hu[i], 3)
        s -= OWN_H[i] * (n if i else n) * (1.0 if i else 1.0)
    s -= 0.5 * (ht[6] >= 1)
    for own, t, f, r in pieces(board):
        if own:
            if t in OWN_ADV and r <= 2:
                s -= OWN_ADV[t]
            elif t in (13, 14):
                s -= 0.4
            elif t in (7, 9, 10, 11, 12, 4) and r <= 4:
                s -= 0.4
        else:
            if t in (5, 13, 14) and r <= 3:
                s += kw * 0.4
            elif t == 1 and r >= 5:
                s -= 0.3                      # 自陣に入った相手の歩 (垂れ歩・と金の手前)
    return s
