"""card 8 (FT 242): まだ駒の取り合いが少ない静かな局面 (序盤らしさ)。持ち駒 (自分のは全部, 相手のは香・桂) が少なく,
自分の銀・金・成駒・角・飛が敵陣や中段に出ておらず, 相手の香・桂が跳ねていないほど高い。相手の馬・竜は (相手の陣にいると) 足す。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fc import pieces, hands
OWN_H = [0.25, 1.0, 1.0, 0.5, 0.8, 0.4, 0.8]   # P L N S G B R (1 枚目)
EN_H = [0.0, 1.0, 1.0, 0.0, 0.2, -0.3, 0.0]
OWN_ADV = {4: 0.7, 7: 0.8, 9: 0.8, 10: 0.8, 11: 0.8, 12: 0.8, 5: 0.6, 6: 0.4}


def feature(board, kw=1.0):
    hu, ht = hands(board)
    s = 0.0
    for i in range(7):
        n_u = min(hu[i], 6) if i == 0 else min(hu[i], 2)
        s -= OWN_H[i] * (n_u if i == 0 else (1 if n_u >= 1 else 0) + 0.5 * (n_u >= 2))
        if ht[i]:
            s -= EN_H[i]
    s -= 0.15 * max(0, min(ht[0], 8) - 3)
    for own, t, f, r in pieces(board):
        if own:
            if t in (13, 14):
                s -= 0.7                      # 自分の馬・竜はどこでも引く
            elif r <= 4 and t in OWN_ADV:
                s -= OWN_ADV[t]
            elif r <= 2 and t == 1:
                s -= 0.4                      # 敵陣の自分の歩
        else:
            if t in (13, 14) and r <= 5:
                s += kw * 1.0                 # 相手の陣・中段にいる相手の馬・竜 (驚き)
            elif t in (2, 3) and 3 <= r <= 6:
                s -= 0.8                      # 相手の香・桂が中段へ出ている
    return s
