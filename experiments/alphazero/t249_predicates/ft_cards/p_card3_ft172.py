"""card3 / FT172: 駒組みが進んだ (両者の歩が四〜六段に出ている) のに駒の取り合いがない; 飛車はまだ自陣にいる。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cnt


def feature(board):
    pcs, hand, _ = cnt.scan(board)
    push = 0
    rooks_home = 0
    for side, t, rr, ff in pcs:
        home = 8 - rr if side == "o" else rr      # 0 = that side's back rank
        if t == "P":
            push += 1 if 3 <= home <= 5 else (-1 if home <= 2 else 0)
        elif t == "R" and home <= 2:
            rooks_home += 1
    caps = cnt.handsum(hand, "o", cnt.NP) + cnt.handsum(hand, "e", cnt.NP) + 0.25 * (hand["oP"] + hand["eP"])
    return 0.3 * push + rooks_home - caps
