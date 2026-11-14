"""card2 / FT194: 自分の大駒が敵陣に成り込んでおらず, 自分は駒を取っていない (持ち駒が少ない); 相手の金銀・成駒も自陣に来ていない。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cnt


def feature(board):
    pcs, hand, _ = cnt.scan(board)
    x = cnt.handsum(hand, "o", cnt.NP)
    for side, t, rr, ff in pcs:
        cp = cnt.camp(rr)
        if side == "o" and cp == "enemy":
            if t in ("R", "+R", "B", "+B"):
                x += 1.5
            elif t in ("S", "G", "+P", "+L", "+N", "+S"):
                x += 0.5
        elif side == "o" and cp == "mid" and t in ("S", "G", "+P", "+L", "+N", "+S"):
            x += 0.5
        elif side == "e" and cp == "own" and t in ("S", "G", "+P", "+L", "+N", "+S"):
            x += 0.6
    return -x
