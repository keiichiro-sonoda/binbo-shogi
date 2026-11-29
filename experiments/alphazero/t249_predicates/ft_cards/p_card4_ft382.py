"""card4 / FT382: 相手陣の守りが崩れていない (相手の金銀・大駒が相手陣に残り, 自分のと金・成駒・銀が入っていない)。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cnt


def feature(board):
    pcs, hand, krr = cnt.scan(board)
    x = 0.0
    for side, t, rr, ff in pcs:
        if cnt.camp(rr) != "enemy":
            continue
        if side == "e" and t in ("S", "G", "B", "R", "+B", "+R"):
            x += 1
        elif side == "o" and t in ("G", "+P", "+L", "+N", "+S"):
            x -= 2
        elif side == "o" and t == "S":
            x -= 1
    return x + 0.3 * krr - 0.15 * hand["oP"]
