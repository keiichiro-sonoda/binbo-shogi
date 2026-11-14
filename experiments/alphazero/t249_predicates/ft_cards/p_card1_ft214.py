"""card1 / FT214: 桂と香がまだ戦いに参加していない (桂は初期位置か一回跳ねた所, 香は端筋) うえに, 駒の取り合いがない (特に相手の持ち駒がない)。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cnt


def feature(board):
    pcs, hand, _ = cnt.scan(board)
    x = 0.0
    for side, t, rr, ff in pcs:
        home = 8 - rr if side == "o" else rr      # 0 = that side's own back rank
        if t == "N":
            x += 1.0 if (home == 0 and ff in (1, 7)) or (home == 2 and ff in (0, 2, 6, 8)) else -1.0
        elif t == "L":
            x += 0.5 if ff in (0, 8) else -0.5
        elif t in ("+R", "+B"):
            x -= 0.6
    x -= 1.5 * cnt.handsum(hand, "e", cnt.NP) + 0.7 * cnt.handsum(hand, "o", cnt.NP) + 0.2 * (hand["oP"] + hand["eP"])
    return x
