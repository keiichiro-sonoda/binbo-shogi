"""card5 / FT252: 自陣が安全 (相手の持ち駒が少なく, 相手の大駒・金銀・成駒が自陣 (七〜九段) に入っていない)。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cnt


def feature(board):
    pcs, hand, _ = cnt.scan(board)
    danger = cnt.handsum(hand, "e", cnt.NP) + 0.25 * hand["eP"]
    own_gold_home = 0
    for side, t, rr, ff in pcs:
        if side == "e" and cnt.camp(rr) == "own":
            if t in ("R", "+R", "B", "+B"):
                danger += 1.5
            elif t in ("S", "G", "+P", "+L", "+N", "+S"):
                danger += 0.7
        if side == "o" and t == "G" and cnt.camp(rr) == "own":
            own_gold_home += 1
    return -danger + 0.3 * own_gold_home
