"""card0 / FT298: 自分の攻めがまだ始まっていない (敵陣に自分の駒が入っておらず, 自分の持ち駒も少ない; 相手の大駒は盤上に健在)。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cnt

W_ATT = {"G": 1.0, "+P": 1.0, "+L": 1.0, "+N": 1.0, "+S": 1.0, "S": 0.7, "R": 0.8, "+R": 0.8, "B": 0.6, "+B": 0.6}


def feature(board):
    pcs, hand, _ = cnt.scan(board)
    own_attack = 0.0
    enemy_big = 0.0
    enemy_home = 0.0
    for side, t, rr, ff in pcs:
        if side == "o":
            if cnt.camp(rr) == "enemy":
                own_attack += W_ATT.get(t, 0.0)
            elif t in ("+R", "+B"):
                own_attack += 0.3
        else:
            if t in ("B", "R", "+B", "+R"):
                enemy_big += 1
            if t in ("N", "L", "S", "G") and cnt.camp(rr) == "enemy":
                enemy_home += 1
    own_attack += 0.5 * cnt.handsum(hand, "o", cnt.NP) + 0.1 * hand["oP"]
    return -own_attack + 0.3 * (enemy_big + 0.15 * enemy_home)
