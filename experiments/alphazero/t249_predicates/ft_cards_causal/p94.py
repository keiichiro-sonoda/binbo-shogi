"""FT94: long diagonal 1一-9九 (stm view) open toward my 8八/9九 corner, with the opponent's bishop/horse on it."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h
D = [h.sq(f"{n}{'一二三四五六七八九'[n-1]}") for n in range(1, 10)]
OWNB = {4: -15, 5: -70, 6: -100, 7: -140, 8: -110}
OPPB = {4: -40, 5: -50, 6: -30, 7: -55, 8: -15}
def feature(board):
    me, op, am, ao = h.view(board)
    x = 0.0
    for n, s in enumerate(D, 1):
        t = op.get(s)
        if t == 5: x += 160 if n == 9 else 130 if n == 8 else 75
        elif t == 13: x += 146 if n == 9 else 97 if n == 8 else 40
        if s in me and me[s] != 8 and n in OWNB: x += OWNB[n]
        if s in op and op[s] not in (5, 13) and n in OPPB: x += OPPB[n]
    return x - 30 * sum(1 for t in me.values() if t in (5, 13))
