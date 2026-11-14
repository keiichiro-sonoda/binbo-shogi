"""FT68: own king climbed up (入玉 on the left/center) and the opponent's camp on my upper-left (their rook side) emptied."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h
def zw(s):
    fn, rn = h.fr(s)
    if rn > 5: return 0
    return {9: 1, 8: 1.1, 7: 1, 6: 0.75, 5: 0.45, 4: 0.2}.get(fn, 0) * {1: 1, 2: 1.1, 3: 0.95, 4: 0.75, 5: 0.45}[rn]
def feature(board):
    me, op, am, ao = h.view(board)
    k = [s for s, t in me.items() if t == 8][0]
    fn, rn = h.fr(k)
    return 40 * (9 - rn) - 35 * sum(zw(s) for s, t in op.items() if t != 8) + 10 * sum(1 for s in me if s % 9 <= 3)
