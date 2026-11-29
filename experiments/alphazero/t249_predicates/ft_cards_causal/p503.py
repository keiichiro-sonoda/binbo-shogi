import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h
S = h.sq("6八")
V = {1: 17, 2: 80, 3: 50, 4: 119, 5: 87, 6: 159, 7: 127, 9: 127, 10: 127, 11: 127, 12: 127, 13: 111, 14: 129}
def feature(board):
    me, op, am, ao = h.view(board)
    return V.get(me.get(S, 0), 0) - 120 * min(ao[S], 2)
