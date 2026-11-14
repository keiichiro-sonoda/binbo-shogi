import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h
S = h.sq("7六")
V = {1: -40, 2: 68, 3: 34, 4: 110, 5: 124, 6: 134, 7: 100, 9: 100, 10: 100, 11: 100, 12: 100, 13: 110, 14: 114}
def feature(board):
    me, op, am, ao = h.view(board)
    return V.get(me.get(S, 0), 0) - 120 * min(ao[S], 2)
