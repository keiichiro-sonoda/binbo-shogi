import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h
S = h.sq("7七")
V = {1: 24, 2: 83, 3: 85, 4: 105, 5: 122, 6: 144, 7: 126, 9: 126, 10: 126, 11: 126, 12: 126, 13: 112, 14: 103}
def feature(board):
    me, op, am, ao = h.view(board)
    return V.get(me.get(S, 0), 0) - 120 * min(ao[S], 2)
