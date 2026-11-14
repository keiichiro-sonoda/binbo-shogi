"""stm-view helpers. sq = file_index*9 + rank_index (file_index 0 = file 1, rank_index 0 = 一); own side at the bottom."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # t249_predicates (feat.py)
import cshogi
import feat

def sq(name):
    return (int(name[0]) - 1) * 9 + "一二三四五六七八九".index(name[1])

def view(board):
    """returns (me, op): dicts stm-view sq -> piece type (1 P .. 14 +R), king included as 8; and attack counts [me, op] in stm view"""
    us = board.turn
    pcs = board.pieces
    att = feat.attack_maps(pcs)
    me, op = {}, {}
    am, ao = [0] * 81, [0] * 81
    for s in range(81):
        v = s if us == cshogi.BLACK else 80 - s
        p = pcs[s]
        am[v] = att[us][s]; ao[v] = att[1 - us][s]
        if p == 0:
            continue
        c, t = (0, p) if p < 16 else (1, p - 16)
        (me if c == us else op)[v] = t
    return me, op, am, ao

def fr(s):
    """file number 1..9, rank number 1..9"""
    return s // 9 + 1, s % 9 + 1
