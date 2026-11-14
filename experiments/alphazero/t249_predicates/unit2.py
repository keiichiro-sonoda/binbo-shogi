"""unit2: endgame attack phase: lots of material in hand (both sides) + stm pressure around the enemy king, enemy king still low (no nyugyoku)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shogifeat


def feature(board):
    d = shogifeat.basic(board)
    # hand_mat_tot: value of all pieces in hand of both sides (P1 L3 N4 S5 G6 B8 R10)
    return 2.0 * d["hand_mat_tot"] + 7.0 * d["katt2_them"] - 17.0 * d["krank_them"]
