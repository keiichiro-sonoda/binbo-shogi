"""unit1: side to move is behind (material, own king attacked), mostly before the endgame; enemy king escaping up = bad, own king entering = good."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shogifeat


def feature(board):
    d = shogifeat.basic(board)
    kadv_them = max(0, d["krank_them"] - 3)  # enemy king beyond its 4th rank (toward / into our camp)
    kadv_us = max(0, d["krank_us"] - 3)
    # katt1_us: enemy attack count on the 3x3 around the stm king
    return (-3.7 * d["mat_diff"] + 9.8 * d["katt1_us"] - 3.8 * d["hand_cnt_tot"]
            + 28.5 * kadv_them - 20.0 * kadv_us)
