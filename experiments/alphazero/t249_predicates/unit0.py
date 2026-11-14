"""unit0: side-to-move ahead + late game (many pieces in hand) + stm pressure on the enemy king, enemy king not fled upward."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shogifeat


def feature(board):
    d = shogifeat.basic(board)
    # mat_diff: stm material (board+hand, P1 L3 N4 S5 G6 B8 R10, promoted 6/10/12) minus opponent's
    # hand_cnt_tot: pieces in hand of both sides; katt2_them: stm attack count on the 5x5 around the enemy king
    # krank_them: how far the enemy king has climbed from its back rank (0..8)
    return 2.5 * d["mat_diff"] + 6.0 * d["hand_cnt_tot"] + 4.0 * d["katt2_them"] - 10.0 * d["krank_them"]
