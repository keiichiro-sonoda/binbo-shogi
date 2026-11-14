"""Unit 5: how far the game has opened up (pieces captured), and the side to move being pressed rather than pressing.
+ number of pieces in hand (both sides), saturating at 8 (exchanges done)
- total value of pieces in hand (so pawns/lances/knights count more than a captured rook/bishop)
- attacks by the side to move on the 5x5 zone around the opponent king (side to move is attacking -> lower)
+ squares in the side to move's own camp (its 3 home ranks) attacked by the opponent (being invaded -> higher)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feat import attack_maps, split, HVAL


def feature(board):
    us = board.turn
    them = 1 - us
    pcs = board.pieces
    hand = board.pieces_in_hand
    att = attack_maps(pcs)
    hn = sum(hand[0]) + sum(hand[1])
    hv = sum(n * v for c in (0, 1) for n, v in zip(hand[c], HVAL))
    # attacks by us on 5x5 around their king
    kf, kr = divmod(board.king_square(them), 9)
    k5 = 0
    for df in range(-2, 3):
        for dr in range(-2, 3):
            f, r = kf + df, kr + dr
            if 0 <= f < 9 and 0 <= r < 9:
                k5 += att[us][f * 9 + r]
    # squares in our camp attacked by them
    camp = 0
    for sq in range(81):
        r = sq % 9
        rel = (8 - r) if us == 0 else r  # 0 = our back rank
        if rel <= 2 and att[them][sq] > 0:
            camp += 1
    return 24.8 * min(hn, 8) - 0.0167 * hv - 3.43 * k5 + 3.11 * camp
