"""Unit 6: the side to move is better off (material, own king not under attack), more so early in the game,
and with its own king advanced / the opponent's king kept back (entering-king direction).
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feat import attack_maps, split, VAL, HVAL


def feature(board):
    us = board.turn
    them = 1 - us
    pcs = board.pieces
    hand = board.pieces_in_hand
    att = attack_maps(pcs)
    mat = [0, 0]
    for p in pcs:
        s = split(p)
        if s is not None:
            mat[s[0]] += VAL[s[1]]
    for c in (0, 1):
        mat[c] += sum(n * v for n, v in zip(hand[c], HVAL))
    m = mat[us] - mat[them]
    hn = sum(hand[0]) + sum(hand[1])
    # enemy attacks on 3x3 around our king (multiplicity)
    kf, kr = divmod(board.king_square(us), 9)
    katt = 0
    for df in (-1, 0, 1):
        for dr in (-1, 0, 1):
            f, r = kf + df, kr + dr
            if 0 <= f < 9 and 0 <= r < 9:
                katt += att[them][f * 9 + r]
    def krank(c):
        r = board.king_square(c) % 9
        return (8 - r) if c == 0 else r  # 0 = own back rank
    return 95.8 * math.tanh(m / 2000) - 9.62 * katt - 1.34 * hn + 13.0 * krank(us) - 8.09 * krank(them)
