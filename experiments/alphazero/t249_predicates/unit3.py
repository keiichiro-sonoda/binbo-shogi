"""Unit 3 predicate: 'quiet, not-yet-traded position in which the side to move is not in trouble'.
score = 2*(pieces still on the board) + material balance (side to move's view, board+hand)
        - 1.5*(enemy attacks on the 5x5 around our king) + 2*(our gold/silver-type guards in that 5x5)
        + 6*max(0, our king's rank advance - 2)   (our king escaped upward / entering king)."""
import cshogi

VAL = {1: 1, 2: 3, 3: 4, 4: 5, 5: 8, 6: 10, 7: 6, 8: 0, 9: 6, 10: 6, 11: 6, 12: 6, 13: 11, 14: 13}
HVAL = [1, 3, 4, 5, 6, 8, 10]
GOLDLIKE = {7, 9, 10, 11, 12}
STEP = {1: [(0, -1)], 3: [(-1, -2), (1, -2)], 4: [(0, -1), (-1, -1), (1, -1), (-1, 1), (1, 1)],
        7: [(0, -1), (-1, -1), (1, -1), (-1, 0), (1, 0), (0, 1)],
        8: [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]}
SLIDE = {2: [(0, -1)], 5: [(1, 1), (1, -1), (-1, 1), (-1, -1)], 6: [(1, 0), (-1, 0), (0, 1), (0, -1)]}


def _moves(pt):
    if pt in GOLDLIKE:
        return STEP[7], []
    if pt == 13:
        return [(1, 0), (-1, 0), (0, 1), (0, -1)], SLIDE[5]
    if pt == 14:
        return [(1, 1), (1, -1), (-1, 1), (-1, -1)], SLIDE[6]
    return STEP.get(pt, []), SLIDE.get(pt, [])


def _attacks(P, color):
    att = [0] * 81
    for sq, p in enumerate(P):
        if not p or (0 if p < 16 else 1) != color:
            continue
        f, r = divmod(sq, 9)
        sgn = 1 if color == 0 else -1
        steps, slides = _moves(p & 15)
        for df, dr in steps:
            ff, rr = f + df, r + dr * sgn
            if 0 <= ff < 9 and 0 <= rr < 9:
                att[ff * 9 + rr] += 1
        for df, dr in slides:
            ff, rr = f + df, r + dr * sgn
            while 0 <= ff < 9 and 0 <= rr < 9:
                att[ff * 9 + rr] += 1
                if P[ff * 9 + rr]:
                    break
                ff, rr = ff + df, rr + dr * sgn
    return att


def feature(board):
    us = board.turn
    them = 1 - us
    P = board.pieces
    hand = board.pieces_in_hand
    mat = [0, 0]
    nboard = 0
    for p in P:
        if p:
            nboard += 1
            mat[0 if p < 16 else 1] += VAL[p & 15]
    for c in (0, 1):
        mat[c] += sum(h * v for h, v in zip(hand[c], HVAL))
    k = board.king_square(us)
    kf, kr = divmod(k, 9)
    att = _attacks(P, them)
    zone_att = 0
    guards = 0
    for f in range(max(0, kf - 2), min(9, kf + 3)):
        for r in range(max(0, kr - 2), min(9, kr + 3)):
            sq = f * 9 + r
            zone_att += att[sq]
            p = P[sq]
            if p and (0 if p < 16 else 1) == us and (p & 15) in (4, 7, 9, 10, 11, 12):
                guards += 1
    adv = (8 - kr) if us == cshogi.BLACK else kr
    return 2 * nboard + (mat[us] - mat[them]) - 1.5 * zone_att + 2 * guards + 6 * max(0, adv - 2)
