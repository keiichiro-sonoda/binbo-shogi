"""Unit 4 predicate: 'the side to move is behind in material, and the opponent's king is escaping into our camp'.
score = (opponent material - our material), hand pieces weighted above board pieces, pawns nearly ignored
        + 8*max(0, opponent king's advance - 2) - 6*max(0, our king's advance - 2)."""
import cshogi

BV = {1: 1, 2: 3, 3: 4, 4: 6, 5: 8, 6: 9, 7: 7, 8: 0, 9: 5, 10: 5, 11: 5, 12: 5, 13: 12, 14: 13}
HV = [1, 4, 5, 6, 7, 9, 12]  # P L N S G B R in hand


def feature(board):
    us = board.turn
    them = 1 - us
    m = [0, 0]
    for p in board.pieces:
        if p:
            m[0 if p < 16 else 1] += BV[p & 15]
    for c in (0, 1):
        m[c] += sum(h * v for h, v in zip(board.pieces_in_hand[c], HV))

    def adv(c):
        r = board.king_square(c) % 9
        return (8 - r) if c == cshogi.BLACK else r
    return (m[them] - m[us]) + 8 * max(0, adv(them) - 2) - 6 * max(0, adv(us) - 2)
