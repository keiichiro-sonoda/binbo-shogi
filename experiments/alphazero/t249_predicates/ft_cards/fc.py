"""stm-view board helpers for the FT card predicates (card 6..11 of task219_F512)."""
# cshogi piece types: 1 P,2 L,3 N,4 S,5 B,6 R,7 G,8 K,9 +P,10 +L,11 +N,12 +S,13 +B(馬),14 +R(竜)
PROMO_SMALL = (9, 10, 11, 12)


def pieces(board):
    """[(own: bool, type, f, r)], f 0 = 1筋 .. 8 = 9筋, r 0 = 一段 (相手の奥) .. 8 = 九段 (自分の奥), 手番の側から見る。"""
    us = board.turn
    out = []
    for sq, p in enumerate(board.pieces):
        if p == 0:
            continue
        c = 0 if p < 16 else 1
        s = sq if us == 0 else 80 - sq
        f, r = divmod(s, 9)
        out.append((c == us, p - 16 * c, f, r))
    return out


def hands(board):
    us = board.turn
    return board.pieces_in_hand[us], board.pieces_in_hand[1 - us]  # order P L N S G B R


def king(board, own=True):
    c = board.turn if own else 1 - board.turn
    s = board.king_square(c)
    s = s if board.turn == 0 else 80 - s
    return divmod(s, 9)
