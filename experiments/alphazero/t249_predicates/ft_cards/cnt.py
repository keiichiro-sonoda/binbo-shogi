"""Side-to-move view piece counts by camp. rr = 0 is the enemy back rank, 8 is our back rank."""
TN = {1: "P", 2: "L", 3: "N", 4: "S", 5: "B", 6: "R", 7: "G", 8: "K", 9: "+P", 10: "+L", 11: "+N", 12: "+S", 13: "+B", 14: "+R"}
HN = ["P", "L", "N", "S", "G", "B", "R"]
NP = ["L", "N", "S", "G", "B", "R"]
SMALLPROM = ["G", "+P", "+L", "+N", "+S"]


def scan(board):
    """returns (pieces list of (side, type, rr, file_from_stm_left0..8), hand dict, own king rr)."""
    us = board.turn
    out = []
    krr = 0
    for sq, p in enumerate(board.pieces):
        if p == 0:
            continue
        c = 0 if p < 16 else 1
        t = TN[p - 16 * c]
        f, r = divmod(sq, 9)
        rr = r if us == 0 else 8 - r          # 0 = enemy back rank (一), 8 = own back rank (九)
        ff = f if us == 0 else 8 - f          # 0 = file 1, 8 = file 9 in stm orientation
        side = "o" if c == us else "e"
        if t == "K":
            if side == "o":
                krr = 8 - rr
            continue
        out.append((side, t, rr, ff))
    hand = {}
    for c in (0, 1):
        side = "o" if c == us else "e"
        for j, h in enumerate(HN):
            hand[side + h] = board.pieces_in_hand[c][j]
    return out, hand, krr


def camp(rr):
    return "enemy" if rr <= 2 else ("mid" if rr <= 5 else "own")


def handsum(hand, side, types):
    return sum(hand[side + t] for t in types)
