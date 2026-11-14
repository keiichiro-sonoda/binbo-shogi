"""Board features for neuron interpretation (cshogi). Everything from the side-to-move (stm) view.

Squares: sq = f*9 + r, f=0 is file 1, r=0 is rank 1 (top, white's camp). Black moves toward r-1.
"""
import cshogi

# piece codes (cshogi): 1 P,2 L,3 N,4 S,5 B,6 R,7 G,8 K,9 +P,10 +L,11 +N,12 +S,13 +B,14 +R ; white = +16
VAL = {1: 1, 2: 3, 3: 4, 4: 5, 5: 8, 6: 10, 7: 6, 8: 0, 9: 6, 10: 6, 11: 6, 12: 6, 13: 10, 14: 12}
HANDVAL = [1, 3, 4, 5, 6, 8, 10]  # P L N S G B R  (cshogi hand order)
# 24-point (nyugyoku) points: big pieces 5, others 1
PTS = {1: 1, 2: 1, 3: 1, 4: 1, 5: 5, 6: 5, 7: 1, 8: 0, 9: 1, 10: 1, 11: 1, 12: 1, 13: 5, 14: 5}
HANDPTS = [1, 1, 1, 1, 1, 5, 5]

GOLDS = [(0, -1), (-1, -1), (1, -1), (-1, 0), (1, 0), (0, 1)]
STEPS = {
    1: [(0, -1)], 3: [(-1, -2), (1, -2)],
    4: [(0, -1), (-1, -1), (1, -1), (-1, 1), (1, 1)],
    7: GOLDS, 9: GOLDS, 10: GOLDS, 11: GOLDS, 12: GOLDS,
    8: [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)],
    13: [(0, -1), (0, 1), (-1, 0), (1, 0)], 14: [(-1, -1), (1, -1), (-1, 1), (1, 1)],
}
SLIDES = {2: [(0, -1)], 5: [(-1, -1), (1, -1), (-1, 1), (1, 1)], 6: [(0, -1), (0, 1), (-1, 0), (1, 0)],
          13: [(-1, -1), (1, -1), (-1, 1), (1, 1)], 14: [(0, -1), (0, 1), (-1, 0), (1, 0)]}


def color_of(p):
    return 0 if p < 16 else 1


def attack_maps(pieces):
    """att[c][sq] = number of c's pieces attacking sq."""
    att = [[0] * 81, [0] * 81]
    for sq, p in enumerate(pieces):
        if p == 0:
            continue
        c = color_of(p)
        t = p - 16 * c
        f, r = divmod(sq, 9)
        s = 1 if c == 0 else -1  # forward = r - 1 for black, r + 1 for white
        for df, dr in STEPS.get(t, []):
            nf, nr = f + df, r + dr * s
            if 0 <= nf < 9 and 0 <= nr < 9:
                att[c][nf * 9 + nr] += 1
        for df, dr in SLIDES.get(t, []):
            nf, nr = f + df, r + dr * s
            while 0 <= nf < 9 and 0 <= nr < 9:
                att[c][nf * 9 + nr] += 1
                if pieces[nf * 9 + nr] != 0:
                    break
                nf += df
                nr += dr * s
    return att


def rel_rank(sq, c):
    """0 = own back rank, 8 = enemy back rank, for color c."""
    r = sq % 9
    return 8 - r if c == 0 else r


def near(sq, d):
    f, r = divmod(sq, 9)
    out = []
    for a in range(-d, d + 1):
        for b in range(-d, d + 1):
            nf, nr = f + a, r + b
            if 0 <= nf < 9 and 0 <= nr < 9:
                out.append(nf * 9 + nr)
    return out


def basic(board):
    """dict of named features, stm view (us = side to move, them = other)."""
    us = board.turn
    them = 1 - us
    pcs = board.pieces
    hand = board.pieces_in_hand
    att = attack_maps(pcs)
    d = {}
    mat = [0, 0]
    pts = [0, 0]
    nboard = [0, 0]
    nprom = [0, 0]
    npawn = [0, 0]
    nbig = [0, 0]
    in_enemy_camp = [0, 0]
    for sq, p in enumerate(pcs):
        if p == 0:
            continue
        c = color_of(p)
        t = p - 16 * c
        mat[c] += VAL[t]
        pts[c] += PTS[t]
        if t != 8:
            nboard[c] += 1
        if t >= 9:
            nprom[c] += 1
        if t == 1:
            npawn[c] += 1
        if t in (5, 6, 13, 14):
            nbig[c] += 1
        if t != 8 and rel_rank(sq, c) >= 6:
            in_enemy_camp[c] += 1
    hmat = [sum(v * n for v, n in zip(HANDVAL, hand[c])) for c in (0, 1)]
    hcnt = [sum(hand[c]) for c in (0, 1)]
    hpts = [sum(v * n for v, n in zip(HANDPTS, hand[c])) for c in (0, 1)]
    for c in (0, 1):
        nbig[c] += hand[c][5] + hand[c][6]
    ksq = [board.king_square(0), board.king_square(1)]
    krel = [rel_rank(ksq[c], c) for c in (0, 1)]
    d["mat_diff"] = (mat[us] + hmat[us]) - (mat[them] + hmat[them])
    d["mat_board_diff"] = mat[us] - mat[them]
    d["hand_mat_us"], d["hand_mat_them"] = hmat[us], hmat[them]
    d["hand_cnt_us"], d["hand_cnt_them"] = hcnt[us], hcnt[them]
    d["hand_cnt_tot"] = hcnt[0] + hcnt[1]
    d["hand_mat_tot"] = hmat[0] + hmat[1]
    d["hand_pawn_tot"] = hand[0][0] + hand[1][0]
    d["hand_nonpawn_tot"] = d["hand_cnt_tot"] - d["hand_pawn_tot"]
    d["pts_us"], d["pts_them"] = pts[us] + hpts[us], pts[them] + hpts[them]
    d["prom_us"], d["prom_them"] = nprom[us], nprom[them]
    d["prom_tot"] = nprom[0] + nprom[1]
    d["pawn_board_tot"] = npawn[0] + npawn[1]
    d["nboard_tot"] = nboard[0] + nboard[1]
    d["big_us"], d["big_them"] = nbig[us], nbig[them]
    d["camp_us"], d["camp_them"] = in_enemy_camp[us], in_enemy_camp[them]
    d["krank_us"], d["krank_them"] = krel[us], krel[them]
    d["kfile_us_edge"] = min(ksq[us] // 9, 8 - ksq[us] // 9)
    d["kfile_them_edge"] = min(ksq[them] // 9, 8 - ksq[them] // 9)
    d["kentered_us"] = int(krel[us] >= 6)
    d["kentered_them"] = int(krel[them] >= 6)
    for name, k, side in (("us", ksq[us], us), ("them", ksq[them], them)):
        other = 1 - side
        n1 = near(k, 1)
        n2 = near(k, 2)
        d[f"katt1_{name}"] = sum(att[other][s] for s in n1)          # enemy attacks around this king (3x3)
        d[f"katt1sq_{name}"] = sum(1 for s in n1 if att[other][s])   # attacked squares in 3x3
        d[f"kdef1_{name}"] = sum(att[side][s] for s in n1 if s != k)  # own coverage around king
        d[f"kgs2_{name}"] = sum(1 for s in n2 if pcs[s] and color_of(pcs[s]) == side and (pcs[s] - 16 * side) in (4, 7, 9, 10, 11, 12))
        d[f"kown2_{name}"] = sum(1 for s in n2 if pcs[s] and color_of(pcs[s]) == side and s != k)
        d[f"kenemy2_{name}"] = sum(1 for s in n2 if pcs[s] and color_of(pcs[s]) == other)
        d[f"katt2_{name}"] = sum(att[other][s] for s in n2)
        # free escape squares: empty or enemy piece, not attacked by other side
        esc = 0
        for s in n1:
            if s == k:
                continue
            p = pcs[s]
            if (p == 0 or color_of(p) == other) and att[other][s] == 0:
                esc += 1
        d[f"kesc_{name}"] = esc
    d["incheck"] = int(board.is_check())
    d["mate1"] = int(bool(board.mate_move_in_1ply()))
    d["nlegal"] = len(list(board.legal_moves))
    d["att_tot_us"] = sum(att[us])
    d["att_tot_them"] = sum(att[them])
    d["turn_black"] = int(us == 0)
    return d


def attack_min(pieces):
    """mn[c][sq] = smallest value among c's attackers of sq (99 if none)."""
    mn = [[99] * 81, [99] * 81]
    for sq, p in enumerate(pieces):
        if p == 0:
            continue
        c = color_of(p)
        t = p - 16 * c
        v = VAL[t] if t != 8 else 50
        f, r = divmod(sq, 9)
        s = 1 if c == 0 else -1
        for df, dr in STEPS.get(t, []):
            nf, nr = f + df, r + dr * s
            if 0 <= nf < 9 and 0 <= nr < 9:
                q = nf * 9 + nr
                mn[c][q] = min(mn[c][q], v)
        for df, dr in SLIDES.get(t, []):
            nf, nr = f + df, r + dr * s
            while 0 <= nf < 9 and 0 <= nr < 9:
                q = nf * 9 + nr
                mn[c][q] = min(mn[c][q], v)
                if pieces[q] != 0:
                    break
                nf += df
                nr += dr * s
    return mn


def extra(board):
    us = board.turn
    them = 1 - us
    pcs = board.pieces
    att = attack_maps(pcs)
    mn = attack_min(pcs)
    gain = [0, 0]  # gain[c] = best SEE-lite gain for c capturing an enemy piece
    nhang = [0, 0]
    for sq, p in enumerate(pcs):
        if p == 0:
            continue
        c = color_of(p)
        t = p - 16 * c
        if t == 8:
            continue
        o = 1 - c
        if att[o][sq]:
            v = VAL[t]
            g = v if att[c][sq] == 0 else max(0, v - mn[o][sq])
            if g > 0:
                nhang[c] += 1
            gain[o] = max(gain[o], g)
    d = {"gain_us": gain[us], "gain_them": gain[them], "nhang_us": nhang[us], "nhang_them": nhang[them]}
    if not board.is_check():
        board.push_pass()
        d["nlegal_them"] = len(list(board.legal_moves))
        d["mate1_them"] = int(bool(board.mate_move_in_1ply())) if not board.is_check() else 0
        board.pop_pass()
    else:
        d["nlegal_them"] = 0
        d["mate1_them"] = 0
    return d
