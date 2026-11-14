"""Shared board features (side-to-move view). Imported by predicate files via sys.path."""
import cshogi

# piece type codes (color-stripped): 1 P,2 L,3 N,4 S,5 B,6 R,7 G,8 K,9 +P,10 +L,11 +N,12 +S,13 +B,14 +R
VAL = {1: 90, 2: 315, 3: 405, 4: 495, 5: 855, 6: 990, 7: 540, 8: 0,
       9: 540, 10: 540, 11: 540, 12: 540, 13: 945, 14: 1395}
HVAL = [90, 315, 405, 495, 540, 855, 990]  # hand order P L N S G B R
GOLDISH = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (0, 1)]
STEPS = {
    1: [(0, -1)], 3: [(-1, -2), (1, -2)],
    4: [(-1, -1), (0, -1), (1, -1), (-1, 1), (1, 1)],
    7: GOLDISH, 9: GOLDISH, 10: GOLDISH, 11: GOLDISH, 12: GOLDISH,
    8: [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)],
    13: [(0, -1), (0, 1), (-1, 0), (1, 0)], 14: [(-1, -1), (1, -1), (-1, 1), (1, 1)],
}
SLIDES = {2: [(0, -1)], 5: [(-1, -1), (1, -1), (-1, 1), (1, 1)], 6: [(0, -1), (0, 1), (-1, 0), (1, 0)],
          13: [(-1, -1), (1, -1), (-1, 1), (1, 1)], 14: [(0, -1), (0, 1), (-1, 0), (1, 0)]}


def split(p):
    """piece code -> (color, type) or None"""
    if p == 0:
        return None
    return (0, p) if p < 16 else (1, p - 16)


def attack_maps(pieces):
    att = [[0] * 81, [0] * 81]
    for sq, p in enumerate(pieces):
        s = split(p)
        if s is None:
            continue
        c, t = s
        f, r = divmod(sq, 9)
        sgn = 1 if c == 0 else -1
        for df, dr in STEPS.get(t, []):
            ff, rr = f + df, r + dr * sgn
            if 0 <= ff < 9 and 0 <= rr < 9:
                att[c][ff * 9 + rr] += 1
        for df, dr in SLIDES.get(t, []):
            ff, rr = f + df, r + dr * sgn
            while 0 <= ff < 9 and 0 <= rr < 9:
                att[c][ff * 9 + rr] += 1
                if pieces[ff * 9 + rr] != 0:
                    break
                ff, rr = ff + df, rr + dr * sgn
    return att


def features(board):
    us = board.turn
    them = 1 - us
    pcs = board.pieces
    hand = board.pieces_in_hand
    att = attack_maps(pcs)
    d = {}
    mat = [0, 0]
    prom = [0, 0]
    nboard = [0, 0]
    for sq, p in enumerate(pcs):
        s = split(p)
        if s is None:
            continue
        c, t = s
        mat[c] += VAL[t]
        nboard[c] += t != 8
        if t >= 9:
            prom[c] += 1
    hv = [sum(n * v for n, v in zip(hand[c], HVAL)) for c in (0, 1)]
    hn = [sum(hand[c]) for c in (0, 1)]
    d["mat"] = (mat[us] + hv[us]) - (mat[them] + hv[them])
    d["hand_us"], d["hand_them"] = hv[us], hv[them]
    d["handn_us"], d["handn_them"] = hn[us], hn[them]
    d["hand_tot"] = hn[0] + hn[1]
    d["prom_us"], d["prom_them"] = prom[us], prom[them]
    for side, c in (("us", us), ("them", them)):
        e = 1 - c
        k = board.king_square(c)
        kf, kr = divmod(k, 9)
        # rank from own back rank: 0 = home rank
        d[f"krank_{side}"] = (8 - kr) if c == 0 else kr
        d[f"kfile_edge_{side}"] = min(kf, 8 - kf)
        near_att = 0  # enemy attacks on 3x3 around king
        near_att_sq = 0
        esc = 0
        def_cnt = 0  # own pieces (non-king) within cheb<=1
        def2 = 0
        enemy2 = 0  # enemy pieces within cheb<=2
        enemy_val2 = 0
        own_att = 0
        for df in range(-2, 3):
            for dr in range(-2, 3):
                ff, rr = kf + df, kr + dr
                if not (0 <= ff < 9 and 0 <= rr < 9):
                    continue
                q = ff * 9 + rr
                s = split(pcs[q])
                cheb = max(abs(df), abs(dr))
                if cheb <= 1:
                    near_att += att[e][q]
                    near_att_sq += att[e][q] > 0
                    own_att += att[c][q]
                    if cheb == 1 and (s is None or s[0] == e) and att[e][q] == 0:
                        esc += 1
                    if s is not None and s[0] == c and s[1] != 8:
                        def_cnt += 1
                if s is not None and s[0] == c and s[1] in (4, 7, 9, 10, 11, 12):
                    def2 += 1
                if s is not None and s[0] == e:
                    enemy2 += 1
                    enemy_val2 += VAL[s[1]]
        d[f"katt_{side}"] = near_att
        d[f"kattsq_{side}"] = near_att_sq
        d[f"kesc_{side}"] = esc
        d[f"kdef1_{side}"] = def_cnt
        d[f"kgs2_{side}"] = def2
        d[f"kenemy2_{side}"] = enemy2
        d[f"kenemyval2_{side}"] = enemy_val2
        d[f"kown_att_{side}"] = own_att
    d["incheck"] = int(board.is_check())
    d["nmoves"] = len(list(board.legal_moves))
    d["nboard"] = nboard[0] + nboard[1]
    # total attacked squares in enemy camp
    return d


def mate_feats(board):
    m_us = int(bool(board.mate_move_in_1ply())) if not board.is_check() else 0
    m_them = 0
    if not board.is_check():
        board.push_pass()
        m_them = int(bool(board.mate_move_in_1ply()))
        board.pop_pass()
    return m_us, m_them


def capture_gain(board, att_def):
    """Best simple capture gain for the side to move: captured value minus mover value if the square is defended."""
    pcs = board.pieces
    best = 0
    for m in board.legal_moves:
        if cshogi.move_is_drop(m):
            continue
        to = cshogi.move_to(m) if hasattr(cshogi, 'move_to') else (m & 0x7f)
        cap = pcs[to]
        if cap == 0:
            continue
        fr = cshogi.move_from(m)
        g = VAL[split(cap)[1]] - (VAL[split(pcs[fr])[1]] if att_def[to] else 0)
        if split(pcs[fr])[1] == 8 and att_def[to]:
            continue
        best = max(best, g)
    return best
