"""Task 305: the YaneuraOu HalfKA_hm2 input (``features/half_ka_hm2.cpp`` of 820940e), on top of binbo's HalfKP data.

The training data stays the shared HalfKP layout (``docs/kp_spec.md``: per position own 38 body + 1 side, opp 38
body; index = king_anchor * 2182 + code). A HalfKP index already fixes (anchor king, piece), so the HalfKA_hm2 row
of every body feature is a plain lookup (``collapse_map``, the tie mechanism of Task 059 with another target). What
HalfKP does not carry are the king features: HalfKA_hm2 adds BOTH kings as pieces of every perspective (own king and
enemy king share the f_king plane). They depend on the two anchors, so the model appends them per position
(``king_slots``) as "pair codes" PAIR_BASE + anchor * 81 + king square, which the same collapse map sends to their rows.

YaneuraOu's rule (MakeIndex), per perspective with its king sq_k and BonaPiece p:
  - if sq_k is on files 6-9 (sq_k >= SQ_61 = 45): sq_k = Mir(sq_k), and a board piece (p >= fe_hand_end = 90, kings
    included) gets its square mirrored; hand pieces are not mirrored;
  - row = e_king * sq_k + (p >= e_king ? p - 81 : p), e_king = 1629; 45 king squares -> 73,305 rows.
Square numbering is binbo's and YaneuraOu's alike (sq = file * 9 + rank, file 0 = 1-suji; ``trainer/yane_index_map``);
Mir(sq) = (8 - file) * 9 + rank.

Row space of the model: [0, HM_DIM) the HalfKA_hm2 rows (the deployed table, in YaneuraOu's order), HM_DIM and
HM_DIM + 1 the two side rows (sent to the pad, as in the HalfKP tie), HM_TOTAL = HM_DIM + 2, pad = HM_TOTAL.
The factorizer (Task 125) is king-independent per row % E_KING on [0, HM_DIM).
"""
from __future__ import annotations

import cshogi
import numpy as np

try:
    from . import kp
    from . import yane_index_map as ym
except ImportError:  # run with trainer/ on sys.path
    import kp
    import yane_index_map as ym

SQ_NB = 81
FE_HAND_END = 90
FE_END = 1548
F_KING = FE_END
E_KING = F_KING + SQ_NB            # 1629: rows per king square
HM_KINGS = 45                      # files 1-5
HM_DIM = HM_KINGS * E_KING         # 73305 (YaneuraOu kInputDimensions of HalfKA_hm2)
HM_TOTAL = HM_DIM + 2              # + the two side rows (binbo's turn features), which go to the pad
PAIR_BASE = kp.CANONICAL_SHARED_TOTAL   # 176744: pair codes (anchor, king square) start here
PAIR_COUNT = SQ_NB * SQ_NB
MAP_LEN = PAIR_BASE + PAIR_COUNT   # domain of the collapse map


def mir(sq: int) -> int:
    return (8 - sq // 9) * 9 + sq % 9


def make_index(sq_k: int, p: int) -> int:
    """YaneuraOu HalfKA_hm2<Friend>::MakeIndex (p: BonaPiece incl. f_king / e_king)."""
    if sq_k >= 45:
        sq_k = mir(sq_k)
        if p >= FE_HAND_END:
            piece_index, sq_p = divmod(p - FE_HAND_END, SQ_NB)
            p = FE_HAND_END + piece_index * SQ_NB + mir(sq_p)
    return E_KING * sq_k + (p - SQ_NB if p >= E_KING else p)


def build_collapse_map() -> np.ndarray:
    """cmap[x] for x in [0, MAP_LEN): HalfKP shared index -> HalfKA_hm2 row (body), side rows -> pad (HM_TOTAL),
    pair code PAIR_BASE + a * 81 + s -> the row of "a king on s" seen with anchor a (f_king plane)."""
    R = ym.build_remap()                       # binbo shared index -> FE_END * king + BonaPiece, -1 if none
    cmap = np.full(MAP_LEN, -1, dtype=np.int64)
    for b in range(kp.VIEW_DIM):
        y = int(R[b])
        if y < 0:
            continue
        king, p = divmod(y, FE_END)
        if king != b // kp.FEATURES_PER_KING:
            raise AssertionError(f"remap king mismatch at {b}")
        cmap[b] = make_index(king, p)
    cmap[kp.VIEW_DIM:PAIR_BASE] = HM_TOTAL    # side rows -> pad
    for a in range(SQ_NB):
        for s in range(SQ_NB):
            cmap[PAIR_BASE + a * SQ_NB + s] = make_index(a, F_KING + s)
    # binbo rows without a YaneuraOu slot (none are expected for real positions) -> pad as well
    cmap[cmap < 0] = HM_TOTAL
    return cmap


def king_codes(anchor_own, anchor_opp):
    """The 2 + 2 pair codes per position from the two anchors (own king in the own frame, enemy king in the enemy
    frame; ``docs/kp_spec.md`` 7(b)). Works on numpy arrays and torch tensors alike.
    own perspective: own king (a_own) and enemy king (80 - a_opp); opp perspective: its king (a_opp) and the side to
    move's king (80 - a_own)."""
    own = (PAIR_BASE + anchor_own * SQ_NB + anchor_own, PAIR_BASE + anchor_own * SQ_NB + (80 - anchor_opp))
    opp = (PAIR_BASE + anchor_opp * SQ_NB + anchor_opp, PAIR_BASE + anchor_opp * SQ_NB + (80 - anchor_own))
    return own, opp


def yane_active_hm(board: cshogi.Board) -> tuple[list[int], list[int]]:
    """Independent HalfKA_hm2 active rows (stm perspective, non-stm perspective) straight from the board, following
    half_ka_hm2.cpp with piece_list_fb / fw (40 per perspective: 38 pieces + both kings). Sorted lists (multisets)."""
    out = {}
    for pcol in (cshogi.BLACK, cshogi.WHITE):
        def rel(sq):
            return sq if pcol == cshogi.BLACK else SQ_NB - 1 - sq
        k = rel(board.king_square(pcol))
        rows = []
        for sq, piece in enumerate(board.pieces):
            if piece == cshogi.NONE:
                continue
            pt = piece & 0x0F
            friend = kp.piece_color(piece) == pcol
            if pt == cshogi.KING:
                p = (F_KING if friend else E_KING) + rel(sq)
            else:
                p = ym.F_BOARD[pt] + (0 if friend else 81) + rel(sq)
            rows.append(make_index(k, p))
        for c in (cshogi.BLACK, cshogi.WHITE):
            hand = board.pieces_in_hand[c]
            tbl = ym.F_HAND if c == pcol else ym.E_HAND
            for hk in kp.HAND_PIECE_TYPES:
                for slot in range(hand[hk]):
                    rows.append(make_index(k, tbl[hk] + slot))
        out[pcol] = sorted(rows)
    return out[board.turn], out[1 - board.turn]


def binbo_active_hm(board: cshogi.Board, cmap: np.ndarray) -> tuple[list[int], list[int]]:
    """The model's view: the shared HalfKP halves of the board (``kp.canonical_shared_halves``) through the collapse
    map, plus the king codes from the two anchors; pad rows dropped. Sorted lists."""
    own, opp = kp.canonical_shared_halves(board)
    a_own = own[0] // kp.FEATURES_PER_KING
    a_opp = opp[0] // kp.FEATURES_PER_KING
    if any(i < kp.VIEW_DIM and i // kp.FEATURES_PER_KING != a_own for i in own) or \
            any(i // kp.FEATURES_PER_KING != a_opp for i in opp):
        raise AssertionError("a half with two anchors")
    ko, kq = king_codes(a_own, a_opp)
    rows_own = [int(cmap[i]) for i in list(own) + list(ko)]
    rows_opp = [int(cmap[i]) for i in list(opp) + list(kq)]
    return (sorted(r for r in rows_own if r != HM_TOTAL), sorted(r for r in rows_opp if r != HM_TOTAL))


def main() -> int:
    """Self-check: binbo_active_hm == yane_active_hm on the test positions and random playouts."""
    import argparse
    import random
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--seed", type=int, default=305)
    args = ap.parse_args()
    cmap = build_collapse_map()
    rng = random.Random(args.seed)
    n = 0
    sfens = list(ym.TEST_SFENS)
    for _ in range(args.games):
        b = cshogi.Board()
        for _ in range(rng.randrange(0, 160)):
            moves = list(b.legal_moves)
            if not moves or b.is_draw() in (1,):
                break
            b.push(rng.choice(moves))
        sfens.append(b.sfen())
    for s in sfens:
        b = cshogi.Board(s)
        if not list(b.legal_moves):
            continue
        y = yane_active_hm(b)
        m = binbo_active_hm(b, cmap)
        if y != m:
            print(f"HM_MISMATCH {s}\n yane {y}\n binbo {m}")
            return 1
        pieces = sum(1 for x in b.pieces if x != cshogi.NONE) + sum(sum(h) for h in b.pieces_in_hand)
        if len(y[0]) != pieces or len(y[1]) != pieces:
            print(f"HM_COUNT {s} {len(y[0])} {len(y[1])}")
            return 1
        n += 1
    print(f"HM_OK positions={n} rows={HM_DIM} map_len={MAP_LEN}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
