"""card 7 (FT 404): 2筋が通っている: 自分の飛車 (竜・香) が 2筋の下にいて, 2筋の 2四〜2八 に駒 (特に歩) がない。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fc import pieces


def feature(board):
    rook = 0.0
    block = 0.0
    for own, t, f, r in pieces(board):
        if f != 1:
            continue
        if own and t in (6, 14) and r >= 4:
            rook = max(rook, 1.0 if r >= 5 else 0.5)
        elif own and t == 2 and r >= 6:
            rook = max(rook, 1.0)
        elif own and t == 1 and 4 <= r <= 6:
            block += 1          # 自分の歩が 2五〜2七 (飛車先の歩が切れていない)
        elif (not own) and t in (1, 2) and 3 <= r <= 7:
            block += 1          # 相手の歩・香が 2四〜2八
        elif t not in (8,) and 5 <= r <= 7:
            block += 0.5        # それ以外の駒が 2六〜2八 に挟まる
    return 1.4 * rook - 1.7 * block
