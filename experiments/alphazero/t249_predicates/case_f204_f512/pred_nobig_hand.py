"""F512 が F204 より水匠5 に近い側の候補: 飛角が駒台に無い (両者の持ち駒の飛・角の枚数の和を負にしたもの)。"""
def feature(board):
    h = board.pieces_in_hand  # [black, white], order P L N S G B R
    return -float(h[0][5] + h[0][6] + h[1][5] + h[1][6])
