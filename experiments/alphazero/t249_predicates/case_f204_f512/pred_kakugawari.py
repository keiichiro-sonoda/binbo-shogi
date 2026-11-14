"""F512 が F204 より水匠5 から遠い側の候補: 角交換型 (両者が角をちょうど 1 枚ずつ持ち, 歩以外の持ち駒はそれだけ)。"""
def feature(board):
    h = board.pieces_in_hand
    both_one_bishop = h[0][5] == 1 and h[1][5] == 1
    other = sum(h[c][k] for c in (0, 1) for k in (1, 2, 3, 4, 6))
    return 1.0 if both_one_bishop and other == 0 else 0.0
