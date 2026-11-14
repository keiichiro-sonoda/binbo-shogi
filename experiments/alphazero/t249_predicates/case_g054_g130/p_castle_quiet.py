"""序盤の落ち着いた局面 (持ち駒の合計 2 枚以下, 盤上の駒 34 枚以上) で, 自玉の 5x5 にいる金銀 (と成駒) の枚数が
相手とどれだけ違うか (囲いの進み具合の差の絶対値)。g054 はこの差を 1 枚 114cp と見ていた (水匠5 はほぼ 0)。
それ以外の局面は 0。"""
import sys
sys.path.insert(0, 'experiments/alphazero/t249_predicates')
import shogifeat as sf


def feature(board):
    d = sf.basic(board)
    if d['hand_cnt_tot'] <= 2 and d['nboard_tot'] >= 34:
        return abs(d['kgs2_us'] - d['kgs2_them'])
    return 0.0
