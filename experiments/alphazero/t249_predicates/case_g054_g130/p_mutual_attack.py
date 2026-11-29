"""攻め合いの激しさ: 両玉の 5x5 に来ている相手の利きの合計 (自玉への利き + 相手玉への利き)。
g130 の大きな改善 (と大きな悪化) はここに集まる: 順位相関は小さいが, 点数の上位 5% で高い。"""
import sys
sys.path.insert(0, 'experiments/alphazero/t249_predicates')
import shogifeat as sf


def feature(board):
    d = sf.basic(board)
    return d['katt2_us'] + d['katt2_them']
