"""g054 -> g130 の改善が確実に出る「ふつうの局面」: 両玉が自陣にいて (上がっていない), 駒の損得が小さく,
持ち駒が中盤らしい数 (合計 5 枚前後) の局面ほど高い。入玉・中段玉, 大差の駒得, 持ち駒の山では低い。
score = -max(0, 進んだ方の玉の段 - 1) - |駒の損得 (盤+持ち駒, 歩=1 金=6 飛=10)|/6 - |持ち駒の合計枚数 - 5|/4"""
import sys
sys.path.insert(0, 'experiments/alphazero/t249_predicates')
import shogifeat as sf


def feature(board):
    d = sf.basic(board)
    kmax = max(d['krank_us'], d['krank_them'])
    return -max(0, kmax - 1) - abs(d['mat_diff']) / 6 - abs(d['hand_cnt_tot'] - 5) / 4
