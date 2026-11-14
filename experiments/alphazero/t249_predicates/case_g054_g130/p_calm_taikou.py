"""g054 -> g130 で水匠5 に確実に近づく局面:
 (1) ふつうの局面: 両玉が自陣 (上がっていない), 駒の損得が小さい, 持ち駒の合計が中盤らしい (5 枚前後)
 (2) 序盤の落ち着いた局面 (持ち駒 2 枚以下, 盤上 34 枚以上) では, 対抗形 (どちらかの飛車が振り飛車の側) と
     囲いの進み具合の差 (玉の 5x5 の金銀の枚数の差) で加点 — g054 がここで ±1000cp 級の過大評価をしていた。
score = -max(0, 進んだ方の玉の段-1) - |駒の損得|/6 - |持ち駒の合計-5|/4 + 序盤なら (振り飛車の側の数 + |金銀の差|/2)"""
import sys
sys.path.insert(0, 'experiments/alphazero/t249_predicates')
import shogifeat as sf


def feature(board):
    d = sf.basic(board)
    kmax = max(d['krank_us'], d['krank_them'])
    s = -max(0, kmax - 1) - abs(d['mat_diff']) / 6 - abs(d['hand_cnt_tot'] - 5) / 4
    if d['hand_cnt_tot'] <= 2 and d['nboard_tot'] >= 34:
        nf = 0
        for sq, p in enumerate(board.pieces):
            f = sq // 9 + 1
            if p == 6 and f >= 5:       # 先手の (成っていない) 飛車が 5〜9 筋
                nf += 1
            if p == 22 and f <= 5:      # 後手の飛車が 1〜5 筋
                nf += 1
        s += nf + abs(d['kgs2_us'] - d['kgs2_them']) / 2
    return s
