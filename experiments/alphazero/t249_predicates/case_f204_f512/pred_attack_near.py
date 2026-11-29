"""候補: 手番側の駒が敵玉の 5x5 に何枚いるか - 相手の駒が自玉の 5x5 に何枚いるか。"""
import sys
sys.path.insert(0, 'experiments/alphazero/t249_predicates')
import shogifeat as sf
def feature(board):
    d = sf.basic(board)
    return float(d['kenemy2_them'] - d['kenemy2_us'])
