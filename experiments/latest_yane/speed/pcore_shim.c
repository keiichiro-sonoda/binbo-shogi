// PGO の学習の bench と E コアでの照らしのときだけ LD_PRELOAD する差し込み: 「CPU 8 (P コア) で動いている」と答える。
// D のエンジンに, E コアの上で P コア用の道 (密な次の層) を通らせる。速さの測りには使わない。
int sched_getcpu(void) { return 8; }
