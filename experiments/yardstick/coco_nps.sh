#!/bin/bash
# usage: nps.sh ROOT ; 1-thread nps of tanuki- Hao vs COCO on the 820940e 256 build, alternating, 3 rounds x 3 positions
R=$1; E=$R/engines/yaneuraou/source/YaneuraOu-by-gcc
P1="startpos"
P2="startpos moves 7g7f 3c3d 2g2f 4c4d 2f2e 2b3c 3i4h 8b2b 5i6h 5a6b 6h7h 6b7b 4g4f 3a3b 9g9f 9c9d"
P3="startpos moves 7g7f 8c8d 2g2f 8d8e 8h7g 3c3d 7i8h 4a3b 6i7h 2b7g+ 8h7g"
one() { # evaldir pos
  { echo usi; echo "setoption name EvalDir value $1"; echo "setoption name Threads value 1"; echo "setoption name BookFile value no_book";
    echo isready; sleep 4; echo usinewgame; echo "position $2"; echo "go nodes 3000000"; sleep 12; echo quit; } | taskset -c 2 $E 2>&1 |
    grep -E 'override|^info.*nodes 3[0-9]{6}|bestmove|error|Error' | tail -3 | sed "s|^|$(basename $(dirname $1))\t|"
}
for r in 1 2 3; do for p in "$P1" "$P2" "$P3"; do
  one $R/engines/yaneuraou/eval "$p"; one $R/engines/coco_v1.10.2/eval "$p"; done; done
