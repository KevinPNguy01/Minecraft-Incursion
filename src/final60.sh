#!/bin/bash
# final60.sh [sample12|sample3]: 1080x1920 at 60 fps, in pieces; safe to run again, finished frames are kept
cd "$(dirname "$0")"; F=D:/planets-colliding/final60; mkdir -p $F; unset FLAT SCRIPT CLIP SHOT CAND BENCH CHECK; export ANIM=1 FPS=60; T=":10:.15:.1:2:.16:1.5@volume_biased=1"; A="&adaptive_threshold=.07"; B="&adaptive_threshold=.1&volume_step_rate=2"
part(){ # folder start end samples
  for try in 1 2 3; do n=0; for ((i=$2;i<$3;i++)); do [ -s "$F/$1/tall/$(printf %04d $i).png" ] && n=$((n+1)); done
    [ $n -eq $(($3-$2)) ] && { echo "$(date +%T) $1 $2-$3 complete"; return; }
    echo "$(date +%T) $1 $2-$3 try $try ($n done)"; bash run.sh $F/$1 100 $4 $2:$3:1 tall | grep -v HIPEW > $F/log_$1_$2.txt; done; echo "$(date +%T) $1 $2-$3 FAILED"; }
walk(){ SHOT=walk LOOKS=".045:5:.3:.2:1.5$T$A" part walk $1 $2 24; }
pull(){ SHOT=walk CLIP=pull LOOKS=".045:5:.3:.2:.53$T$A" part pull $1 $2 24; }
hit(){ LOOKS=".045:5:.3:.2:.53$T$B" part hit $1 $2 16; }
case $1 in
 sample12) walk 120 240; pull 150 270 ;;
 sample3) hit 749 869 ;;
 clips12) walk 0 420; pull 0 420 ;;
 *) walk 0 420; pull 0 420; hit 749 869; hit 0 240; hit 240 516; hit 516 660; hit 660 749 ;;
esac; echo "$(date +%T) ALL DONE"
