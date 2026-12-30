#!/bin/bash
# final.sh: the full vertical render, 1080x1920, 24 fps, in pieces; safe to run again, finished frames are kept
cd "$(dirname "$0")"; F=D:/planets-colliding/final; mkdir -p $F; unset FLAT SCRIPT CLIP SHOT CAND; export ANIM=1; Q="@volume_biased=1"
part(){ # folder start end
  for try in 1 2 3; do n=0; for ((i=$2;i<$3;i++)); do [ -s "$F/$1/tall/$(printf %04d $i).png" ] && n=$((n+1)); done
    [ $n -eq $(($3-$2)) ] && { echo "$(date +%T) $1 $2-$3 complete"; return; }
    echo "$(date +%T) $1 $2-$3 try $try ($n done)"; bash run.sh $F/$1 100 64 $2:$3:1 tall | grep -v HIPEW > $F/log_$1_$2.txt; done; echo "$(date +%T) $1 $2-$3 FAILED"; }
export LOOKS=".045:6:.3:.2:.53:3.5$Q"; part hit 300 349; part hit 240 300
export SHOT=walk LOOKS=".045:6:.3:.2:1.5:3.5$Q"; part walk 0 168
export CLIP=pull LOOKS=".045:6:.3:.2:.53:3.5$Q"; part pull 0 168
unset SHOT CLIP; part hit 0 120; part hit 120 240; echo "$(date +%T) ALL DONE"
