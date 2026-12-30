#!/bin/bash
# final2.sh: version 2 of the full vertical render, 1080x1920, 24 fps, in pieces; safe to run again, finished frames are kept
cd "$(dirname "$0")"; F=D:/planets-colliding/final2; mkdir -p $F; unset FLAT SCRIPT CLIP SHOT CAND; export ANIM=1; Q="@volume_biased=1"
part(){ # folder start end
  for try in 1 2 3; do n=0; for ((i=$2;i<$3;i++)); do [ -s "$F/$1/tall/$(printf %04d $i).png" ] && n=$((n+1)); done
    [ $n -eq $(($3-$2)) ] && { echo "$(date +%T) $1 $2-$3 complete"; return; }
    echo "$(date +%T) $1 $2-$3 try $try ($n done)"; bash run.sh $F/$1 100 64 $2:$3:1 tall | grep -v HIPEW > $F/log_$1_$2.txt; done; echo "$(date +%T) $1 $2-$3 FAILED"; }
T=":10:.15:.1:2:.16:1.5$Q"      # soft shadows, nearly clear air, blue band between the planets
export SHOT=walk CLIP=pull LOOKS=".045:5:.3:.2:.53$T"; part pull 0 168
unset CLIP; export LOOKS=".045:5:.3:.2:1.5$T"; part walk 0 168
unset SHOT; export LOOKS=".045:5:.3:.2:.53$T"; part hit 290 348; part hit 0 120; part hit 120 220; part hit 220 290; echo "$(date +%T) ALL DONE"
