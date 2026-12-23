#!/bin/bash
# prev2.sh <clip...>: quick lit preview, half size; clip 3 at 12 fps. Finished frames are kept.
cd "$(dirname "$0")"; P=D:/planets-colliding/prev2; mkdir -p $P; unset FLAT SCRIPT CLIP SHOT CAND; export ANIM=1; L=":10:.15:.1:2@volume_biased=1"
for c in "$@"; do case $c in
 walk) SHOT=walk LOOKS=".045:5:.3:.2:1.5$L" bash run.sh $P/walk 50 12 0:168:1 tall ;;
 pull) SHOT=walk CLIP=pull LOOKS=".045:5:.3:.2:.53$L" bash run.sh $P/pull 50 12 0:168:1 tall ;;
 hit) LOOKS=".045:5:.3:.2:.53$L" bash run.sh $P/hit 50 12 0:354:2 tall ;;
esac | grep -v HIPEW > $P/log_$c.txt; tail -2 $P/log_$c.txt; done
