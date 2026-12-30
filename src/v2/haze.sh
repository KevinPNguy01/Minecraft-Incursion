#!/bin/bash
# haze.sh: a few frames with less haze, to compare with the final
cd "$(dirname "$0")"; O=D:/planets-colliding/haze; mkdir -p $O; unset ANIM FLAT SCRIPT CLIP SHOT CAND; Q="@volume_biased=1"
l(){ echo ".045:6:.3:.2:$1:3.5:.5:.3$Q,.045:6:.3:.2:$1:3.5:.15:.1$Q"; }
SHOT=walk LOOKS=$(l 1.5) bash run.sh $O/walk 100 64 150:151:1 tall
SHOT=walk CLIP=pull LOOKS=$(l .53) bash run.sh $O/pull 100 64 84:85:1 tall
LOOKS=$(l .53) bash run.sh $O/hit 100 64 60:301:240 tall
ls -la $O/*/tall
