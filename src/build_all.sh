#!/bin/bash
# meshes for every layer, two at a time
cd "$(dirname "$0")"; E=D:/planets-colliding/export; K=D:/planets-colliding/cache
r(){ n=$1; shift; python voxmesh.py $E/$n.bin $K/$n.npz "$@" 2>&1 | grep -v '^  ' ; }
LO="--center -1966 2512 --ground -73"; UP="--center 3945 -3192 --ground -92"
A="--chunk 5 --chunk-rmax 430 --closed"; B="--cut 300 --chunk 9 --chunk-rmax 1300"
r low1 $LO $A & r up1 $UP $A & wait; r low2 $LO $B & r up2 $UP $B & wait
r low4 $LO --cut 1300 & r up4 $UP --cut 1300 & wait
r low8 $LO --cut 3200 --rmax 6400 & r up8 $UP --cut 3800 --rmax 7600 & wait
