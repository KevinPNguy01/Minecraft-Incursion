#!/bin/bash
cd "$(dirname "$0")"; E=D:/planets-colliding/export; K=D:/planets-colliding/cache; B="--cut 300 --chunk 9 --chunk-rmax 1840"
python voxmesh.py $E/low2.bin $K/low2.npz --center -1966 2512 --ground -73 $B & python voxmesh.py $E/up2.bin $K/up2.npz --center 3945 -3192 --ground -92 $B & wait
time python sim.py 24
