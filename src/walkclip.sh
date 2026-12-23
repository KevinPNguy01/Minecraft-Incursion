#!/bin/bash
# walkclip.sh <render dir>: frames -> previews/walk_*.mp4
O="$(dirname "$0")/../previews"; mkdir -p "$O"
for k in wide tall; do ffmpeg -y -v error -framerate 24 -i "$1/$k/%04d.png" -c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart "$O/walk_$k.mp4" & done; wait
