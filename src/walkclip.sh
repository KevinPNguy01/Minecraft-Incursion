#!/bin/bash
# walkclip.sh <render dir>: frames -> previews/walk_*.mp4
O="$(dirname "$0")/../previews"; mkdir -p "$O"
for k in wide tall; do ffmpeg -y -v error -framerate 24 -i "$1/$k/%04d.png" -c:v libx264 -crf 24 -maxrate 12M -bufsize 24M -pix_fmt yuv420p -movflags +faststart "$O/${2:-walk}_$k.mp4" & done; wait
