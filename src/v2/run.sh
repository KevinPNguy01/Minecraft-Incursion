#!/bin/bash
# run.sh <film.py args...>: Blender with only the useful lines
"/c/Program Files/Blender Foundation/Blender 5.2/blender.exe" -b --factory-startup -P "$(dirname "$0")/${SCRIPT:-film.py}" -- "$@" 2>&1 | grep -E "^TIME|Error|File .*src|out of memory"
