#!/bin/bash
# Waits until total CPU use averages under $1 percent (default 10) over 10 s, then runs the rest of the line.
# Prints the busy percentage and package temperature it started at.
limit=${1:-10}; shift
busy() { read -r _ a b c d e f g _ < /proc/stat; t1=$((a+b+c+d+e+f+g)); i1=$((d+e)); sleep 10
  read -r _ a b c d e f g _ < /proc/stat; t2=$((a+b+c+d+e+f+g)); i2=$((d+e)); echo $(( 100 - 100 * (i2 - i1) / (t2 - t1) )); }
quiet=0
while [ $quiet -lt 1 ]; do b=$(busy); if [ "$b" -lt "$limit" ]; then quiet=$((quiet+1)); else quiet=0; fi; done
echo "quiet: cpu ${b}% $(sensors 2>/dev/null | grep -m1 Package | awk '{print $4}') load $(cut -d' ' -f1-3 /proc/loadavg)" >&2
exec "$@"
