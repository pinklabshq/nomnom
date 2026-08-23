#!/usr/bin/env bash
# nomnom doctor - machine check (informational, never fails the build)
set -u
echo "== nomnom doctor =="
printf "os        : "; uname -s
printf "arch      : "; uname -m
if command -v cc >/dev/null 2>&1; then printf "cc        : "; cc --version | head -1; else echo "cc        : MISSING"; fi
case "$(uname -s)" in
  Darwin) echo "mem       : $(( $(sysctl -n hw.memsize) / 1024 / 1024 / 1024 )) GB" ;;
  Linux)  free -g | awk '/Mem/{print "mem       : "$2" GB"}' ;;
esac
df -h . | awk 'NR==2{print "disk avail: "$4}'
echo "next: make && make test"
exit 0
