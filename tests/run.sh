#!/bin/sh
# usage: tests/run.sh BIN... - run each test binary from the repo root (tests use
# repo-relative fixtures). Exit 77 means skipped. Exits 1 iff any test failed.
root=$(cd "$(dirname "$0")/.." && pwd) || exit 2
[ $# -gt 0 ] || { echo "run.sh: no tests given" >&2; exit 2; }
pass=0 skip=0 fail=0
for b in "$@"; do
    case $b in /*) bin=$b ;; *) bin=$PWD/$b ;; esac
    name=$(basename "$b")
    log=$bin.log
    (cd "$root" && "$bin") >"$log" 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then
        pass=$((pass + 1)); echo "PASS $name"
    elif [ $rc -eq 77 ]; then
        skip=$((skip + 1)); echo "SKIP $name"
    else
        fail=$((fail + 1)); echo "FAIL $name (exit $rc)"; cat "$log"
    fi
done
echo "$pass passed, $skip skipped, $fail failed"
[ $fail -eq 0 ]
