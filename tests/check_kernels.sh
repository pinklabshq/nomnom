#!/bin/sh
# Coverage gate: every `kernel void NAME` in src/gpu/kernels must have a row in
# tests/kernels.txt naming a test file, and that file must mention NAME.
# An optional t_kernel_list binary adds entry points the compiled library exposes,
# so macro-generated kernels are covered too.
cd "$(dirname "$0")/.." || exit 2
names=$(grep -ho 'kernel void [A-Za-z0-9_]*' src/gpu/kernels/*.metal | awk '{print $3}' | grep -v '^NAME$')
if [ -n "${1:-}" ] && listed=$("$1" 2>/dev/null); then
    names="$names
$listed"
fi
names=$(printf '%s\n' "$names" | grep . | sort -u)
rc=0
n=0
for k in $names; do
    n=$((n + 1))
    file=$(awk -F'|' -v k="$k" '$1 ~ "^[[:space:]]*" k "[[:space:]]*$" { gsub(/[[:space:]]/, "", $3); print $3; exit }' tests/kernels.txt)
    if [ -z "$file" ]; then
        echo "kernels.txt: no row for kernel $k"
        rc=1
    elif [ ! -f "tests/$file" ]; then
        echo "kernels.txt: kernel $k names missing test file tests/$file"
        rc=1
    elif ! grep -qw "$k" "tests/$file"; then
        echo "kernels.txt: tests/$file does not reference kernel $k"
        rc=1
    fi
done
[ $rc -eq 0 ] && echo "kernels.txt: all $n kernels covered"
exit $rc
