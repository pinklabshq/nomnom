#!/bin/sh
# Coverage gate: every `kernel void NAME` in src/gpu/kernels must have a row in tests/kernels.txt
# naming a test file, and that file must mention NAME. The t_kernel_list binary ($1) lists the entry
# points of the compiled library, which must be exactly the kernels found in the source.
cd "$(dirname "$0")/.." || exit 2
[ -n "${1:-}" ] || { echo "usage: check_kernels.sh T_KERNEL_LIST" >&2; exit 2; }
names=$(grep -ho 'kernel void [A-Za-z0-9_]*' src/gpu/kernels/*.metal | awk '{print $3}' | sort -u)
lib=$("$1") || { echo "kernels.txt: $1 failed"; exit 1; }
lib=$(printf '%s\n' "$lib" | sort -u)
if [ "$names" != "$lib" ]; then
    echo "kernels.txt: the compiled library's kernels differ from the source's"
    echo "  source:  $(echo $names)"
    echo "  library: $(echo $lib)"
    exit 1
fi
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
