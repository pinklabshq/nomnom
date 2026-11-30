#!/bin/sh
# scoreboard.sh - five speed numbers and a quality summary for one model.
#
#   bench/scoreboard.sh [<checkpoint-dir>] [--quick] [--dry-run]
#
# The model defaults to ~/models/inkling-2-mini. NOMNOM (build/nomnom), PROFILE (build/profile), REF
# (~/models/evals/ref-native-809382e) and LOCK (~/.cache/nomnom/gpu.lock) override the paths. --quick
# skips SB4 and the KL comparison. NOMNOM_EXP_* variables pass through and are recorded in the header.
set -u

usage() {
    echo "usage: bench/scoreboard.sh [<checkpoint-dir>] [--quick] [--dry-run]" >&2
}

quick=0
dry=0
model=
for arg in "$@"; do
    case $arg in
    --quick) quick=1 ;;
    --dry-run) dry=1 ;;
    -h | --help) usage; exit 0 ;;
    -*) echo "scoreboard.sh: unknown option $arg" >&2; usage; exit 2 ;;
    *)
        [ -z "$model" ] || {
            echo "scoreboard.sh: one model only" >&2
            usage
            exit 2
        }
        model=$arg
        ;;
    esac
done
model=${model:-$HOME/models/inkling-2-mini}

NOMNOM=${NOMNOM:-build/nomnom}
PROFILE=${PROFILE:-build/profile}
REF=${REF:-$HOME/models/evals/ref-native-809382e}
LOCK=${LOCK:-$HOME/.cache/nomnom/gpu.lock}

json_escape() {
    printf '%s' "$1" | tr '\000-\037' ' ' | sed 's/\\/\\\\/g; s/"/\\"/g'
}

jnum() {
    case ${1:-} in
    '' | - | *[!0-9.eE+-]*) printf 'null' ;;
    *) printf '%s' "$1" ;;
    esac
}

unit() {
    case ${1:-} in
    - | skipped) printf '%s' "$1" ;;
    *) printf '%s %s' "$1" "$2" ;;
    esac
}

capture() {
    if [ "$dry" = 1 ]; then
        printf '+ %s\n' "$*" >&2
    else
        "$@"
    fi
}

bench_median() {
    awk '/^median of / {
        for (i = 1; i <= NF; i++) {
            if ($i ~ /^pp[0-9]+$/) pp = $(i + 1)
            else if ($i ~ /^tg[0-9]+$/) tg = $(i + 1)
            else if ($i == "ttft") ttft = $(i + 1)
        }
    }
    END { if (pp != "") print pp, tg, ttft }'
}

profile_parse() {
    awk '
    /^## / {
        active = ($0 ~ /^## Decode, positions /)
        if (active) sec++
        next
    }
    active && /^\| \*\*sum of groups\*\*/ {
        split($0, f, "|")
        floor = f[7]
        gsub(/[ *]/, "", floor)
        if (sec == 1) floor1 = floor
        else if (sec == 2) floor2 = floor
    }
    active && /^GPU ms: / {
        ms = $3
        if (sec == 1 && ms > 0) {
            ship1 = ms
            frac1 = floor1 / ms
        } else if (sec == 2 && ms > 0) {
            ship2 = ms
        }
    }
    END {
        if (ship2 != "" && frac1 != "") printf "%.3f %.1f %.4f\n", ship2, 1000 / ship2, frac1
    }'
}

kl_parse() {
    awk '{
        for (i = 1; i <= NF; i++) {
            if ($i == "mean") mean = $(i + 1)
            else if ($i == "p99") p99 = $(i + 1)
            else if ($i == "same") top1 = $(i + 2)
            else if ($i == "dNLL") dnll = $(i + 1)
        }
        if (mean != "") {
            gsub(/%/, "", top1)
            gsub(/%/, "", dnll)
            print mean, p99, top1, dnll
        }
    }'
}

commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
now=$(date '+%Y-%m-%d %H:%M:%S %Z')
batt=$(pmset -g batt 2>/dev/null | head -1)
powermode=$(pmset -g 2>/dev/null | awk '$1 == "powermode" { print $2; exit }')
knobs=$(env | sed -n '/^NOMNOM_EXP_[A-Za-z0-9_]*=/p' | sort | tr '\n' ' ')
knobs=${knobs% }

therm_bad() {
    grep -iE 'warning level|speed_limit|CPU_Speed_Limit' "$1" | grep -viE '^Note: No ' | grep -vE '= *100$' | grep -q . ||
        ! [ -s "$1" ]
}

if [ "$dry" = 0 ]; then
    case $batt in
    *"AC Power"*) ;;
    *)
        echo "scoreboard.sh: not on AC power (${batt:-pmset gave nothing}); connect the charger and rerun" >&2
        exit 3
        ;;
    esac
    if [ "$powermode" != 2 ]; then
        echo "scoreboard.sh: powermode ${powermode:-unknown}, want 2; enable high power mode and rerun" >&2
        exit 3
    fi
fi

lock_held=0
tmpd=
failed=0
cleanup() {
    [ -n "$tmpd" ] && rm -rf "$tmpd"
    [ "$lock_held" = 1 ] && rm -rf "$LOCK"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

if [ "$dry" = 0 ]; then
    mkdir -p "$(dirname "$LOCK")" || exit 1
    while ! mkdir "$LOCK" 2>/dev/null; do
        owner=$(cat "$LOCK/owner" 2>/dev/null)
        pid=${owner%% *}
        since=$(printf '%s' "$owner" | awk '{ print $2 }')
        if [ -n "$pid" ] && [ -n "$since" ] && ! kill -0 "$pid" 2>/dev/null &&
            [ $(($(date +%s) - since)) -gt 7200 ] && mv "$LOCK" "$LOCK.stale.$$" 2>/dev/null; then
            echo "scoreboard.sh: removed stale lock ($owner)" >&2
            rm -rf "$LOCK.stale.$$"
            continue
        fi
        echo "scoreboard.sh: waiting for $LOCK (${owner:-no owner})" >&2
        sleep 10
    done
    printf '%s %s scoreboard\n' "$$" "$(date +%s)" >"$LOCK/owner"
    lock_held=1
    tmpd=$(mktemp -d "${TMPDIR:-/tmp}/scoreboard.XXXXXX") || exit 1
    pmset -g therm >"$tmpd/therm.before" 2>/dev/null
    if therm_bad "$tmpd/therm.before"; then
        cat "$tmpd/therm.before" >&2
        echo "scoreboard.sh: thermal or performance warning before the run; let the machine cool and rerun" >&2
        exit 3
    fi
fi

sb1=-
sb2_ms=-
sb2_tps=-
sb3=-
sb4=-
sb5=-
kl_mean=-
kl_p99=-
kl_top1=-
kl_dnll=-

main_out=$(capture "$NOMNOM" bench "$model" --reps 3) || { echo "scoreboard.sh: nomnom bench failed" >&2; failed=1; }
main_vals=$(printf '%s\n' "$main_out" | bench_median)
if [ -n "$main_vals" ]; then
    read -r sb3 sb1 _rest <<EOF
$main_vals
EOF
fi

if [ "$quick" = 0 ]; then
    ttft_out=$(capture "$NOMNOM" bench "$model" --prompt-tokens 10000 --decode 8 --reps 1) ||
        { echo "scoreboard.sh: TTFT run failed" >&2; failed=1; }
    ttft_vals=$(printf '%s\n' "$ttft_out" | bench_median)
    if [ -n "$ttft_vals" ]; then
        read -r _pp _tg sb4 <<EOF
$ttft_vals
EOF
    fi
else
    sb4=skipped
fi

prof_out=$(capture "$PROFILE" "$model" --bw 260 --pos 64,12000 --tokens 16 --warmup 4 --reps 3) ||
    { echo "scoreboard.sh: profile failed" >&2; failed=1; }
prof_vals=$(printf '%s\n' "$prof_out" | profile_parse)
if [ -n "$prof_vals" ]; then
    read -r sb2_ms sb2_tps sb5 <<EOF
$prof_vals
EOF
fi

if [ "$quick" = 0 ]; then
    kl_out=$(capture env NOMNOM="$NOMNOM" REF="$REF" tools/eval/kl.sh cmp "$model" decode) ||
        { echo "scoreboard.sh: KL comparison failed" >&2; failed=1; }
    kl_vals=$(printf '%s\n' "$kl_out" | kl_parse)
    if [ -n "$kl_vals" ]; then
        read -r kl_mean kl_p99 kl_top1 kl_dnll <<EOF
$kl_vals
EOF
        kl_dnll=${kl_dnll#+}
    fi
else
    kl_mean=skipped
    kl_p99=skipped
    kl_top1=skipped
    kl_dnll=skipped
fi

if [ "$dry" = 0 ]; then
    pmset -g therm >"$tmpd/therm.after" 2>/dev/null
    if therm_bad "$tmpd/therm.after"; then
        echo "scoreboard.sh: thermal or performance warning after the run; the numbers are invalid" >&2
        failed=1
    fi
    printf '%s\n' 'pmset -g therm before:' >&2
    cat "$tmpd/therm.before" >&2
    printf '%s\n' 'pmset -g therm after:' >&2
    cat "$tmpd/therm.after" >&2
fi

sb2_show=$sb2_ms
if [ "$sb2_ms" != - ] && [ "$sb2_ms" != skipped ]; then
    sb2_show="$sb2_ms ms/token, $sb2_tps tok/s"
fi
sb5_show=$sb5
if [ "$sb5" != - ] && [ "$sb5" != skipped ]; then
    sb5_show=$(awk -v f="$sb5" 'BEGIN { printf "%.1f%%", 100 * f }')
fi

printf '%s\n' '## scoreboard' ''
printf '%s\n' "- commit: \`$commit\`"
printf '%s\n' "- model: \`$model\`"
printf '%s\n' "- power: ${batt:-unknown}${powermode:+, powermode $powermode}"
printf '%s\n' "- date: $now"
printf '%s\n' "- knobs: ${knobs:-none}"
[ "$dry" = 1 ] && printf '%s\n' '- dry run: conditions, lock and commands were not executed'
printf '\n'
printf '%s\n' '| | metric | value |' '|---|---|---|'
printf '%s\n' "| SB1 | decode tg128 | $(unit "$sb1" 'tok/s') |"
printf '%s\n' "| SB2 | decode at position 12000 | $sb2_show |"
printf '%s\n' "| SB3 | prefill pp512 | $(unit "$sb3" 'tok/s') |"
printf '%s\n' "| SB4 | TTFT 10000 | $(unit "$sb4" ms) |"
printf '%s\n' "| SB5 | byte floor at position 64 | $sb5_show |"
printf '%s\n' "| KL | mean | $kl_mean |"
printf '%s\n' "| KL | p99 | $kl_p99 |"
printf '%s\n' "| KL | same top-1 | $(unit "$kl_top1" '%') |"
printf '%s\n' "| KL | dNLL | $(unit "$kl_dnll" '%') |"
printf '\n'

printf '{"commit":"%s","model":"%s","sb1":%s,"sb2_ms":%s,"sb2_tps":%s,"sb3":%s,"sb4_ms":%s,"sb5":%s,"kl_mean":%s,"kl_p99":%s,"kl_top1":%s,"kl_dnll":%s,"power":"%s","date":"%s","knobs":"%s"}\n' \
    "$(json_escape "$commit")" \
    "$(json_escape "$model")" \
    "$(jnum "$sb1")" \
    "$(jnum "$sb2_ms")" \
    "$(jnum "$sb2_tps")" \
    "$(jnum "$sb3")" \
    "$(jnum "$sb4")" \
    "$(jnum "$sb5")" \
    "$(jnum "$kl_mean")" \
    "$(jnum "$kl_p99")" \
    "$(jnum "$kl_top1")" \
    "$(jnum "$kl_dnll")" \
    "$(json_escape "${batt:-unknown}")" \
    "$(json_escape "$now")" \
    "$(json_escape "$knobs")"
if [ "$dry" = 0 ]; then
    for v in "$sb1" "$sb2_ms" "$sb3" "$sb5"; do [ "$v" = - ] && failed=1; done
    [ "$quick" = 1 ] || for v in "$sb4" "$kl_mean"; do [ "$v" = - ] && failed=1; done
fi
[ "$failed" = 0 ] || { echo "scoreboard.sh: run invalid, see the messages above" >&2; exit 1; }
