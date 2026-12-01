/* budget - the expert-cache decision and its request parser. */
#include "model/budget.h"

#include <mach/mach.h>
#include <mach/vm_page_size.h>
#include <stdio.h>
#include <string.h>

#define NN_WS_HEADROOM_MB 512

/* bytes from a decimal GB string: "7.5" is 7500000000; digits past the ninth fractional one must be 0,
 * so the value is exact */
static int parse_gb(const char *s, uint64_t *out) {
    const uint64_t nano = 1000000000ull;
    uint64_t whole = 0;
    int digits = 0;
    for (; *s >= '0' && *s <= '9'; s++, digits++) {
        if (whole > (UINT64_MAX - 9) / 10) return -1;
        whole = whole * 10 + (uint64_t)(*s - '0');
    }
    if (!digits) return -1;
    uint64_t frac = 0, unit = nano;
    if (*s == '.') {
        int places = 0;
        for (s++; *s >= '0' && *s <= '9'; s++, places++) {
            if (places >= 9) {
                if (*s != '0') return -1;
                continue;
            }
            unit /= 10;
            frac += (uint64_t)(*s - '0') * unit;
        }
        if (!places) return -1;
    }
    if (*s) return -1;
    if (whole > (UINT64_MAX - frac) / nano) return -1;
    const uint64_t bytes = whole * nano + frac;
    if (!bytes) return -1;
    *out = bytes;
    return 0;
}

int nn_budget_parse(const char *s, nn_budget_req_t *out) {
    static const struct {
        const char *name;
        nn_budget_tier_t tier;
    } names[] = {
        {"auto", NN_BUDGET_AUTO},
        {"full", NN_BUDGET_FULL},
        {"balanced", NN_BUDGET_BALANCED},
        {"lite", NN_BUDGET_LITE},
    };
    for (size_t i = 0; i < sizeof names / sizeof *names; i++)
        if (!strcmp(s, names[i].name)) {
            *out = (nn_budget_req_t){.tier = names[i].tier};
            return 0;
        }
    uint64_t bytes;
    if (parse_gb(s, &bytes)) return -1;
    *out = (nn_budget_req_t){.tier = NN_BUDGET_GB, .bytes = bytes};
    return 0;
}

static void set_full(const nn_budget_in_t *in, nn_budget_tier_t tier, nn_budget_t *out) {
    *out = (nn_budget_t){.full = 1, .cache = in->experts, .tier = tier, .share = 1.0};
}

int nn_budget_plan(const nn_budget_in_t *in, const nn_budget_req_t *req, nn_budget_t *out, char *err, size_t errlen) {
    const uint64_t tight = in->avail > in->reserve ? in->avail - in->reserve : 0;
    const uint64_t limit = in->ws < tight ? in->ws : tight;
    const uint64_t fixed = in->dense + in->ctx + in->scratch;
    const uint64_t need_full = fixed + in->embed + in->experts;
    const int full_fits = need_full <= limit;
    const uint64_t room = limit > fixed ? limit - fixed : 0;
    const uint64_t lite = (uint64_t)(0.45 * (double)in->experts);

    uint64_t want = 0;
    switch (req->tier) {
    case NN_BUDGET_FULL:
        if (!full_fits) {
            if (in->ws < need_full) {
                const uint64_t mib = 1ull << 20;
                const uint64_t want_mb = (need_full / mib + NN_WS_HEADROOM_MB + 511) / 512 * 512;
                snprintf(err, errlen,
                         "full keeps every expert resident and needs %.2f GB of GPU memory, but macOS lets the GPU "
                         "use %.2f GB; use auto, balanced or lite, or raise the limit until the next reboot with:\n"
                         "  sudo sysctl iogpu.wired_limit_mb=%llu",
                         (double)need_full / 1e9, (double)in->ws / 1e9, (unsigned long long)want_mb);
            } else
                snprintf(err, errlen,
                         "full keeps every expert resident and needs %.2f GB, but only %.2f GB is free; use auto, "
                         "balanced or lite, or close other apps",
                         (double)need_full / 1e9, (double)limit / 1e9);
            return NN_E_UNSUPPORTED;
        }
        set_full(in, req->tier, out);
        return NN_OK;
    case NN_BUDGET_AUTO:
        if (full_fits) {
            set_full(in, req->tier, out);
            return NN_OK;
        }
        want = room;
        break;
    case NN_BUDGET_BALANCED: want = (uint64_t)(0.65 * (double)in->experts); break;
    case NN_BUDGET_LITE: want = lite; break;
    case NN_BUDGET_GB: want = req->bytes; break;
    }

    if (want >= in->experts && full_fits) {
        set_full(in, req->tier, out);
        return NN_OK;
    }
    if (req->tier != NN_BUDGET_AUTO && want > room) {
        snprintf(err, errlen,
                 "a %.2f GB expert cache needs %.2f GB of GPU memory with the dense weights, one context and the "
                 "prefill scratch, but only %.2f GB is available; lower it or close other apps",
                 (double)want / 1e9, (double)(fixed + want) / 1e9, (double)limit / 1e9);
        return NN_E_UNSUPPORTED;
    }
    if (want > in->experts) want = in->experts;
    if (want < NN_BUDGET_FLOOR) {
        if (in->ws < fixed + NN_BUDGET_FLOOR)
            snprintf(err, errlen,
                     "macOS lets the GPU use %.2f GB on this Mac, less than the %.2f GB the smallest expert cache "
                     "(4.00 GB) needs",
                     (double)in->ws / 1e9, (double)(fixed + NN_BUDGET_FLOOR) / 1e9);
        else
            snprintf(err, errlen,
                     "%.2f GB of memory is free; the smallest expert cache (4.00 GB) needs %.2f GB free and lite "
                     "%.2f GB; close other apps and try again",
                     (double)in->avail / 1e9, (double)(fixed + NN_BUDGET_FLOOR + in->reserve) / 1e9,
                     (double)(fixed + lite + in->reserve) / 1e9);
        return NN_E_UNSUPPORTED;
    }
    *out = (nn_budget_t){
        .full = 0, .cache = want, .tier = req->tier, .share = in->experts ? (double)want / (double)in->experts : 1.0};
    return NN_OK;
}

uint64_t nn_mem_available(void) {
    vm_statistics64_data_t st;
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&st, &n) != KERN_SUCCESS) return 0;
    const uint64_t pages = (uint64_t)st.free_count + st.inactive_count + st.purgeable_count + st.speculative_count;
    return pages * (uint64_t)vm_kernel_page_size;
}
