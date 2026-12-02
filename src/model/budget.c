/* budget - the expert-cache decision and its request parser. */
#include "model/budget.h"

#include <stdio.h>
#include <string.h>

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

/* the wired limit that fits need, or 0 when it would leave the system less than NN_OS_RESERVE_MB */
static uint64_t raise_mb(const nn_budget_in_t *in, uint64_t need) {
    const uint64_t mib = 1ull << 20;
    const uint64_t want = ((need + in->gpu_used) / mib + NN_WS_HEADROOM_MB + 511) / 512 * 512;
    return want + NN_OS_RESERVE_MB <= in->ram / mib ? want : 0;
}

/* the working set left for the model beside other GPU users and the margin */
static uint64_t gpu_limit(const nn_budget_in_t *in) {
    const uint64_t taken = in->gpu_used + ((uint64_t)NN_WS_HEADROOM_MB << 20);
    return in->ws > taken ? in->ws - taken : 0;
}

static void fill_split(const nn_budget_in_t *in, nn_budget_t *out) {
    out->dense = in->dense;
    out->weight_bytes = in->dense + in->embed + in->experts;
    out->full_bytes = out->weight_bytes + in->ctx + in->scratch;
    out->raise_mb = !out->full && out->full_bytes > gpu_limit(in) ? raise_mb(in, out->full_bytes) : 0;
}

static void set_full(const nn_budget_in_t *in, nn_budget_tier_t tier, nn_budget_t *out) {
    *out = (nn_budget_t){.full = 1, .cache = in->experts, .tier = tier, .share = 1.0};
    fill_split(in, out);
}

int nn_budget_plan(const nn_budget_in_t *in, const nn_budget_req_t *req, nn_budget_t *out, char *err, size_t errlen) {
    const uint64_t limit = gpu_limit(in);
    const uint64_t fixed = in->dense + in->ctx + in->scratch;
    const uint64_t cache_fixed = fixed + in->embed_stage;
    const uint64_t need_full = fixed + in->embed + in->experts;
    const int full_fits = need_full <= limit;
    const uint64_t room = limit > cache_fixed ? limit - cache_fixed : 0;

    uint64_t want = 0;
    switch (req->tier) {
    case NN_BUDGET_FULL:
        if (!full_fits) {
            const uint64_t mb = raise_mb(in, need_full);
            if (mb)
                snprintf(err, errlen,
                         "full keeps every expert resident and needs %.2f GB of GPU memory, but %.2f GB is left "
                         "for it; use auto, balanced or lite, or raise the limit until the next reboot with:\n"
                         "  sudo sysctl iogpu.wired_limit_mb=%llu",
                         (double)need_full / 1e9, (double)limit / 1e9, (unsigned long long)mb);
            else
                snprintf(err, errlen,
                         "full keeps every expert resident and needs %.2f GB of GPU memory, more than this %.0f GB "
                         "Mac can give the GPU%s; use auto, balanced or lite",
                         (double)need_full / 1e9, (double)in->ram / (1ull << 30),
                         in->gpu_used ? " beside what other apps hold there" : "");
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
    case NN_BUDGET_LITE: want = (uint64_t)(0.45 * (double)in->experts); break;
    case NN_BUDGET_GB: want = req->bytes; break;
    }

    if (want >= in->experts && full_fits) {
        set_full(in, req->tier, out);
        return NN_OK;
    }
    if (want < NN_BUDGET_FLOOR && req->tier == NN_BUDGET_GB) {
        snprintf(err, errlen,
                 "a %.2f GB expert cache is below the 4.00 GB minimum, which keeps SSD reads per token in "
                 "bounds; ask for 4 or more",
                 (double)want / 1e9);
        return NN_E_UNSUPPORTED;
    }
    if (req->tier != NN_BUDGET_AUTO && want > room) {
        snprintf(err, errlen,
                 "a %.2f GB expert cache needs %.2f GB of GPU memory with the dense weights, one context and the "
                 "fixed scratch, but %.2f GB is left for it; use auto, which takes the largest cache that fits",
                 (double)want / 1e9, (double)(cache_fixed + want) / 1e9, (double)limit / 1e9);
        return NN_E_UNSUPPORTED;
    }
    if (want < NN_BUDGET_FLOOR) {
        snprintf(err, errlen,
                 "%.2f GB of GPU memory is left for the model on this Mac, less than the %.2f GB the smallest "
                 "expert cache (4.00 GB) needs with the dense weights, one context and the fixed scratch",
                 (double)limit / 1e9, (double)(cache_fixed + NN_BUDGET_FLOOR) / 1e9);
        return NN_E_UNSUPPORTED;
    }
    *out = (nn_budget_t){
        .full = 0, .cache = want, .tier = req->tier, .share = in->experts ? (double)want / (double)in->experts : 1.0};
    fill_split(in, out);
    return NN_OK;
}

const char *nn_budget_tier_name(const nn_budget_t *b) {
    if (b->full) return "full";
    switch (b->tier) {
    case NN_BUDGET_AUTO: return "auto";
    case NN_BUDGET_FULL: return "full";
    case NN_BUDGET_BALANCED: return "balanced";
    case NN_BUDGET_LITE: return "lite";
    case NN_BUDGET_GB: break;
    }
    return "custom";
}

int nn_budget_describe(const nn_budget_t *b, char *out, size_t n) {
    if (!b || !out || !n) return -1;
    int k;
    if (b->full) {
        k = snprintf(out, n, "memory: full, all experts resident (%.2f GB)", (double)b->weight_bytes / 1e9);
    } else if (b->tier == NN_BUDGET_GB) {
        k = snprintf(out, n, "memory: %.2f GB expert cache (%.0f%% of experts), %.2f GB dense", (double)b->cache / 1e9,
                     b->share * 100.0, (double)b->dense / 1e9);
    } else {
        k = snprintf(out, n, "memory: %s, %.2f GB expert cache (%.0f%% of experts), %.2f GB dense",
                     nn_budget_tier_name(b), (double)b->cache / 1e9, b->share * 100.0, (double)b->dense / 1e9);
    }
    if (k < 0 || (size_t)k >= n) {
        if (n) out[0] = 0;
        return -1;
    }
    if (!b->raise_mb) return 0;
    const int r = snprintf(out + k, n - (size_t)k,
                           "\na raised GPU limit runs every expert resident: sudo sysctl iogpu.wired_limit_mb=%llu",
                           (unsigned long long)b->raise_mb);
    if (r < 0 || (size_t)r >= n - (size_t)k) {
        out[0] = 0;
        return -1;
    }
    return 0;
}
