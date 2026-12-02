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

static uint64_t pool_slots_bytes(uint64_t slots, uint64_t slot_bytes) {
    const uint64_t seg = 256ull << 20;
    if (!slot_bytes || slot_bytes > seg) return UINT64_MAX;
    const uint64_t per = seg / slot_bytes;
    const uint64_t full = slots / per, rem = slots % per;
    if (full > (UINT64_MAX - (rem ? rem * slot_bytes : 0)) / seg) return UINT64_MAX;
    return full * seg + (rem ? rem * slot_bytes : 0);
}

typedef struct {
    uint64_t streamed, floor;
} split_rest_t;

/* the bytes still streamed and the floor of their formats with resident marked, except also skipped */
static split_rest_t
split_rest(const nn_budget_layer_t *layers, int n, const uint8_t *resident, int except, uint64_t E) {
    split_rest_t r = {0, 0};
    uint64_t slot[2] = {0, 0};
    for (int i = 0; i < n; i++) {
        if (resident[i] || i == except || layers[i].fixed) continue;
        if (layers[i].bytes > UINT64_MAX - r.streamed) {
            r.streamed = UINT64_MAX;
        } else r.streamed += layers[i].bytes;
        const int q = layers[i].xfmt;
        if ((q == NN_QFMT_NVFP4 || q == NN_QFMT_MXFP8) && !slot[q]) {
            slot[q] = layers[i].slot_bytes;
            const uint64_t need = pool_slots_bytes(E, layers[i].slot_bytes);
            r.floor = need > UINT64_MAX - r.floor ? UINT64_MAX : r.floor + need;
        }
    }
    return r;
}

void nn_budget_resident_layers(const nn_budget_layer_t *layers,
                               int n,
                               int loop_start,
                               int loop_end,
                               uint64_t E,
                               uint64_t bytes,
                               uint8_t *resident,
                               nn_budget_split_t *out) {
    memset(resident, 0, (size_t)n);
    uint64_t res = 0, fixed = 0;
    for (int l = 0; l < n; l++) {
        if (!layers[l].fixed) continue;
        resident[l] = 1;
        fixed += layers[l].bytes;
    }
    for (int pass = 0; pass < 3; pass++) {
        for (int l = 0; l < n; l++) {
            if (layers[l].fixed) continue;
            const int loop = l >= loop_start && l < loop_end;
            const int q = layers[l].xfmt;
            const int take = pass == 0 ? loop : pass == 1 ? !loop && q == NN_QFMT_NVFP4 : !loop && q == NN_QFMT_MXFP8;
            if (!take) continue;
            if (layers[l].bytes > bytes - res) goto done;
            const uint64_t next = res + layers[l].bytes, pool = bytes - next;
            const split_rest_t rest = split_rest(layers, n, resident, l, E);
            if ((long double)pool < (long double)rest.streamed * NN_STREAM_SHARE || pool < rest.floor) goto done;
            resident[l] = 1;
            res = next;
        }
    }

done:;
    const split_rest_t rest = split_rest(layers, n, resident, -1, E);
    *out = (nn_budget_split_t){.nresident = 0,
                               .resident_bytes = fixed + res,
                               .pool_bytes = rest.streamed ? bytes - res : 0,
                               .streamed_bytes = rest.streamed,
                               .floor_bytes = rest.floor};
    for (int i = 0; i < n; i++) out->nresident += resident[i] != 0;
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

/* the RAM the model may wire before the apps already running run out of memory; wiring past it
 * starves macOS, which can kill the model or restart the Mac */
static uint64_t ram_limit(const nn_budget_in_t *in) {
    const uint64_t taken = in->held + in->apps / 2 + ((uint64_t)NN_APP_RESERVE_MB << 20);
    return in->ram > taken ? in->ram - taken : 0;
}

/* the app memory to close so need fits beside the apps (each byte closed frees half a byte of room),
 * or 0 when need already fits or closing every app would not be enough */
static uint64_t close_apps(const nn_budget_in_t *in, uint64_t need) {
    const uint64_t rl = ram_limit(in);
    if (need <= rl || 2 * (need - rl) > in->apps) return 0;
    return 2 * (need - rl);
}

static uint64_t plan_limit(const nn_budget_in_t *in) {
    const uint64_t g = gpu_limit(in), r = ram_limit(in);
    return g < r ? g : r;
}

static void fill_split(const nn_budget_in_t *in, nn_budget_t *out) {
    out->dense = in->dense;
    out->experts = in->experts;
    out->compact_saving = in->compact_saving;
    out->weight_bytes = in->dense + in->embed + in->experts;
    out->full_bytes = out->weight_bytes + in->ctx + in->scratch;
    out->raise_mb = !out->full && out->full_bytes > gpu_limit(in) && out->full_bytes <= ram_limit(in)
                        ? raise_mb(in, out->full_bytes)
                        : 0;
}

static void set_full(const nn_budget_in_t *in, nn_budget_tier_t tier, nn_budget_t *out) {
    *out = (nn_budget_t){.full = 1, .cache = in->experts, .tier = tier, .share = 1.0};
    fill_split(in, out);
}

int nn_budget_plan(const nn_budget_in_t *in, const nn_budget_req_t *req, nn_budget_t *out, char *err, size_t errlen) {
    const uint64_t limit = plan_limit(in);
    const uint64_t fixed = in->dense + in->ctx + in->scratch;
    const uint64_t cache_fixed = in->dense + in->ctx + in->scratch_cached + in->embed_stage;
    const uint64_t need_full = fixed + in->embed + in->experts;
    const int full_fits = need_full <= limit;
    const uint64_t room = limit > cache_fixed ? limit - cache_fixed : 0;
    const uint64_t rl = ram_limit(in);

    uint64_t want = 0;
    switch (req->tier) {
    case NN_BUDGET_FULL:
        if (!full_fits) {
            const uint64_t mb = need_full <= rl ? raise_mb(in, need_full) : 0;
            const uint64_t close = close_apps(in, need_full);
            if (close)
                snprintf(err, errlen,
                         "full keeps every expert resident and needs %.2f GB, but the apps running now leave %.2f GB "
                         "of this Mac's memory for it; close apps using about %.2f GB%s, or use auto, balanced or "
                         "lite",
                         (double)need_full / 1e9, (double)rl / 1e9, (double)close / 1e9,
                         need_full > gpu_limit(in) ? " and raise the GPU wired limit" : "");
            else if (mb)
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
    if (req->tier != NN_BUDGET_AUTO && want > room && rl < gpu_limit(in) && close_apps(in, cache_fixed + want)) {
        snprintf(err, errlen,
                 "a %.2f GB expert cache needs %.2f GB with the dense weights, one context and the fixed scratch, "
                 "but the apps running now leave %.2f GB of this Mac's memory for it; close apps using about %.2f "
                 "GB, or use auto, which takes the largest cache that fits",
                 (double)want / 1e9, (double)(cache_fixed + want) / 1e9, (double)rl / 1e9,
                 (double)close_apps(in, cache_fixed + want) / 1e9);
        return NN_E_UNSUPPORTED;
    }
    if (req->tier != NN_BUDGET_AUTO && want > room) {
        snprintf(err, errlen,
                 "a %.2f GB expert cache needs %.2f GB of GPU memory with the dense weights, one context and the "
                 "fixed scratch, but %.2f GB is left for it; use auto, which takes the largest cache that fits",
                 (double)want / 1e9, (double)(cache_fixed + want) / 1e9, (double)limit / 1e9);
        return NN_E_UNSUPPORTED;
    }
    if (want < NN_BUDGET_FLOOR && rl < gpu_limit(in) && close_apps(in, cache_fixed + NN_BUDGET_FLOOR)) {
        snprintf(err, errlen,
                 "the apps running now leave %.2f GB of this Mac's memory for the model, less than the %.2f GB the "
                 "smallest expert cache (4.00 GB) needs with the dense weights, one context and the fixed scratch; "
                 "close apps using about %.2f GB",
                 (double)rl / 1e9, (double)(cache_fixed + NN_BUDGET_FLOOR) / 1e9,
                 (double)close_apps(in, cache_fixed + NN_BUDGET_FLOOR) / 1e9);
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
    if (in->xlayers && in->n_xlayers > 0 && in->xE) {
        uint8_t resident[256];
        if (in->n_xlayers <= (int)(sizeof resident / sizeof *resident)) {
            nn_budget_resident_layers(in->xlayers, in->n_xlayers, in->loop_start, in->loop_end, in->xE, want, resident,
                                      &out->x);
            out->xsplit = 1;
        }
    }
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
    } else if (b->xsplit) {
        if (b->tier == NN_BUDGET_GB)
            k = snprintf(out, n, "memory: %.2f GB of experts: %d layers resident, %.2f GB pool, %.2f GB dense",
                         (double)b->cache / 1e9, b->x.nresident, (double)b->x.pool_bytes / 1e9, (double)b->dense / 1e9);
        else
            k = snprintf(out, n, "memory: %s, %.2f GB of experts: %d layers resident, %.2f GB pool, %.2f GB dense",
                         nn_budget_tier_name(b), (double)b->cache / 1e9, b->x.nresident, (double)b->x.pool_bytes / 1e9,
                         (double)b->dense / 1e9);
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
