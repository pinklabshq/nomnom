/* "<base64> <rank>" per line; ranks are the line order in the output arrays. */
static int parse_tiktoken(
    const char *path, const uint8_t *m, size_t size, uint8_t **arena, uint32_t **offsets, uint32_t *n_tokens) {
    uint32_t lines = 0;
    for (size_t i = 0; i < size; i++) lines += m[i] == '\n';
    if (size && m[size - 1] != '\n') lines++;

    uint32_t *len = calloc(lines + 1, sizeof *len);
    uint64_t *at = calloc(lines + 1, sizeof *at);
    uint8_t *raw = malloc(size + 1);
    uint32_t *off = calloc(lines + 1, sizeof *off);
    uint8_t *ar = malloc(size + 1);

    memset(len, 0xFF, (lines + 1) * sizeof *len);
    size_t p = 0, used = 0;
    for (uint32_t ln = 1; p < size; ln++) {
        size_t e = p;
        while (e < size && m[e] != '\n') e++;
        size_t sp = p;
        while (sp < e && m[sp] != ' ') sp++;
        const size_t nl = e - sp - (sp < e);
        char num[16];
        memcpy(num, m + sp + 1, nl);
        num[nl] = 0;
        char *end;
        const unsigned long rank = strtoul(num, &end, 10);
        const long k = b64_decode(m + p, sp - p, raw + used);
        len[rank] = (uint32_t)k;
        at[rank] = used;
        used += (size_t)k;
        p = e + 1;
    }

    uint32_t pos = 0;
    for (uint32_t r = 0; r < lines; r++) {
        off[r] = pos;
        memcpy(ar + pos, raw + at[r], len[r]);
        pos += len[r];
    }
    off[lines] = pos;
    *arena = ar;
    *offsets = off;
    *n_tokens = lines;
    return 0;
}
