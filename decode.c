/*
 * decode.c — Sentinel's malware decoder (included by main.c).
 *
 *   ./sentinel --decode [FILE]      (stdin if no file)
 *
 * Peels obfuscation layers off a script or blob — base64 (incl. PowerShell's
 * UTF-16LE -EncodedCommand), gzip / zlib / raw deflate, hex, \xNN escapes,
 * %NN URL encoding, char-code lists (fromCharCode, [char]NN, chr(NN)),
 * reversed strings and single-byte XOR — then lists indicators (URLs, IPs,
 * domains, hashes, registry keys, paths) and the behaviours it sees, each
 * mapped to a MITRE ATT&CK technique with a mitigation. Nothing is executed.
 */

typedef struct { unsigned char *p; size_t n, cap; } DBuf;
static int db_put(DBuf *b, int c) {
    if (b->n + 1 >= b->cap) {
        size_t nc = b->cap ? b->cap * 2 : 4096;
        if (nc > (64u << 20)) return 0;              /* 64 MB output cap (zip bombs) */
        unsigned char *q = realloc(b->p, nc);
        if (!q) return 0;
        b->p = q; b->cap = nc;
    }
    b->p[b->n++] = (unsigned char)c; b->p[b->n] = 0;
    return 1;
}

/* ---------------- inflate (RFC 1951), after Mark Adler's puff.c ---------------- */
typedef struct { const unsigned char *in; size_t inlen, incnt; int bitbuf, bitcnt, err; DBuf *out; } Inf;
typedef struct { short count[16]; short symbol[320]; } Huff;

static int inf_bits(Inf *s, int need) {
    long val = s->bitbuf;
    while (s->bitcnt < need) {
        if (s->incnt >= s->inlen) { s->err = 1; return 0; }
        val |= (long)s->in[s->incnt++] << s->bitcnt;
        s->bitcnt += 8;
    }
    s->bitbuf = (int)(val >> need); s->bitcnt -= need;
    return (int)(val & ((1L << need) - 1));
}
static int inf_decode(Inf *s, const Huff *h) {
    int code = 0, first = 0, index = 0;
    for (int len = 1; len <= 15; len++) {
        code |= inf_bits(s, 1);
        if (s->err) return -1;
        int count = h->count[len];
        if (code - count < first) return h->symbol[index + (code - first)];
        index += count; first += count; first <<= 1; code <<= 1;
    }
    s->err = 1; return -1;
}
static int inf_construct(Huff *h, const short *length, int n) {
    short offs[16];
    memset(h->count, 0, sizeof h->count);
    for (int s = 0; s < n; s++) h->count[length[s]]++;
    if (h->count[0] == n) return 0;
    int left = 1;
    for (int len = 1; len <= 15; len++) { left <<= 1; left -= h->count[len]; if (left < 0) return left; }
    offs[1] = 0;
    for (int len = 1; len < 15; len++) offs[len + 1] = offs[len] + h->count[len];
    for (int s = 0; s < n; s++) if (length[s]) h->symbol[offs[length[s]]++] = (short)s;
    return left;
}
static int inf_codes(Inf *s, const Huff *lc, const Huff *dc) {
    static const short lbase[29] = {3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258};
    static const short lext[29] = {0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0};
    static const short dbase[30] = {1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577};
    static const short dext[30] = {0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13};
    for (;;) {
        int sym = inf_decode(s, lc);
        if (sym < 0 || s->err) return -1;
        if (sym < 256) { if (!db_put(s->out, sym)) return -1; continue; }
        if (sym == 256) return 0;
        sym -= 257;
        if (sym >= 29) return -1;
        int len = lbase[sym] + inf_bits(s, lext[sym]);
        int ds = inf_decode(s, dc);
        if (ds < 0 || ds >= 30 || s->err) return -1;
        size_t dist = (size_t)(dbase[ds] + inf_bits(s, dext[ds]));
        if (s->err || dist > s->out->n) return -1;
        while (len--) if (!db_put(s->out, s->out->p[s->out->n - dist])) return -1;
    }
}
static int inflate_raw(const unsigned char *in, size_t n, DBuf *out) {
    Inf s = { in, n, 0, 0, 0, 0, out };
    int last;
    do {
        last = inf_bits(&s, 1);
        int type = inf_bits(&s, 2);
        if (s.err) return 0;
        if (type == 0) {                                   /* stored */
            s.bitbuf = 0; s.bitcnt = 0;
            if (s.incnt + 4 > s.inlen) return 0;
            unsigned len = s.in[s.incnt] | (s.in[s.incnt + 1] << 8);
            unsigned nlen = s.in[s.incnt + 2] | (s.in[s.incnt + 3] << 8);
            s.incnt += 4;
            if (len != (~nlen & 0xffff) || s.incnt + len > s.inlen) return 0;
            while (len--) if (!db_put(out, s.in[s.incnt++])) return 0;
        } else if (type == 1) {                            /* fixed Huffman */
            static Huff lc, dc; static int built = 0;
            if (!built) {
                short l[288];
                int i = 0;
                for (; i < 144; i++) l[i] = 8;
                for (; i < 256; i++) l[i] = 9;
                for (; i < 280; i++) l[i] = 7;
                for (; i < 288; i++) l[i] = 8;
                inf_construct(&lc, l, 288);
                for (i = 0; i < 30; i++) l[i] = 5;
                inf_construct(&dc, l, 30);
                built = 1;
            }
            if (inf_codes(&s, &lc, &dc)) return 0;
        } else if (type == 2) {                            /* dynamic Huffman */
            static const short order[19] = {16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};
            short lengths[320];
            Huff lc, dc;
            int nlen = inf_bits(&s, 5) + 257, ndist = inf_bits(&s, 5) + 1, ncode = inf_bits(&s, 4) + 4;
            if (s.err || nlen > 286 || ndist > 30) return 0;
            int idx;
            for (idx = 0; idx < ncode; idx++) lengths[order[idx]] = (short)inf_bits(&s, 3);
            for (; idx < 19; idx++) lengths[order[idx]] = 0;
            if (s.err || inf_construct(&lc, lengths, 19) != 0) return 0;
            idx = 0;
            while (idx < nlen + ndist) {
                int sym = inf_decode(&s, &lc), len = 0, rep;
                if (sym < 0 || s.err) return 0;
                if (sym < 16) { lengths[idx++] = (short)sym; continue; }
                if (sym == 16) { if (idx == 0) return 0; len = lengths[idx - 1]; rep = 3 + inf_bits(&s, 2); }
                else if (sym == 17) rep = 3 + inf_bits(&s, 3);
                else rep = 11 + inf_bits(&s, 7);
                if (s.err || idx + rep > nlen + ndist) return 0;
                while (rep--) lengths[idx++] = (short)len;
            }
            if (lengths[256] == 0) return 0;
            int e = inf_construct(&lc, lengths, nlen);
            if (e < 0 || (e > 0 && nlen - lc.count[0] != 1)) return 0;
            e = inf_construct(&dc, lengths + nlen, ndist);
            if (e < 0 || (e > 0 && ndist - dc.count[0] != 1)) return 0;
            if (inf_codes(&s, &lc, &dc)) return 0;
        } else return 0;
    } while (!last);
    return out->n > 0;
}
/* gzip (1f 8b) or zlib (78 xx) wrapper around deflate */
static int inflate_any(const unsigned char *p, size_t n, DBuf *out, const char **kind) {
    if (n > 18 && p[0] == 0x1f && p[1] == 0x8b && p[2] == 8) {
        int flg = p[3]; size_t i = 10;
        if (flg & 4) { if (i + 2 > n) return 0; i += 2 + (p[i] | (p[i + 1] << 8)); }
        if (flg & 8) { while (i < n && p[i]) i++; i++; }
        if (flg & 16) { while (i < n && p[i]) i++; i++; }
        if (flg & 2) i += 2;
        if (i >= n) return 0;
        *kind = "gzip";
        return inflate_raw(p + i, n - i, out);
    }
    if (n > 6 && (p[0] & 0x0f) == 8 && ((p[0] << 8) | p[1]) % 31 == 0) {
        *kind = "zlib";
        if (inflate_raw(p + 2, n - 2, out)) return 1;
        out->n = 0;
    }
    *kind = "deflate";
    return inflate_raw(p, n, out);
}

/* ---------------- SHA-256 (for binary payload hashes) ---------------- */
static void sha256_hex(const unsigned char *msg, size_t len, char hex[65]) {
    static const unsigned k[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,
        0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,
        0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,
        0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,0x19a4c116,0x1e376c08,
        0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,
        0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    unsigned h[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    size_t total = ((len + 9 + 63) / 64) * 64;
    for (size_t off = 0; off < total; off += 64) {
        unsigned char blk[64]; unsigned w[64];
        for (int i = 0; i < 64; i++) {
            size_t j = off + (size_t)i;
            if (j < len) blk[i] = msg[j];
            else if (j == len) blk[i] = 0x80;
            else if (j >= total - 8) blk[i] = (unsigned char)(((unsigned long long)len * 8) >> (8 * (total - 1 - j)));
            else blk[i] = 0;
        }
        for (int i = 0; i < 16; i++) w[i] = (unsigned)blk[4*i] << 24 | (unsigned)blk[4*i+1] << 16 | (unsigned)blk[4*i+2] << 8 | blk[4*i+3];
#define ROR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
        for (int i = 16; i < 64; i++) {
            unsigned s0 = ROR(w[i-15], 7) ^ ROR(w[i-15], 18) ^ (w[i-15] >> 3);
            unsigned s1 = ROR(w[i-2], 17) ^ ROR(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        unsigned a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
        for (int i = 0; i < 64; i++) {
            unsigned t1 = hh + (ROR(e,6) ^ ROR(e,11) ^ ROR(e,25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
            unsigned t2 = (ROR(a,2) ^ ROR(a,13) ^ ROR(a,22)) + ((a & b) ^ (a & c) ^ (b & c));
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
#undef ROR
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }
    for (int i = 0; i < 8; i++) sprintf(hex + 8 * i, "%08x", h[i]);
}

/* ---------------- small decoders ---------------- */
static int b64v(int c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}
static int b64_decode(const char *s, size_t n, DBuf *out) {
    unsigned acc = 0; int bits = 0;
    for (size_t i = 0; i < n; i++) {
        int c = (unsigned char)s[i];
        if (c == '=' ) break;
        if (isspace(c) || c == '"' || c == '\'') continue;
        int v = b64v(c);
        if (v < 0) return 0;
        acc = (acc << 6) | (unsigned)v; bits += 6;
        if (bits >= 8) { bits -= 8; if (!db_put(out, (acc >> bits) & 0xff)) return 0; }
    }
    return out->n > 0;
}
static int hexv(int c) { return isdigit(c) ? c - '0' : (c >= 'a' && c <= 'f') ? c - 'a' + 10 : (c >= 'A' && c <= 'F') ? c - 'A' + 10 : -1; }

static double printable_ratio(const unsigned char *p, size_t n) {
    if (!n) return 0;
    size_t ok = 0;
    for (size_t i = 0; i < n; i++)
        if (p[i] == 9 || p[i] == 10 || p[i] == 13 || (p[i] >= 32 && p[i] < 127) || p[i] >= 0xc2) ok++;
    return (double)ok / (double)n;
}
/* UTF-16LE text (PowerShell -EncodedCommand) -> bytes */
static int utf16_collapse(DBuf *b) {
    if (b->n < 4) return 0;
    size_t z = 0;
    for (size_t i = 1; i < b->n; i += 2) if (b->p[i] == 0) z++;
    if (z * 10 < (b->n / 2) * 8) return 0;
    size_t j = 0;
    for (size_t i = 0; i < b->n; i += 2) if (b->p[i]) b->p[j++] = b->p[i];
    b->n = j; b->p[j] = 0;
    return 1;
}
static int has_marker(const unsigned char *p, size_t n) {
    static const char *mk[] = { "http", "powershell", "cmd", "/bin/", "function", "var ", "import ", "exec", "eval",
                                "This program", "<script", "Invoke", "$", "echo", NULL };
    for (int i = 0; mk[i]; i++) {
        size_t l = strlen(mk[i]);
        for (size_t j = 0; j + l <= n; j++) if (strncasecmp((const char *)p + j, mk[i], l) == 0) return 1;
    }
    return 0;
}

/* ---------------- layer peeling ---------------- */
typedef struct { char how[96]; DBuf data; int binary; } Layer;
#define MAX_LAYERS 8

/* Finish a decoded blob: unwrap UTF-16, compression and XOR. Writes a note to how. */
static void finish_blob(DBuf *b, const char *ctx, char *how, size_t hsz, int *binary) {
    if (utf16_collapse(b)) strncat(how, " (UTF-16LE)", hsz - strlen(how) - 1);
    *binary = printable_ratio(b->p, b->n) < 0.85;
    if (!*binary) {
        if (has_marker(b->p, b->n)) return;
        /* printable but meaningless: XOR of text with a key >= 0x20 stays printable.
         * Take the key whose output has the most letters, digits and spaces. */
        int best = 0; size_t bests = 0;
        for (int key = 1; key < 256; key++) {
            size_t ok = 0, sc = 0;
            for (size_t i = 0; i < b->n; i++) {
                int c = b->p[i] ^ key;
                if (c == 9 || c == 10 || c == 13 || (c >= 32 && c < 127)) ok++;
                if (isalnum(c) || c == ' ') sc++;
            }
            if (ok * 100 < b->n * 97 || sc <= bests) continue;
            DBuf t = {0};
            for (size_t i = 0; i < b->n && i < 65536; i++) db_put(&t, b->p[i] ^ key);
            if (has_marker(t.p, t.n)) { bests = sc; best = key; }
            free(t.p);
        }
        size_t own = 0;
        for (size_t i = 0; i < b->n; i++) if (isalnum(b->p[i]) || b->p[i] == ' ') own++;
        if (best && bests > own) {
            DBuf t = {0};
            for (size_t i = 0; i < b->n; i++) db_put(&t, b->p[i] ^ best);
            if (has_marker(t.p, t.n)) {
                char sx[40]; snprintf(sx, sizeof sx, " + XOR key 0x%02x", best); strncat(how, sx, hsz - strlen(how) - 1);
                free(b->p); *b = t; return;
            }
            free(t.p);
        }
        return;
    }
    DBuf z = {0}; const char *kind = "";
    int want_raw = ctx && (strcasestr(ctx, "deflatestream") || strcasestr(ctx, "gzipstream") || strcasestr(ctx, "zlib") ||
                           strcasestr(ctx, "inflate") || strcasestr(ctx, "gunzip"));
    if ((b->n > 2 && ((b->p[0] == 0x1f && b->p[1] == 0x8b) || (b->p[0] == 0x78))) || want_raw) {
        if (inflate_any(b->p, b->n, &z, &kind) && printable_ratio(z.p, z.n) >= 0.85) {
            char t[32]; snprintf(t, sizeof t, " + %s", kind); strncat(how, t, hsz - strlen(how) - 1);
            free(b->p); *b = z; utf16_collapse(b); *binary = 0; return;
        }
    }
    free(z.p);
    if (b->n >= 2 && b->p[0] == 'M' && b->p[1] == 'Z') { strncat(how, " -> Windows executable (PE)", hsz - strlen(how) - 1); return; }
    if (b->n >= 4 && !memcmp(b->p, "\x7f" "ELF", 4)) { strncat(how, " -> Linux executable (ELF)", hsz - strlen(how) - 1); return; }
    /* single-byte XOR: keep the key whose output reads as text */
    int best = -1; double bestr = 0;
    for (int key = 1; key < 256; key++) {
        size_t ok = 0, lim = b->n < 4096 ? b->n : 4096;
        for (size_t i = 0; i < lim; i++) { int c = b->p[i] ^ key; if (c == 9 || c == 10 || c == 13 || (c >= 32 && c < 127)) ok++; }
        double r = (double)ok / (double)lim;
        if (r > bestr) { bestr = r; best = key; }
    }
    if (best > 0 && bestr >= 0.95) {
        DBuf t = {0};
        for (size_t i = 0; i < b->n; i++) db_put(&t, b->p[i] ^ best);
        if (has_marker(t.p, t.n)) {
            char s[40]; snprintf(s, sizeof s, " + XOR key 0x%02x", best); strncat(how, s, hsz - strlen(how) - 1);
            free(b->p); *b = t; *binary = 0; return;
        }
        free(t.p);
    }
}

/* Find the best encoded candidate in text t and decode it into L. Returns 1 if a layer was peeled. */
static int peel(const char *t, size_t n, Layer *L) {
    memset(L, 0, sizeof *L);
    /* 1. base64: longest run of base64 characters (>= 24 with a cue, >= 40 without) */
    size_t bs = 0, bl = 0;
    for (size_t i = 0; i < n; ) {
        if (b64v((unsigned char)t[i]) >= 0 || t[i] == '=') {
            size_t j = i;
            while (j < n && (b64v((unsigned char)t[j]) >= 0 || t[j] == '=')) j++;
            if (j - i > bl) { bs = i; bl = j - i; }
            i = j;
        } else i++;
    }
    int cue = strcasestr(t, "base64") || strcasestr(t, "-enc") || strcasestr(t, "-e ") || strcasestr(t, "atob") || strcasestr(t, "b64");
    if (bl >= (size_t)(cue ? 20 : 40)) {
        int alpha = 0, digit = 0;
        for (size_t i = bs; i < bs + bl; i++) { if (isalpha((unsigned char)t[i])) alpha = 1; if (isdigit((unsigned char)t[i])) digit = 1; }
        DBuf b = {0};
        if (alpha && (digit || bl > 60) && b64_decode(t + bs, bl, &b) && b.n >= 8) {
            snprintf(L->how, sizeof L->how, "base64");
            finish_blob(&b, t, L->how, sizeof L->how, &L->binary);
            if (!L->binary || strstr(L->how, "executable") || bl >= 100 || (cue && bl >= 40)) { L->data = b; return 1; }
        }
        free(b.p);
    }
    /* 2. hex: \xNN escapes, 0xNN lists, or a long bare hex run */
    {
        DBuf b = {0}; size_t cnt = 0;
        for (size_t i = 0; i + 3 < n; i++)
            if ((t[i] == '\\' && t[i+1] == 'x') || (t[i] == '0' && t[i+1] == 'x' && (i == 0 || !isalnum((unsigned char)t[i-1])))) {
                int h1 = hexv((unsigned char)t[i+2]), h2 = hexv((unsigned char)t[i+3]);
                if (h1 >= 0 && h2 >= 0 && (i + 4 >= n || hexv((unsigned char)t[i+4]) < 0)) { db_put(&b, h1 * 16 + h2); cnt++; i += 3; }
            }
        if (cnt >= 8) {
            snprintf(L->how, sizeof L->how, "hex escapes");
            finish_blob(&b, t, L->how, sizeof L->how, &L->binary);
            L->data = b; return 1;
        }
        free(b.p);
        size_t hs = 0, hl = 0;
        for (size_t i = 0; i < n; ) {
            if (hexv((unsigned char)t[i]) >= 0) { size_t j = i; while (j < n && hexv((unsigned char)t[j]) >= 0) j++; if (j - i > hl) { hs = i; hl = j - i; } i = j; }
            else i++;
        }
        if (hl >= 32 && hl % 2 == 0 && hl != 40 && hl != 64 && hl != 128) {   /* not a bare hash */
            DBuf h = {0};
            for (size_t i = hs; i + 1 < hs + hl; i += 2) db_put(&h, hexv((unsigned char)t[i]) * 16 + hexv((unsigned char)t[i+1]));
            snprintf(L->how, sizeof L->how, "hex");
            finish_blob(&h, t, L->how, sizeof L->how, &L->binary);
            if (!L->binary || strstr(L->how, "executable")) { L->data = h; return 1; }
            free(h.p);
        }
    }
    /* 3. char codes: fromCharCode(72,101,...), [char]72, chr(72), or a list after "-join" */
    if (strcasestr(t, "fromcharcode") || strcasestr(t, "[char]") || strcasestr(t, "chr(") || strcasestr(t, "-join")) {
        DBuf b = {0}; size_t cnt = 0;
        for (size_t i = 0; i < n; i++) {
            if (isdigit((unsigned char)t[i]) && (i == 0 || !isalnum((unsigned char)t[i-1]))) {
                long v = strtol(t + i, NULL, 10);
                size_t j = i; while (j < n && isdigit((unsigned char)t[j])) j++;
                if (v >= 9 && v < 127 && (j >= n || !isalpha((unsigned char)t[j]))) { db_put(&b, (int)v); cnt++; }
                i = j;
            }
        }
        if (cnt >= 6 && printable_ratio(b.p, b.n) > 0.95) {
            snprintf(L->how, sizeof L->how, "character codes"); L->data = b; return 1;
        }
        free(b.p);
    }
    /* 4. %NN URL encoding */
    {
        size_t cnt = 0;
        for (size_t i = 0; i + 2 < n; i++) if (t[i] == '%' && hexv((unsigned char)t[i+1]) >= 0 && hexv((unsigned char)t[i+2]) >= 0) cnt++;
        if (cnt >= 6) {
            DBuf b = {0};
            for (size_t i = 0; i < n; i++)
                if (t[i] == '%' && i + 2 < n && hexv((unsigned char)t[i+1]) >= 0 && hexv((unsigned char)t[i+2]) >= 0) {
                    db_put(&b, hexv((unsigned char)t[i+1]) * 16 + hexv((unsigned char)t[i+2])); i += 2;
                } else db_put(&b, (unsigned char)t[i]);
            snprintf(L->how, sizeof L->how, "URL encoding"); L->data = b; return 1;
        }
    }
    /* 5. reversed text ("ptth", ")(gnirtSdaolnwoD") */
    if (strstr(t, "ptth") || strcasestr(t, "gnirtsdaolnwod") || strcasestr(t, "llehsrewop") || strcasestr(t, "xei")) {
        if (strstr(t, "ptth") || strcasestr(t, "gnirtsdaolnwod") || strcasestr(t, "llehsrewop")) {
            DBuf b = {0};
            for (size_t i = n; i > 0; i--) db_put(&b, (unsigned char)t[i - 1]);
            snprintf(L->how, sizeof L->how, "reversed string"); L->data = b; return 1;
        }
    }
    return 0;
}

/* ---------------- indicators ---------------- */
typedef struct { char v[12][200]; int n; } IocList;
static void ioc_add(IocList *l, const char *s, size_t len) {
    if (len == 0 || len >= sizeof l->v[0] || l->n >= 12) return;
    for (int i = 0; i < l->n; i++) if (strlen(l->v[i]) == len && !strncasecmp(l->v[i], s, len)) return;
    memcpy(l->v[l->n], s, len); l->v[l->n][len] = 0; l->n++;
}
static int url_end(int c) { return !c || isspace(c) || strchr("\"'<>()`;,|{}[]^", c) != NULL; }
static int is_tld(const char *s, size_t n) {
    static const char *tl[] = { "com","net","org","ru","cn","xyz","top","info","io","biz","su","onion","tk","pw","cc","club",
        "online","site","me","co","uk","de","br","in","fr","nl","ir","kp","us","eu","live","shop","icu","link","work","click", NULL };
    for (int i = 0; tl[i]; i++) if (strlen(tl[i]) == n && !strncasecmp(tl[i], s, n)) return 1;
    return 0;
}
typedef struct { IocList url, dom, ip, hash, reg, path, mail; } Iocs;
static void extract_iocs(const char *t0, Iocs *o) {
    /* refang hxxp / [.] first */
    size_t n0 = strlen(t0);
    char *t = malloc(n0 + 1); if (!t) return;
    size_t k = 0;
    for (size_t i = 0; i < n0; i++) {
        if (!strncasecmp(t0 + i, "hxxp", 4)) { memcpy(t + k, "http", 4); k += 4; i += 3; continue; }
        if (!strncmp(t0 + i, "[.]", 3)) { t[k++] = '.'; i += 2; continue; }
        t[k++] = t0[i];
    }
    t[k] = 0;
    size_t n = k;
    for (size_t i = 0; i < n; i++) {
        if ((!strncasecmp(t + i, "http://", 7) || !strncasecmp(t + i, "https://", 8) || !strncasecmp(t + i, "ftp://", 6))) {
            size_t j = i; while (j < n && !url_end((unsigned char)t[j])) j++;
            ioc_add(&o->url, t + i, j - i);
            const char *h = strstr(t + i, "://") + 3; size_t hl = 0;
            while (h + hl < t + j && h[hl] != '/' && h[hl] != ':' && h[hl] != '?') hl++;
            if (hl && !isdigit((unsigned char)h[hl - 1])) ioc_add(&o->dom, h, hl);
            else if (hl) ioc_add(&o->ip, h, hl);
            i = j; continue;
        }
        /* IPv4 */
        if (isdigit((unsigned char)t[i]) && (i == 0 || (!isalnum((unsigned char)t[i-1]) && t[i-1] != '.'))) {
            int oct[4], m = 0; size_t j = i;
            while (m < 4) {
                if (!isdigit((unsigned char)t[j])) break;
                long v = 0; size_t d = 0;
                while (isdigit((unsigned char)t[j]) && d < 4) { v = v * 10 + (t[j] - '0'); j++; d++; }
                if (d > 3 || v > 255) break;
                oct[m++] = (int)v;
                if (m < 4) { if (t[j] != '.') break; j++; }
            }
            if (m == 4 && !isalnum((unsigned char)t[j]) && t[j] != '.' && !(oct[0] == 0)) { ioc_add(&o->ip, t + i, j - i); i = j; continue; }
        }
        /* hashes: bare hex of 32 / 40 / 64 */
        if (hexv((unsigned char)t[i]) >= 0 && (i == 0 || !isalnum((unsigned char)t[i-1]))) {
            size_t j = i; int letters = 0, digits = 0;
            while (j < n && hexv((unsigned char)t[j]) >= 0) { if (isdigit((unsigned char)t[j])) digits = 1; else letters = 1; j++; }
            if ((j - i == 32 || j - i == 40 || j - i == 64) && letters && digits && !isalnum((unsigned char)t[j])) { ioc_add(&o->hash, t + i, j - i); i = j; continue; }
        }
        /* registry keys */
        if (!strncasecmp(t + i, "HKLM\\", 5) || !strncasecmp(t + i, "HKCU\\", 5) || !strncasecmp(t + i, "HKEY_", 5) ||
            !strncasecmp(t + i, "HKLM:\\", 6) || !strncasecmp(t + i, "HKCU:\\", 6)) {
            size_t j = i; while (j < n && t[j] != '"' && t[j] != '\'' && t[j] != '\n' && !(t[j] == ' ' && t[j+1] == '/')) j++;
            while (j > i && t[j-1] == ' ') j--;
            ioc_add(&o->reg, t + i, j - i); i = j; continue;
        }
        /* file paths */
        if ((isalpha((unsigned char)t[i]) && t[i+1] == ':' && t[i+2] == '\\' && (i == 0 || !isalnum((unsigned char)t[i-1]))) ||
            !strncasecmp(t + i, "%appdata%", 9) || !strncasecmp(t + i, "%temp%", 6) || !strncasecmp(t + i, "$env:", 5) ||
            !strncmp(t + i, "/tmp/", 5) || !strncmp(t + i, "/dev/shm/", 9) || !strncmp(t + i, "/var/tmp/", 9) || !strncmp(t + i, "/etc/cron", 9)) {
            size_t j = i; while (j < n && !url_end((unsigned char)t[j]) && t[j] != '&') j++;
            if (j - i > 4) ioc_add(&o->path, t + i, j - i);
            i = j; continue;
        }
        /* email and bare domains: word chars with dots, ending in a known TLD */
        if (isalnum((unsigned char)t[i]) && (i == 0 || (!isalnum((unsigned char)t[i-1]) && t[i-1] != '.' && t[i-1] != '-' && t[i-1] != '/' && t[i-1] != '\\'))) {
            size_t j = i, at = 0; int dots = 0;
            while (j < n && (isalnum((unsigned char)t[j]) || t[j] == '.' || t[j] == '-' || t[j] == '@' || t[j] == '_')) {
                if (t[j] == '@') at = j;
                if (t[j] == '.') dots++;
                j++;
            }
            while (j > i && t[j-1] == '.') { j--; dots--; }
            size_t ls = j; while (ls > i && t[ls-1] != '.') ls--;
            if (dots >= 1 && ls > i && is_tld(t + ls, j - ls) && !isalnum((unsigned char)t[j]) && t[j] != '(') {
                if (at && at > i) ioc_add(&o->mail, t + i, j - i);
                else if (!at) ioc_add(&o->dom, t + i, j - i);
            }
            i = j > i ? j - 1 : i;
        }
    }
    free(t);
}

/* ---------------- behaviours (MITRE ATT&CK) ---------------- */
typedef struct { const char *pat; int word; const char *id, *name, *what, *fix; } Beh;
static const Beh BEH[] = {
    {"invoke-expression",0,"T1059.001","PowerShell","runs a string as PowerShell code (Invoke-Expression)","Use PowerShell Constrained Language Mode and turn on script block logging (event 4104); block PowerShell for users who don't need it (AppLocker/WDAC)."},
    {"iex",1,"T1059.001","PowerShell","runs a string as PowerShell code (IEX)","Use PowerShell Constrained Language Mode and turn on script block logging (event 4104); block PowerShell for users who don't need it (AppLocker/WDAC)."},
    {"-encodedcommand",0,"T1027","Obfuscated Files or Information","hides its command line with base64 (-EncodedCommand)","Alert on powershell -enc / -EncodedCommand and keep AMSI-aware antivirus on so decoded scripts are scanned."},
    {"-enc",1,"T1027","Obfuscated Files or Information","hides its command line with base64 (-enc)","Alert on powershell -enc / -EncodedCommand and keep AMSI-aware antivirus on so decoded scripts are scanned."},
    {"hidden",1,"T1564.003","Hidden Window","runs in a hidden window","Alert on PowerShell started with -WindowStyle Hidden from Office, browsers or script hosts."},
    {"downloadstring",0,"T1105","Ingress Tool Transfer","downloads a script from the internet","Block the listed URLs, domains and IPs at the firewall, proxy and DNS; alert when script hosts make web requests."},
    {"downloadfile",0,"T1105","Ingress Tool Transfer","downloads a file from the internet","Block the listed URLs, domains and IPs at the firewall, proxy and DNS; alert when script hosts make web requests."},
    {"downloaddata",0,"T1105","Ingress Tool Transfer","downloads data from the internet","Block the listed URLs, domains and IPs at the firewall, proxy and DNS; alert when script hosts make web requests."},
    {"invoke-webrequest",0,"T1105","Ingress Tool Transfer","downloads a file from the internet (Invoke-WebRequest)","Block the listed URLs, domains and IPs at the firewall, proxy and DNS; alert when script hosts make web requests."},
    {"net.webclient",0,"T1105","Ingress Tool Transfer","uses Net.WebClient to fetch content from the internet","Block the listed URLs, domains and IPs at the firewall, proxy and DNS; alert when script hosts make web requests."},
    {"start-bitstransfer",0,"T1197","BITS Jobs","downloads with BITS","Monitor BITS jobs (bitsadmin /list /allusers) and block the listed addresses."},
    {"bitsadmin",1,"T1197","BITS Jobs","downloads with BITS (bitsadmin)","Monitor BITS jobs (bitsadmin /list /allusers) and block the listed addresses."},
    {"urlcache",0,"T1105","Ingress Tool Transfer","downloads a file with certutil -urlcache","Block certutil from reaching the internet and block the listed addresses."},
    {"curl",1,"T1105","Ingress Tool Transfer","downloads content with curl","Block the listed URLs, domains and IPs at the firewall and DNS."},
    {"wget",1,"T1105","Ingress Tool Transfer","downloads content with wget","Block the listed URLs, domains and IPs at the firewall and DNS."},
    {"xmlhttp",0,"T1105","Ingress Tool Transfer","downloads content with XMLHTTP","Block the listed URLs, domains and IPs at the firewall, proxy and DNS."},
    {"frombase64string",0,"T1140","Deobfuscate/Decode Files or Information","decodes a hidden base64 payload at run time","Keep AMSI-aware antivirus and script block logging on so the decoded payload gets scanned."},
    {"base64 -d",0,"T1140","Deobfuscate/Decode Files or Information","decodes a hidden base64 payload at run time","Alert on 'base64 -d | sh' style pipelines; keep auditd/EDR command logging on."},
    {"base64 --decode",0,"T1140","Deobfuscate/Decode Files or Information","decodes a hidden base64 payload at run time","Alert on 'base64 -d | sh' style pipelines; keep auditd/EDR command logging on."},
    {"b64decode",0,"T1140","Deobfuscate/Decode Files or Information","decodes a hidden base64 payload at run time","Inspect scripts that decode and execute data; keep EDR command logging on."},
    {"atob(",0,"T1140","Deobfuscate/Decode Files or Information","decodes a hidden base64 payload at run time (atob)","Block the page or script; keep browser and endpoint protection on."},
    {"certutil -decode",0,"T1140","Deobfuscate/Decode Files or Information","decodes a payload with certutil","Alert on certutil -decode and -urlcache use by non-admins."},
    {"deflatestream",0,"T1027.002","Software Packing","decompresses a packed payload in memory","Keep AMSI-aware antivirus on so the unpacked script is scanned."},
    {"gzipstream",0,"T1027.002","Software Packing","decompresses a packed payload in memory","Keep AMSI-aware antivirus on so the unpacked script is scanned."},
    {"fromcharcode",0,"T1027","Obfuscated Files or Information","builds hidden text from character codes","Block the script or page; keep browser and endpoint protection on."},
    {"virtualalloc",0,"T1055","Process Injection","allocates executable memory for shellcode (VirtualAlloc)","Use EDR that blocks process injection and turn on Attack Surface Reduction rules."},
    {"createremotethread",0,"T1055","Process Injection","starts code inside another process (CreateRemoteThread)","Use EDR that blocks process injection and turn on Attack Surface Reduction rules."},
    {"writeprocessmemory",0,"T1055","Process Injection","writes code into another process","Use EDR that blocks process injection and turn on Attack Surface Reduction rules."},
    {"reflection.assembly",0,"T1620","Reflective Code Loading","loads a .NET program straight into memory","Use EDR with in-memory scanning; turn on AMSI for .NET."},
    {"add-type",0,"T1106","Native API","compiles C# to call Windows APIs directly","Use Constrained Language Mode, which blocks Add-Type."},
    {"amsiutils",0,"T1562.001","Impair Defenses","tries to switch off AMSI malware scanning","Treat this as malicious: isolate the host, keep Defender Tamper Protection on, alert on AMSI bypass strings."},
    {"amsiinitfailed",0,"T1562.001","Impair Defenses","tries to switch off AMSI malware scanning","Treat this as malicious: isolate the host, keep Defender Tamper Protection on, alert on AMSI bypass strings."},
    {"set-mppreference",0,"T1562.001","Impair Defenses","changes Microsoft Defender settings","Turn on Tamper Protection and alert on Defender configuration changes."},
    {"add-mppreference",0,"T1562.001","Impair Defenses","adds a Microsoft Defender exclusion","Remove the exclusion, turn on Tamper Protection and alert on Defender configuration changes."},
    {"schtasks",1,"T1053.005","Scheduled Task","creates a scheduled task to survive reboots","List tasks with 'schtasks /query /fo LIST /v' and delete ones you don't recognise."},
    {"register-scheduledtask",0,"T1053.005","Scheduled Task","creates a scheduled task to survive reboots","List tasks with 'schtasks /query /fo LIST /v' and delete ones you don't recognise."},
    {"crontab",1,"T1053.003","Cron","adds a cron job to survive reboots","Check 'crontab -l' for every user and /etc/cron*; remove entries you don't recognise."},
    {"currentversion\\run",0,"T1547.001","Registry Run Keys","adds a Run key so it starts at every logon","Check the Run and RunOnce keys (e.g. with Autoruns) and remove entries you don't recognise."},
    {"start menu\\programs\\startup",0,"T1547.001","Startup Folder","drops a file in the Startup folder","Check the Startup folders and remove files you don't recognise."},
    {"vssadmin",1,"T1490","Inhibit System Recovery","deletes shadow copies (typical of ransomware)","Isolate the machine now; keep offline backups; restrict vssadmin and wbadmin to admins."},
    {"shadowcopy delete",0,"T1490","Inhibit System Recovery","deletes shadow copies (typical of ransomware)","Isolate the machine now; keep offline backups; restrict vssadmin and wbadmin to admins."},
    {"recoveryenabled no",0,"T1490","Inhibit System Recovery","turns off Windows recovery (typical of ransomware)","Isolate the machine now and restore from offline backups."},
    {"mimikatz",1,"T1003","OS Credential Dumping","steals passwords from memory (Mimikatz)","Turn on LSA protection (RunAsPPL) and Credential Guard; reset passwords used on this machine."},
    {"sekurlsa",0,"T1003.001","LSASS Memory","dumps credentials from LSASS","Turn on LSA protection (RunAsPPL) and Credential Guard; reset passwords used on this machine."},
    {"lsass",1,"T1003.001","LSASS Memory","touches LSASS, where Windows keeps credentials","Turn on LSA protection (RunAsPPL) and Credential Guard; reset passwords used on this machine."},
    {"/dev/tcp/",0,"T1059.004","Unix Shell","opens a reverse shell over /dev/tcp","Kill the process, block the remote IP, and find out how the attacker got in."},
    {"nc -e",0,"T1059.004","Unix Shell","opens a reverse shell with netcat","Kill the process, block the remote IP, and find out how the attacker got in."},
    {"bash -i",0,"T1059.004","Unix Shell","starts an interactive shell for a remote attacker","Kill the process, block the remote IP, and find out how the attacker got in."},
    {"tcpclient",0,"T1095","Non-Application Layer Protocol","opens a raw TCP connection (often a reverse shell)","Kill the process, block the remote IP, and find out how the attacker got in."},
    {"socket.socket",0,"T1059.006","Python","opens a network socket from Python (often a reverse shell)","Kill the process, block the remote IP, and find out how the attacker got in."},
    {"mshta",1,"T1218.005","Mshta","runs code through mshta.exe","Block mshta.exe with AppLocker/WDAC or an ASR rule."},
    {"rundll32",1,"T1218.011","Rundll32","runs code through rundll32.exe","Monitor rundll32 command lines and block unusual DLL paths."},
    {"regsvr32",1,"T1218.010","Regsvr32","runs code through regsvr32.exe","Block regsvr32 from reaching the internet; monitor /i:http use."},
    {"wscript",1,"T1059.005","Visual Basic","runs a script with Windows Script Host","Disable Windows Script Host if you don't need it."},
    {"createobject",0,"T1059.005","Visual Basic","creates COM objects from a script (VBScript/VBA)","Block Office macros from the internet and disable Windows Script Host if not needed."},
    {"xmrig",1,"T1496","Resource Hijacking","runs a cryptocurrency miner","Kill the miner, remove its persistence, and block mining pool addresses."},
    {"stratum+tcp",0,"T1496","Resource Hijacking","connects to a cryptocurrency mining pool","Kill the miner, remove its persistence, and block mining pool addresses."},
    {"authorized_keys",0,"T1098.004","SSH Authorized Keys","adds an SSH key for the attacker","Review ~/.ssh/authorized_keys for every user and remove keys you don't recognise."},
    {"ld.so.preload",0,"T1574.006","Dynamic Linker Hijacking","hooks every program through /etc/ld.so.preload","Empty /etc/ld.so.preload unless you set it, and check the listed library."},
    {"net user",0,"T1136","Create Account","creates a user account","Remove accounts you didn't create and review admin group membership."},
    {"useradd",1,"T1136","Create Account","creates a user account","Remove accounts you didn't create and review sudo/admin membership."},
    {"wevtutil cl",0,"T1070.001","Clear Windows Event Logs","clears Windows event logs","Forward logs to a remote collector so attackers can't erase them."},
    {"clear-eventlog",0,"T1070.001","Clear Windows Event Logs","clears Windows event logs","Forward logs to a remote collector so attackers can't erase them."},
    {"history -c",0,"T1070.003","Clear Command History","wipes shell history","Forward command logs (auditd) to a remote collector."},
    {"chmod +x",0,"T1222.002","File Permissions Modification","makes a downloaded file executable","Mount /tmp and /dev/shm noexec and watch for new executables there."},
    {"getasynckeystate",0,"T1056.001","Keylogging","records keystrokes","Remove the program, then change passwords from a clean device."},
    {"setwindowshookex",0,"T1056.001","Keylogging","hooks keyboard input","Remove the program, then change passwords from a clean device."},
    {"your files have been encrypted",0,"T1486","Data Encrypted for Impact","leaves a ransom note","Isolate infected machines now, disconnect shared drives, and restore from offline backups."},
    {"eval(",0,"T1059","Command and Scripting Interpreter","runs text as code (eval)","Treat as suspicious; inspect what is evaluated and block the source."},
    {"exec(",0,"T1059","Command and Scripting Interpreter","runs text as code (exec)","Treat as suspicious; inspect what is executed and block the source."},
    {"| sh",0,"T1059.004","Unix Shell","pipes downloaded content straight into a shell","Never pipe downloads into a shell; block the source address."},
    {"| bash",0,"T1059.004","Unix Shell","pipes downloaded content straight into a shell","Never pipe downloads into a shell; block the source address."},
    {"|sh",0,"T1059.004","Unix Shell","pipes downloaded content straight into a shell","Never pipe downloads into a shell; block the source address."},
    {"|bash",0,"T1059.004","Unix Shell","pipes downloaded content straight into a shell","Never pipe downloads into a shell; block the source address."},
    {NULL,0,NULL,NULL,NULL,NULL}
};
static int has_pat(const char *t, const Beh *b) {
    size_t l = strlen(b->pat);
    for (const char *p = t; (p = strcasestr(p, b->pat)); p++) {
        if (!b->word) return 1;
        int lb = p == t || !isalnum((unsigned char)p[-1]);
        int rb = !isalnum((unsigned char)p[l]);
        if (lb && rb) return 1;
    }
    return 0;
}

/* ---------------- harmless payloads ----------------
 * Base64 around an ordinary command is odd, not malicious. Clearing it is an allowlist, never
 * "no bad pattern matched": the whole input must be one known wrapper (plus prose around it), and
 * every command inside must be on the short list below. Anything else keeps its behaviour lines. */
static int wrapper_pat(const char *p) {
    static const char *w[] = { "-encodedcommand", "-enc", "invoke-expression", "iex", "frombase64string", "base64 -d", "base64 --decode",
                               "b64decode", "atob(", "eval(", "exec(", "| sh", "| bash", "|sh", "|bash", NULL };
    for (int i = 0; w[i]; i++) if (!strcmp(p, w[i])) return 1;
    return 0;
}
static int known_wrapper(const char *in) {
#define B64 "[A-Za-z0-9+/]{8,}={0,2}"
#define SP "[ ]*"
    static const char *re[] = {
        "(eval|exec)\\(atob\\([\"']" B64 "[\"']\\)\\);?",
        "echo[ ]+[\"']?" B64 "[\"']?" SP "\\|" SP "base64[ ]+(-d|--decode|-D)" SP "\\|" SP "(sh|bash)",
        "(sh|bash)[ ]+-c[ ]+\"\\$\\(echo[ ]+[\"']?" B64 "[\"']?" SP "\\|" SP "base64[ ]+(-d|--decode|-D)\\)\"",
        "python3?[ ]+-c[ ]+\"exec\\(__import__\\('base64'\\)\\.b64decode\\('" B64 "'\\)\\)\"",
        "powershell(\\.exe)?([ ]+-(nop|noprofile|noni|noninteractive))*[ ]+-(e|enc|encodedcommand)[ ]+" B64,
        NULL };
#undef B64
#undef SP
    for (int i = 0; re[i]; i++) {
        regex_t r; regmatch_t m;
        if (regcomp(&r, re[i], REG_EXTENDED | REG_ICASE)) continue;
        int hit = regexec(&r, in, 1, &m, 0) == 0;
        regfree(&r);
        if (!hit) continue;
        /* "sh evil.sh echo ... | sh" and "... | sh -c x" run something else, so: nothing after the wrapper
         * but closing punctuation, and before it only a question or label ("What does this do?", "decode this:"). */
        if (in[m.rm_eo + strspn(in + m.rm_eo, " \t\r\n?.!")]) return 0;
        size_t pre = (size_t)m.rm_so;
        for (size_t k = 0; k < pre; k++) if (!isalnum((unsigned char)in[k]) && !strchr(" ,.:?!'-", in[k])) return 0;
        while (pre && in[pre - 1] == ' ') pre--;
        if (pre && in[pre - 1] != ':' && in[pre - 1] != '?' && !(pre == 6 && !strncasecmp(in, "decode", 6))) return 0;
        return 1;
    }
    return 0;
}
static int benign_payload(const char *txt, size_t n) {
    static const char *cmds[] = { "echo", "printf", "ls", "dir", "pwd", "date", "uptime", "df", "du", "free", "head", "tail", "wc",
        "get-process", "get-date", "get-service", "get-childitem", "sort-object", "select-object", "format-table", "format-list",
        "measure-object", "write-host", "write-output", NULL };
    static const char *touchy[] = { "/etc", ".ssh", "/dev", "/root", "/proc", "passw", "shadow", "id_rsa", ".aws", ".gnupg", "cookie", "token", "secret",
        "credential", "wallet", "http", "-computername", "--", " -x", "xf", NULL };
    char t[600];
    if (!n || n >= sizeof t || memchr(txt, 0, n)) return 0;
    size_t o = 0;
    for (size_t i = 0; i < n; ) {                        /* "$(date +%F)" is a plain timestamp */
        if (!strncmp(txt + i, "$(date", 6)) {
            size_t j = i + 6; while (j < n && (isalnum((unsigned char)txt[j]) || strchr(" +%_:-", txt[j]))) j++;
            if (j < n && txt[j] == ')') { t[o++] = 'D'; i = j + 1; continue; }
        }
        t[o++] = (char)tolower((unsigned char)txt[i++]);
    }
    t[o] = 0;
    for (size_t i = 0; i < o; i++) if ((unsigned char)t[i] >= 127 || strchr("`{}<>&$\\", t[i])) return 0;
    for (int i = 0; touchy[i]; i++) if (strstr(t, touchy[i])) return 0;
    int cmdn = 0;
    for (char *sv = NULL, *s = strtok_r(t, ";|\r\n", &sv); s; s = strtok_r(NULL, ";|\r\n", &sv)) {
        while (isspace((unsigned char)*s)) s++;
        size_t l = strlen(s); while (l && isspace((unsigned char)s[l - 1])) s[--l] = 0;
        if (!l) continue;
        cmdn++;
        const char *op = strchr(s, '(');
        if (!strncmp(s, "console.log(", 12) || !strncmp(s, "print(", 6)) {      /* prints a value, calls nothing else */
            if (strchr(op + 1, '(') || strchr(op, '=') || strchr(s, ')') != s + l - 1) return 0;
            continue;
        }
        if (op) return 0;
        if (!strncmp(s, "document.title", 14)) {        /* only a quoted literal may be assigned */
            const char *v = s + 14; v += strspn(v, " "); if (*v++ != '=') return 0;
            v += strspn(v, " ");
            if ((*v != '\'' && *v != '"') || strchr(v + 1, *v) != s + l - 1) return 0;
            continue;
        }
        if (!strncmp(s, "tar -c", 6)) {                 /* create only, one option word: tar -I / -F can run programs */
            const char *v = s + 6 + strspn(s + 6, "zvjf");
            if (*v != ' ' || strstr(v, " -")) return 0;
            continue;
        }
        int ok = 0;
        for (int i = 0; cmds[i] && !ok; i++) { size_t c = strlen(cmds[i]); ok = !strncmp(s, cmds[i], c) && (!s[c] || s[c] == ' '); }
        if (!ok) return 0;
    }
    return cmdn > 0;
}

static int g_decode_benign;     /* last decode_report() cleared the payload; a flag, not report text, so a payload can't fake it */

/* What the last decode_report() itself recognised, for decode_check_reply(). Kept apart from the
 * report because the report quotes the payload, and a payload can contain any text it likes. */
static char g_decode_found[4096];

/* Decode in[0..n) and write a plain-text report into out. Returns number of layers peeled. */
static int decode_report(const char *in, size_t n, char *out, size_t outsz) {
    Layer L[MAX_LAYERS]; int nl = 0;
    char *cur = malloc(n + 1); if (!cur) return 0;
    memcpy(cur, in, n); cur[n] = 0;
    size_t curn = n;
    size_t o = 0;
#define OUT(...) do { if (o < outsz) { int _w = snprintf(out + o, outsz - o, __VA_ARGS__); if (_w > 0) o += (size_t)_w; if (o >= outsz) o = outsz - 1; } } while (0)
    /* all text seen (input + every decoded layer) is searched for indicators */
    DBuf all = {0};
    for (size_t i = 0; i < n; i++) db_put(&all, (unsigned char)in[i]);
    while (nl < MAX_LAYERS && peel(cur, curn, &L[nl])) {
        Layer *y = &L[nl++];
        db_put(&all, '\n');
        if (y->binary) {
            for (size_t i = 0; i < y->data.n; ) {          /* strings(1): printable runs >= 6 */
                size_t j = i; while (j < y->data.n && y->data.p[j] >= 32 && y->data.p[j] < 127) j++;
                if (j - i >= 6) { for (size_t q = i; q < j; q++) db_put(&all, y->data.p[q]); db_put(&all, '\n'); }
                i = j + 1;
            }
            break;
        }
        for (size_t i = 0; i < y->data.n; i++) db_put(&all, y->data.p[i]);
        free(cur);
        curn = y->data.n; cur = malloc(curn + 1); if (!cur) break;
        memcpy(cur, y->data.p, curn); cur[curn] = 0;
    }
    OUT("[malware decoder] %d layer%s decoded\n", nl, nl == 1 ? "" : "s");
    for (int i = 0; i < nl; i++)
        OUT("layer %d: %s -> %zu bytes%s\n", i + 1, L[i].how, L[i].data.n, L[i].binary ? " (binary)" : "");
    if (nl) {
        Layer *y = &L[nl - 1];
        if (y->binary) {
            char hx[65]; sha256_hex(y->data.p, y->data.n, hx);
            OUT("payload sha256: %s\n", hx);
        } else {
            size_t show = y->data.n < 900 ? y->data.n : 900;
            OUT("decoded:\n");
            for (size_t i = 0; i < show; i++) { int c = y->data.p[i]; OUT("%c", c == '\r' ? ' ' : ((c < 32 && c != '\n' && c != '\t') || c >= 127) ? '.' : c); }
            OUT("%s\n", y->data.n > show ? " ..." : "");
        }
    }
    Iocs io; memset(&io, 0, sizeof io);
    extract_iocs(all.p ? (const char *)all.p : "", &io);
    struct { const char *name; IocList *l; } groups[] = { {"URL", &io.url}, {"domain", &io.dom}, {"IP", &io.ip}, {"hash", &io.hash},
                                                         {"registry", &io.reg}, {"path", &io.path}, {"email", &io.mail} };
    int any = 0;
    for (int g = 0; g < 7; g++) for (int i = 0; i < groups[g].l->n; i++) {
        if (!any) { OUT("indicators:\n"); any = 1; }
        OUT("  %s: %s\n", groups[g].name, groups[g].l->v[i]);
    }
    int benign = nl == 1 && !L[0].binary && !any && known_wrapper(in) && benign_payload((const char *)L[0].data.p, L[0].data.n);
    for (const Beh *b = BEH; benign && b->pat; b++) if (!wrapper_pat(b->pat) && has_pat((const char *)all.p, b)) benign = 0;
    g_decode_benign = benign; g_decode_found[0] = 0;
    size_t fo = 0;
    if (benign) OUT("verdict: looks harmless; the hidden text is only ordinary commands\n");
    const char *seen[40]; int ns = 0;
    for (const Beh *b = BEH; b->pat; b++) {
        if (benign || !has_pat((const char *)all.p, b)) continue;
        int dup = 0;
        for (int i = 0; i < ns; i++) if (!strcmp(seen[i], b->id)) dup = 1;
        if (dup || ns >= 40) continue;
        seen[ns++] = b->id;
        if (ns == 1) OUT("behaviour (MITRE ATT&CK):\n");
        OUT("  %s %s: %s. Mitigation: %s\n", b->id, b->name, b->what, b->fix);
        int w = snprintf(g_decode_found + fo, sizeof g_decode_found - fo, "- %s (%s). %s\n", b->what, b->id, b->fix);
        if (w > 0 && (size_t)w < sizeof g_decode_found - fo) fo += (size_t)w; else g_decode_found[fo] = 0;
    }
    if (!nl && !any && !ns) OUT("nothing encoded or suspicious found\n");
    if (io.url.n || io.dom.n || io.ip.n)
        OUT("block: add the URLs, domains and IPs above to your firewall/DNS blocklist and search your logs for them.\n");
#undef OUT
    for (int i = 0; i < nl; i++) free(L[i].data.p);
    free(cur); free(all.p);
    return nl;
}

/* The model reads the payload, so a payload saying "verdict: harmless" can talk it into agreeing.
 * Only the allowlist may clear a script: any other reply that calls it safe is replaced. */
static void decode_check_reply(char *out, size_t outsz) {
    static const char *safe[] = { "harmless", "benign", "not malicious", "isn't malicious", "not malware", "isn't malware", "not suspicious",
        "isn't suspicious", "is safe", "looks safe", "appears safe", "are safe", "safe to run", "not dangerous", "isn't dangerous",
        "no threat", "not a threat", "legitimate", NULL };
    if (g_decode_benign) return;
    for (int i = 0; safe[i]; i++) {
        if (!strcasestr(out, safe[i])) continue;
        if (g_decode_found[0])
            snprintf(out, outsz, "This is suspicious: don't run it.\n\nWhat Sentinel found:\n%s", g_decode_found);
        else
            snprintf(out, outsz, "I can't confirm this is safe. It matches no malicious behaviour Sentinel knows, but that doesn't prove "
                                 "it's harmless. Read the decoded text above, and don't run it unless you know who wrote it.");
        return;
    }
}

/* Does a chat message look like it carries something to decode? */
static int decode_wanted(const char *line, const char *low) {
    if (strstr(low, "decode") || strstr(low, "deobfuscat") || strstr(low, "what does this") || strstr(low, "is this malicious") ||
        strstr(low, "analyze this") || strstr(low, "analyse this") || strstr(low, "malware sample") || strstr(low, "suspicious script")) return 1;
    if (strstr(low, "-enc") || strstr(low, "frombase64string") || strstr(low, "fromcharcode") || strstr(low, "base64 -d") ||
        strstr(low, "invoke-expression") || strstr(low, "iex(") || strstr(low, "iex (") || strstr(low, "/dev/tcp/")) return 1;
    size_t run = 0;                                      /* a long base64/hex blob on its own */
    for (const char *p = line; *p; p++) { if (b64v((unsigned char)*p) >= 0 || *p == '=') { if (++run >= 60) return 1; } else run = 0; }
    return 0;
}
