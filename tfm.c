/* tfm.c — Sentinel's own transformer engine: runs Llama-style models (SmolLM2 360M / 1.7B,
 * including Sentinel's fine-tuned ones) in pure C, so the chat voice needs no llama.cpp.
 *
 * Model file: made by finetune/export_tfm.py (8-bit weights, groups of 64, plus the
 * byte-level BPE tokenizer).  Included from main.c; every symbol is static and tfm_-prefixed.
 * Build with -fopenmp to use all cores (without it, it runs on one core).
 */
#include <stdint.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <sys/stat.h>

#define TFM_BMAX 32                      /* prompt tokens processed per batch */

typedef struct { const int8_t *q; const float *s; } TfmQ;   /* Q8 tensor: values + group scales */

static struct {
    int dim, hid, L, nh, nkv, V, seq, gs, tied, hd, kvdim;
    float theta, eps;
    const float *rms_att, *rms_ffn, *rms_fin;
    TfmQ emb, lm, *wq, *wk, *wv, *wo, *w1, *w2, *w3;
    /* tokenizer */
    unsigned char **tok; int *toklen;
    int nmerge; int *mhash_key; int *mhash_val; int msize;   /* (a,b) -> merge index */
    int *thash; int tsize;                                   /* token bytes -> id */
    /* runtime */
    float *x, *xb, *xb2, *q, *k, *v, *h1, *h3, *att, *logits, *kc, *vc;
    float *cosb, *sinb;
    int loaded;
} T;

static TfmQ tfm_take(const char **p, size_t n, int gs) {
    TfmQ t; t.q = (const int8_t *)*p; *p += n; t.s = (const float *)*p; *p += n / gs * sizeof(float); return t;
}

static uint32_t tfm_fnv(const unsigned char *s, int n) {
    uint32_t h = 2166136261u; for (int i = 0; i < n; i++) { h ^= s[i]; h *= 16777619u; } return h;
}

static int tfm_tok_lookup(const unsigned char *s, int n) {
    uint32_t h = tfm_fnv(s, n) & (T.tsize - 1);
    while (T.thash[h] >= 0) {
        int id = T.thash[h];
        if (T.toklen[id] == n && memcmp(T.tok[id], s, n) == 0) return id;
        h = (h + 1) & (T.tsize - 1);
    }
    return -1;
}

static int tfm_merge_lookup(int a, int b) {       /* returns merge rank, or -1 */
    uint32_t key = (uint32_t)a * 65599u ^ (uint32_t)b, h = (key * 2654435761u) & (T.msize - 1);
    while (T.mhash_key[2 * h] >= 0) {
        if (T.mhash_key[2 * h] == a && T.mhash_key[2 * h + 1] == b) return T.mhash_val[h];
        h = (h + 1) & (T.msize - 1);
    }
    return -1;
}

static int tfm_load(const char *path) {
    if (T.loaded) return 1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    struct stat st; fstat(fd, &st);
    const char *base = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED || memcmp(base, "STF1", 4) != 0) return 0;
    const int32_t *hi = (const int32_t *)(base + 4);
    T.dim = hi[0]; T.hid = hi[1]; T.L = hi[2]; T.nh = hi[3]; T.nkv = hi[4]; T.V = hi[5]; T.seq = hi[6]; T.gs = hi[7];
    const float *hf = (const float *)(base + 36);
    T.theta = hf[0]; T.eps = hf[1];
    int64_t tok_off; memcpy(&tok_off, base + 44, 8);
    T.tied = *(const int32_t *)(base + 52) == 0;
    T.hd = T.dim / T.nh; T.kvdim = T.nkv * T.hd;
    const char *p = base + 56;
    T.rms_att = (const float *)p; p += (size_t)T.L * T.dim * 4;
    T.rms_ffn = (const float *)p; p += (size_t)T.L * T.dim * 4;
    T.rms_fin = (const float *)p; p += (size_t)T.dim * 4;
    T.emb = tfm_take(&p, (size_t)T.V * T.dim, T.gs);
    TfmQ **ws[7] = { &T.wq, &T.wk, &T.wv, &T.wo, &T.w1, &T.w2, &T.w3 };
    for (int i = 0; i < 7; i++) *ws[i] = malloc(sizeof(TfmQ) * T.L);
    for (int l = 0; l < T.L; l++) {
        T.wq[l] = tfm_take(&p, (size_t)T.dim * T.dim, T.gs);
        T.wk[l] = tfm_take(&p, (size_t)T.kvdim * T.dim, T.gs);
        T.wv[l] = tfm_take(&p, (size_t)T.kvdim * T.dim, T.gs);
        T.wo[l] = tfm_take(&p, (size_t)T.dim * T.dim, T.gs);
        T.w1[l] = tfm_take(&p, (size_t)T.hid * T.dim, T.gs);
        T.w2[l] = tfm_take(&p, (size_t)T.dim * T.hid, T.gs);
        T.w3[l] = tfm_take(&p, (size_t)T.hid * T.dim, T.gs);
    }
    T.lm = T.tied ? T.emb : tfm_take(&p, (size_t)T.V * T.dim, T.gs);
    /* tokenizer */
    p = base + tok_off;
    int nv = *(const int32_t *)p; p += 4;
    T.tok = malloc(sizeof(char *) * nv); T.toklen = malloc(sizeof(int) * nv);
    for (T.tsize = 1; T.tsize < nv * 2; T.tsize <<= 1) ;
    T.thash = malloc(sizeof(int) * T.tsize); memset(T.thash, -1, sizeof(int) * T.tsize);
    for (int i = 0; i < nv; i++) {
        int n = *(const int32_t *)p; p += 4;
        T.tok[i] = (unsigned char *)p; T.toklen[i] = n; p += n;
        if (n > 0) {
            uint32_t h = tfm_fnv(T.tok[i], n) & (T.tsize - 1);
            while (T.thash[h] >= 0) h = (h + 1) & (T.tsize - 1);
            T.thash[h] = i;
        }
    }
    int32_t nm; memcpy(&nm, p, 4); p += 4;
    T.nmerge = nm;
    for (T.msize = 1; T.msize < nm * 2; T.msize <<= 1) ;
    T.mhash_key = malloc(sizeof(int) * 2 * T.msize); memset(T.mhash_key, -1, sizeof(int) * 2 * T.msize);
    T.mhash_val = malloc(sizeof(int) * T.msize);
    for (int i = 0; i < nm; i++) {
        int32_t r[3]; memcpy(r, p + 12 * (size_t)i, 12);
        uint32_t key = (uint32_t)r[0] * 65599u ^ (uint32_t)r[1], h = (key * 2654435761u) & (T.msize - 1);
        while (T.mhash_key[2 * h] >= 0) h = (h + 1) & (T.msize - 1);
        T.mhash_key[2 * h] = r[0]; T.mhash_key[2 * h + 1] = r[1]; T.mhash_val[h] = i;
    }
    /* merge results are looked up through the token table: tok[a]+tok[b] */
    /* runtime buffers (sized for a batch of TFM_BMAX tokens) */
    int B = TFM_BMAX;
    T.x = calloc((size_t)B * T.dim, 4); T.xb = calloc((size_t)B * T.dim, 4); T.xb2 = calloc((size_t)B * T.dim, 4);
    T.q = calloc((size_t)B * T.dim, 4); T.k = calloc((size_t)B * T.kvdim, 4); T.v = calloc((size_t)B * T.kvdim, 4);
    T.h1 = calloc((size_t)B * T.hid, 4); T.h3 = calloc((size_t)B * T.hid, 4);
    T.att = calloc((size_t)B * T.nh * T.seq, 4); T.logits = calloc(T.V, 4);
    T.kc = calloc((size_t)T.L * T.seq * T.kvdim, 4); T.vc = calloc((size_t)T.L * T.seq * T.kvdim, 4);
    T.cosb = malloc((size_t)T.seq * (T.hd / 2) * 4); T.sinb = malloc((size_t)T.seq * (T.hd / 2) * 4);
    for (int pos = 0; pos < T.seq; pos++)
        for (int i = 0; i < T.hd / 2; i++) {
            double f = pos * pow(T.theta, -2.0 * i / T.hd);
            T.cosb[pos * (T.hd / 2) + i] = (float)cos(f); T.sinb[pos * (T.hd / 2) + i] = (float)sin(f);
        }
    if (!T.kc || !T.vc || !T.att) return 0;
    T.loaded = 1;
    return 1;
}

/* ---------------- tokenizer ---------------- */
static int tfm_isletter(unsigned char c) { return isalpha(c) || c >= 0x80; }

/* byte-level BPE over one pre-tokenized piece; appends ids to out */
static int tfm_bpe(const unsigned char *s, int n, int *out, int max) {
    int ids[1024], m = 0;
    if (n > 1024) n = 1024;
    for (int i = 0; i < n; i++) { int id = tfm_tok_lookup(s + i, 1); ids[m++] = id < 0 ? 0 : id; }
    for (;;) {
        int best = -1, bi = -1;
        for (int i = 0; i + 1 < m; i++) {
            int r = tfm_merge_lookup(ids[i], ids[i + 1]);
            if (r >= 0 && (best < 0 || r < best)) { best = r; bi = i; }
        }
        if (bi < 0) break;
        unsigned char buf[512]; int la = T.toklen[ids[bi]], lb = T.toklen[ids[bi + 1]];
        if (la + lb > (int)sizeof buf) break;
        memcpy(buf, T.tok[ids[bi]], la); memcpy(buf + la, T.tok[ids[bi + 1]], lb);
        int nid = tfm_tok_lookup(buf, la + lb);
        if (nid < 0) break;
        ids[bi] = nid; memmove(ids + bi + 1, ids + bi + 2, sizeof(int) * (m - bi - 2)); m--;
    }
    int k = 0;
    for (int i = 0; i < m && k < max; i++) out[k++] = ids[i];
    return k;
}

/* GPT-2 style pre-tokenizer (digits split individually), special tokens kept whole */
static int tfm_encode(const char *text, int *out, int max) {
    static const char *special[] = { "<|im_start|>", "<|im_end|>", "<|endoftext|>", NULL };
    const unsigned char *s = (const unsigned char *)text;
    int total = (int)strlen(text), i = 0, k = 0, n = 0;
    while (i < total && k < max) {
        int sp = -1;
        for (int j = 0; special[j]; j++) if (strncmp((const char *)s + i, special[j], strlen(special[j])) == 0) sp = j;
        if (sp >= 0) {
            int id = tfm_tok_lookup((const unsigned char *)special[sp], (int)strlen(special[sp]));
            if (id >= 0) out[k++] = id;
            i += (int)strlen(special[sp]); continue;
        }
        /* ordinary text runs up to the next special token */
        n = total;
        for (int j = 0; special[j]; j++) { const char *f = strstr((const char *)s + i, special[j]); if (f && f - text < n) n = (int)(f - text); }
        int st = i, e = i;
        unsigned char c = s[i];
        if (c == '\'' && i + 1 < n && strchr("stmd", s[i + 1]) && (i + 2 >= n || !isalpha(s[i + 2]))) e = i + 2;
        else if (c == '\'' && i + 2 < n && ((s[i+1]=='r'&&s[i+2]=='e')||(s[i+1]=='v'&&s[i+2]=='e')||(s[i+1]=='l'&&s[i+2]=='l'))) e = i + 3;
        else if (isdigit(c)) e = i + 1;
        else {
            int j = i;
            if (c == ' ' && i + 1 < n && !isspace(s[i + 1]) && !isdigit(s[i + 1])) j = i + 1;
            unsigned char d = s[j];
            if (tfm_isletter(d)) { e = j; while (e < n && tfm_isletter(s[e])) e++; }
            else if (!isspace(d) && !isdigit(d)) {
                e = j;
                while (e < n && !isspace(s[e]) && !tfm_isletter(s[e]) && !isdigit(s[e])) e++;
            } else {                               /* whitespace run; its last char goes with what follows */
                e = i; while (e < n && isspace(s[e])) e++;
                if (e < n && e - i > 1) e--;
            }
        }
        if (e <= st) e = st + 1;
        k += tfm_bpe(s + st, e - st, out + k, max - k);
        i = e;
    }
    return k;
}

/* ---------------- math ---------------- */
static void tfm_rmsnorm(float *o, const float *x, const float *w, int n) {
    double ss = 0; for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float r = 1.0f / sqrtf((float)(ss / n) + T.eps);
    for (int i = 0; i < n; i++) o[i] = x[i] * r * w[i];
}

/* out[b][d] = W[d][n] . x[b][n] for B vectors; each weight row is read once for the whole batch */
static void tfm_matmul(float *out, const float *x, TfmQ W, int n, int d, int B) {
    int gs = T.gs, ng = n / gs;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < d; i++) {
        const int8_t *wr = W.q + (size_t)i * n; const float *sr = W.s + (size_t)i * ng;
        for (int b = 0; b < B; b++) {
            const float *xr = x + (size_t)b * n; float acc = 0;
            for (int g = 0; g < ng; g++) {
                float a = 0; const int8_t *w = wr + g * gs; const float *xx = xr + g * gs;
                for (int j = 0; j < gs; j++) a += w[j] * xx[j];
                acc += a * sr[g];
            }
            out[(size_t)b * d + i] = acc;
        }
    }
}

static void tfm_rope(float *v, int nheads, int pos) {
    int h2 = T.hd / 2; const float *c = T.cosb + (size_t)pos * h2, *s = T.sinb + (size_t)pos * h2;
    for (int h = 0; h < nheads; h++) {
        float *x = v + h * T.hd;
        for (int i = 0; i < h2; i++) {
            float a = x[i], b = x[i + h2];
            x[i] = a * c[i] - b * s[i]; x[i + h2] = b * c[i] + a * s[i];
        }
    }
}

/* run B tokens at positions pos0..pos0+B-1; logits for the last one */
static void tfm_forward(const int *toks, int B, int pos0) {
    int dim = T.dim, kvd = T.kvdim, hd = T.hd, grp = T.nh / T.nkv;
    for (int b = 0; b < B; b++) {
        const int8_t *q = T.emb.q + (size_t)toks[b] * dim; const float *s = T.emb.s + (size_t)toks[b] * (dim / T.gs);
        for (int i = 0; i < dim; i++) T.x[b * dim + i] = q[i] * s[i / T.gs];
    }
    float scale = 1.0f / sqrtf((float)hd);
    for (int l = 0; l < T.L; l++) {
        for (int b = 0; b < B; b++) tfm_rmsnorm(T.xb + b * dim, T.x + b * dim, T.rms_att + (size_t)l * dim, dim);
        tfm_matmul(T.q, T.xb, T.wq[l], dim, dim, B);
        tfm_matmul(T.k, T.xb, T.wk[l], dim, kvd, B);
        tfm_matmul(T.v, T.xb, T.wv[l], dim, kvd, B);
        float *kc = T.kc + (size_t)l * T.seq * kvd, *vc = T.vc + (size_t)l * T.seq * kvd;
        for (int b = 0; b < B; b++) {
            tfm_rope(T.q + b * dim, T.nh, pos0 + b); tfm_rope(T.k + b * kvd, T.nkv, pos0 + b);
            memcpy(kc + (size_t)(pos0 + b) * kvd, T.k + b * kvd, kvd * 4);
            memcpy(vc + (size_t)(pos0 + b) * kvd, T.v + b * kvd, kvd * 4);
        }
        #pragma omp parallel for collapse(2) schedule(dynamic)
        for (int b = 0; b < B; b++)
            for (int h = 0; h < T.nh; h++) {
                int pos = pos0 + b; const float *qh = T.q + b * dim + h * hd;
                float *a = T.att + ((size_t)b * T.nh + h) * T.seq; int kh = h / grp;
                float mx = -1e30f;
                for (int t = 0; t <= pos; t++) {
                    const float *kk = kc + (size_t)t * kvd + kh * hd; float sc = 0;
                    for (int i = 0; i < hd; i++) sc += qh[i] * kk[i];
                    a[t] = sc * scale; if (a[t] > mx) mx = a[t];
                }
                float sum = 0; for (int t = 0; t <= pos; t++) { a[t] = expf(a[t] - mx); sum += a[t]; }
                float *o = T.xb2 + b * dim + h * hd; memset(o, 0, hd * 4);
                for (int t = 0; t <= pos; t++) {
                    const float *vv = vc + (size_t)t * kvd + kh * hd; float w = a[t] / sum;
                    for (int i = 0; i < hd; i++) o[i] += w * vv[i];
                }
            }
        tfm_matmul(T.xb, T.xb2, T.wo[l], dim, dim, B);
        for (int i = 0; i < B * dim; i++) T.x[i] += T.xb[i];
        for (int b = 0; b < B; b++) tfm_rmsnorm(T.xb + b * dim, T.x + b * dim, T.rms_ffn + (size_t)l * dim, dim);
        tfm_matmul(T.h1, T.xb, T.w1[l], dim, T.hid, B);
        tfm_matmul(T.h3, T.xb, T.w3[l], dim, T.hid, B);
        for (int i = 0; i < B * T.hid; i++) { float g = T.h1[i]; T.h1[i] = g / (1.0f + expf(-g)) * T.h3[i]; }
        tfm_matmul(T.xb, T.h1, T.w2[l], T.hid, dim, B);
        for (int i = 0; i < B * dim; i++) T.x[i] += T.xb[i];
    }
    tfm_rmsnorm(T.xb, T.x + (size_t)(B - 1) * dim, T.rms_fin, dim);
    tfm_matmul(T.logits, T.xb, T.lm, dim, T.V, 1);
}

/* ---------------- generation ---------------- */
static uint64_t tfm_rng = 88172645463325252ull;
static float tfm_rand(void) { tfm_rng ^= tfm_rng << 13; tfm_rng ^= tfm_rng >> 7; tfm_rng ^= tfm_rng << 17; return (tfm_rng >> 40) / 16777216.0f; }

static int tfm_sample(const int *recent, int nrec, float temp, float rpen) {
    float *lg = T.logits;
    for (int i = 0; i < nrec; i++) { int t = recent[i]; lg[t] = lg[t] > 0 ? lg[t] / rpen : lg[t] * rpen; }
    if (temp <= 0) { int b = 0; for (int i = 1; i < T.V; i++) if (lg[i] > lg[b]) b = i; return b; }
    enum { K = 40 }; int top[K]; int nk = 0;            /* top-k 40, then temperature */
    for (int i = 0; i < T.V; i++) {
        if (nk < K) { top[nk++] = i; continue; }
        int mn = 0; for (int j = 1; j < K; j++) if (lg[top[j]] < lg[top[mn]]) mn = j;
        if (lg[i] > lg[top[mn]]) top[mn] = i;
    }
    float mx = -1e30f, p[K], sum = 0;
    for (int j = 0; j < nk; j++) if (lg[top[j]] > mx) mx = lg[top[j]];
    for (int j = 0; j < nk; j++) { p[j] = expf((lg[top[j]] - mx) / temp); sum += p[j]; }
    float r = tfm_rand() * sum;
    for (int j = 0; j < nk; j++) { r -= p[j]; if (r <= 0) return top[j]; }
    return top[nk - 1];
}

/* Generate a reply to a ChatML prompt; returns 1 on success. */
static int tfm_generate(const char *prompt, char *out, size_t outsz, int max_new, float temp) {
    static int ids[8192];
    int n = tfm_encode(prompt, ids, 8192);
    if (n <= 0) return 0;
    if (n + max_new > T.seq) {                         /* keep the end of an over-long prompt */
        int keep = T.seq - max_new; if (keep < 16) return 0;
        memmove(ids, ids + (n - keep), sizeof(int) * keep); n = keep;
    }
    for (int i = 0; i < n; i += TFM_BMAX) tfm_forward(ids + i, n - i < TFM_BMAX ? n - i : TFM_BMAX, i);
    int eos1 = tfm_tok_lookup((const unsigned char *)"<|im_end|>", 10), eos2 = tfm_tok_lookup((const unsigned char *)"<|endoftext|>", 13);
    size_t o = 0; out[0] = '\0';
    int recent[64], nrec = 0, pos = n;
    tfm_rng ^= (uint64_t)time(NULL);
    for (int s = 0; s < max_new && pos < T.seq; s++) {
        int t = tfm_sample(recent, nrec, temp, 1.2f);
        if (t == eos1 || t == eos2) break;
        if (o + T.toklen[t] + 1 < outsz) { memcpy(out + o, T.tok[t], T.toklen[t]); o += T.toklen[t]; out[o] = '\0'; }
        if (nrec < 64) recent[nrec++] = t; else { memmove(recent, recent + 1, 63 * sizeof(int)); recent[63] = t; }
        tfm_forward(&t, 1, pos++);
    }
    while (o > 0 && isspace((unsigned char)out[o - 1])) out[--o] = '\0';
    return 1;
}
