/*
 * Sentinel  —  a fully self-contained Small Language Model in standard C.
 *
 * No external machine-learning libraries.  Everything below — the tokenizer,
 * the embedding table, the stacked GRU layers, the matrix multiply, the
 * backprop-through-time trainer, the checkpoint format and the process-spawning
 * sub-agent layer — is implemented by hand using only the C standard library
 * (plus libm for tanh/exp/sqrt/log).
 *
 * Architecture (a real *deep* network, not a single shallow RNN):
 *
 *     token --> [embedding] --> [RNN layer 0] --> [RNN layer 1] --> ... --> [softmax] --> next char
 *                                    ^  |              ^  |
 *                                    |  v hidden state |  v hidden state  (fed back each step)
 *                                    +--+              +--+
 *
 * Because each layer keeps a hidden-state vector that is fed back on every
 * character, the model processes an arbitrarily long stream with no fixed
 * "token context window".
 *
 * Modes:
 *   ./sentinel                 train/continue training, print loss + a sample,
 *                               then read stdin: plain text -> online learning,
 *                               lines containing "TASK:" -> spawn a sub-agent.
 *   ./sentinel --agent "<t>"   run as a spawned sub-agent for task <t>.
 *   ./sentinel --train <file>  train extra epochs on an external corpus file.
 *
 * Build:  gcc -O2 -Wall -o sentinel main.c -lm
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <ctype.h>
#include <regex.h>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <dirent.h>
#include <strings.h>
#include <limits.h>
#include <signal.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <pthread.h>
#include <poll.h>
#include <errno.h>
#include <time.h>
#include <sys/time.h>
#include <stdint.h>

/* ------------------------------------------------------------------ */
/*  Hyperparameters — raise these to grow the network's capacity.      */
/*  The code below is dimension-generic, so changing them and          */
/*  recompiling is all that's needed to deepen / widen the model.      */
/* ------------------------------------------------------------------ */
/* The size knobs are -D-overridable so you can build BOTH a big model and a
 * small SLM from the same source, e.g.:
 *   gcc -O2 -mcmodel=large -o sentinel     main.c -lm                 (big, default)
 *   gcc -O2 -DHIDDEN=256 -DEMBED=64 -DNUM_LAYERS=2 -o sentinel-slm main.c -lm  (small) */
#ifndef VOCAB
#ifdef USE_BPE
#define VOCAB       1024    /* BPE: 256 byte tokens + 768 learned merges */
#else
#define VOCAB       128     /* character-level tokenizer: 7-bit ASCII   */
#endif
#endif
#if defined(USE_BPE) && (VOCAB < 257 || VOCAB > 65535)
#error "USE_BPE needs 257 <= VOCAB <= 65535 (256 byte tokens + at least one merge)"
#endif
#ifndef EMBED
#define EMBED       128     /* learned embedding dimension              */
#endif
#ifndef HIDDEN
#define HIDDEN      1792    /* hidden units per GRU layer               */
#endif
#ifndef NUM_LAYERS
#define NUM_LAYERS  3       /* stacked GRU layers (depth)               */
#endif
#ifndef SEQ_LEN
#define SEQ_LEN     32      /* BPTT unroll length                       */
#endif
#define LR          0.002   /* base learning rate (Adam)                */
#define WARMUP      200     /* linear LR warmup steps (0 -> LR) for a    */
                            /* fresh model; stabilises early training,   */
                            /* then holds constant so online learning    */
                            /* keeps working across runs.                */
#define CLIP        5.0     /* gradient clipping bound                  */
#define ADAM_B1     0.9     /* Adam first-moment decay                  */
#define ADAM_B2     0.999   /* Adam second-moment decay                 */
#define ADAM_EPS    1e-8    /* Adam epsilon                             */
/* ~58M parameters and ~1.85 GB RAM at these defaults — this is the MAX that
 * still fits under the 2 GB static-data limit, so it builds with plain gcc
 * (no -mcmodel=large). Comfortable on a 4 GB+ machine; tight on exactly 2 GB.
 * With Adam each weight carries two moment estimates, so memory is ~32
 * bytes/param (weight + gradient + m + v, all double; 16 with -DUSE_FLOAT).
 *   Past ~58M params you cross 2 GB and must add -mcmodel=large (see 'make
 *   huge' for the 101M model). Lower HIDDEN if you want more RAM headroom.
 * RAM is not the wall; CPU is: training is O(NUM_LAYERS * HIDDEN^2 * SEQ_LEN)
 * per step (~4 billion mults/step here), so a real train at this size takes
 * hours on a Pi — train on a faster box and copy sentinel.bin, or run
 * overnight. Lower HIDDEN for faster iteration. To push past ~80M params,
 * build with -DUSE_FLOAT (halves RAM, speeds matmuls). VOCAB must stay a power
 * of two in a character build (the tokenizer masks with VOCAB-1); a -DUSE_BPE
 * build takes any 257..65535. Dimension-generic otherwise. */

/* Optional weight tying (-DTIE_WEIGHTS): reuse the input embedding as the
 * output projection (a classic LM trick — the embedding gets gradient signal
 * from both the input and the output, usually improving it). It requires the
 * embedding to be hidden-width so the shapes match; no new arrays, no change
 * to the checkpoint format (the now-unused Why is just ignored). */
#ifdef TIE_WEIGHTS
# if EMBED != HIDDEN
#  error "TIE_WEIGHTS requires EMBED == HIDDEN (e.g. -DHIDDEN=256 -DEMBED=256)"
# endif
#endif

#ifdef USE_LN
#define CKPT_MAGIC  0x534C4D34u   /* "SLM4" — GRU + Adam + LayerNorm gains */
#else
#define CKPT_MAGIC  0x534C4D33u   /* "SLM3" — GRU + Adam checkpoint format */
#endif
#ifndef CKPT_PATH
#define CKPT_PATH   "sentinel.bin"
#endif
#ifndef CKPT_EVERY
#define CKPT_EVERY  2000    /* auto-save every N iters of a long training run, */
#endif                      /* so an interrupted multi-hour train isn't lost   */
#define VERSION     "0.6.0"
/* Optional build flags (all default OFF; the shipped model is unchanged):
 *   -DUSE_LN        LayerNorm on the GRU gate pre-activations (faster/steadier
 *                   convergence; adds a learnable gain gln, reuses bg as beta).
 *   -DTIE_WEIGHTS   tie the output projection to the input embedding (needs
 *                   EMBED==HIDDEN). Both are gradient-checked (--gradcheck).
 *   -DUSE_FLOAT     compute in 32-bit float instead of double: half the RAM
 *                   and SIMD-friendly kernels (roughly 2x faster training).
 *                   The checkpoint format is unchanged (tensors are still
 *                   stored as doubles), so float and double builds load each
 *                   other's checkpoints. --gradcheck needs a double build.
 *   -DUSE_BPE       byte-level BPE tokens instead of characters: each step
 *                   covers more text (~2.5 chars/token at 1024 tokens, ~3.5
 *                   at 4096 on the CVE/chat mix). VOCAB is then the token count
 *                   (default 1024 = 256 bytes + 768 merges). The merges come
 *                   from BPE_PATH (default "sentinel.bpe"), made with
 *                   `--bpe-train OUT.bpe N FILE...`; the checkpoint records a
 *                   hash of it and refuses any other tokenizer. */

/* Scalar type of every model tensor, gradient, Adam moment and activation.
 * Loss sums, the learning-rate schedule and the PRNG stay double. */
#ifdef USE_FLOAT
typedef float real;
#define r_exp   expf
#define r_tanh  tanhf
#define r_sqrt  sqrtf
#else
typedef double real;
#define r_exp   exp
#define r_tanh  tanh
#define r_sqrt  sqrt
#endif

/* ------------------------------------------------------------------ */
/*  Parameters — a stacked GRU (gated recurrent unit) network.         */
/*                                                                     */
/*  Each layer has three gates: z (update), r (reset), n (candidate).  */
/*  Per gate there is an input weight Wg, a recurrent weight Ug and a   */
/*  bias bg.  Gates let the layer keep or forget hidden state, which    */
/*  fixes the vanishing-gradient problem of a plain tanh RNN and lets   */
/*  depth + long sequences actually help.                              */
/*  EMBED <= HIDDEN, so layer-0 input is zero-padded up to HIDDEN and   */
/*  every weight matrix shares a uniform HIDDEN-wide stride.            */
/* ------------------------------------------------------------------ */
enum { GZ = 0, GR = 1, GN = 2, NGATE = 3 };       /* update / reset / candidate */

static real Wemb[VOCAB][EMBED];                          /* embedding table */
static real Wg  [NUM_LAYERS][NGATE][HIDDEN][HIDDEN];     /* input  -> gate  */
static real Ug  [NUM_LAYERS][NGATE][HIDDEN][HIDDEN];     /* hidden -> gate  */
static real bg  [NUM_LAYERS][NGATE][HIDDEN];             /* gate bias       */
static real Why [VOCAB][HIDDEN];                          /* hidden -> output*/
static real by  [VOCAB];                                  /* output bias     */

static real dWemb[VOCAB][EMBED];
static real dWg  [NUM_LAYERS][NGATE][HIDDEN][HIDDEN];
static real dUg  [NUM_LAYERS][NGATE][HIDDEN][HIDDEN];
static real dbg  [NUM_LAYERS][NGATE][HIDDEN];
static real dWhy [VOCAB][HIDDEN];
static real dby  [VOCAB];

/* Adam first-moment (m) and second-moment (v) estimates per weight. */
static real mWemb[VOCAB][EMBED];
static real mWg  [NUM_LAYERS][NGATE][HIDDEN][HIDDEN];
static real mUg  [NUM_LAYERS][NGATE][HIDDEN][HIDDEN];
static real mbg  [NUM_LAYERS][NGATE][HIDDEN];
static real mWhy [VOCAB][HIDDEN];
static real mby  [VOCAB];

static real vWemb[VOCAB][EMBED];
static real vWg  [NUM_LAYERS][NGATE][HIDDEN][HIDDEN];
static real vUg  [NUM_LAYERS][NGATE][HIDDEN][HIDDEN];
static real vbg  [NUM_LAYERS][NGATE][HIDDEN];
static real vWhy [VOCAB][HIDDEN];
static real vby  [VOCAB];

#ifdef USE_LN
/* LayerNorm gain (gamma) per gate channel; the existing bg acts as the beta
 * (post-norm shift). Added when built with -DUSE_LN. */
static real gln [NUM_LAYERS][NGATE][HIDDEN];
static real dgln[NUM_LAYERS][NGATE][HIDDEN];
static real mgln[NUM_LAYERS][NGATE][HIDDEN];
static real vgln[NUM_LAYERS][NGATE][HIDDEN];
#endif

static long g_adam_t = 0;   /* Adam timestep, for bias correction */
static double g_lr = LR;    /* effective learning rate (override via SLM_LR) */
/* Optional cosine schedule over one training run (SLM_LR_DECAY=cosine): the
 * rate glides from g_lr down to 10% of it, big steps first, fine steps last. */
static long g_sched_pos = 0, g_sched_len = 0;
static double g_wd = 0.0;   /* decoupled weight decay (AdamW); enable via SLM_WD */
static int  g_defer_adam = 0;  /* when set, train_step computes grads but skips Adam
                                * (used by quantization-aware training) */

/* Per-timestep activation cache used by backprop-through-time. */
static int    g_in [SEQ_LEN];
static real g_emb[SEQ_LEN][EMBED];
static real g_h  [NUM_LAYERS][SEQ_LEN + 1][HIDDEN];  /* [l][0] = carried state */
static real g_z  [NUM_LAYERS][SEQ_LEN][HIDDEN];      /* update gate           */
static real g_r  [NUM_LAYERS][SEQ_LEN][HIDDEN];      /* reset  gate           */
static real g_n  [NUM_LAYERS][SEQ_LEN][HIDDEN];      /* candidate state       */
static real g_hr [NUM_LAYERS][SEQ_LEN][HIDDEN];      /* r (.) h_prev          */
static real g_y  [SEQ_LEN][VOCAB];
static real g_p  [SEQ_LEN][VOCAB];
#ifdef USE_LN
static real g_ln_nhat[NUM_LAYERS][NGATE][SEQ_LEN][HIDDEN];  /* normalized pre-act */
static real g_ln_rstd[NUM_LAYERS][NGATE][SEQ_LEN];          /* 1/std per gate/step */
#endif

/* ------------------------------------------------------------------ */
/*  Deterministic PRNG so the "static" default weights are reproducible.*/
/* ------------------------------------------------------------------ */
static unsigned long long rng_state = 0x9E3779B97F4A7C15ULL;
static double rnd_uniform(double lo, double hi) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    double u = (double)(rng_state >> 11) / (double)(1ULL << 53);
    return lo + u * (hi - lo);
}

/* ------------------------------------------------------------------ */
/*  Manual matrix * vector:  out[i] = sum_j M[i][j] * v[j].            */
/*  Hand written — this is the core linear-algebra primitive, used for */
/*  every layer at every timestep.  No BLAS, no libraries.             */
/* ------------------------------------------------------------------ */
/* ------------------------------------------------------------------ */
/*  Multi-core: a tiny pthread pool. Each kernel splits its rows (or    */
/*  columns) across cores, and every output element is still summed in  */
/*  exactly the same order as a single-core loop, so training is        */
/*  bit-identical for any thread count. SLM_THREADS=n sets the number   */
/*  of threads (default: every core; 1 = single-core).                  */
/* ------------------------------------------------------------------ */
#define MAX_THREADS  64
#define PAR_MIN_WORK 131072.0  /* multiply-adds below which threading costs more than it saves */
typedef void (*range_fn)(void *ctx, int lo, int hi);

static int             g_nthreads = 0;     /* 0 = pool not started yet */
static pid_t           g_pool_pid = 0;     /* forked sub-agents run single-core */
static pthread_mutex_t g_pool_mu   = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_pool_go   = PTHREAD_COND_INITIALIZER;
static pthread_cond_t  g_pool_done = PTHREAD_COND_INITIALIZER;
static range_fn        g_job_fn;
static void           *g_job_ctx;
static int             g_job_n, g_job_left;
static long            g_job_gen = 0;

static void chunk(int n, int part, int parts, int *lo, int *hi) {
    *lo = (int)((long long)n * part / parts);
    *hi = (int)((long long)n * (part + 1) / parts);
}

static void *pool_worker(void *arg) {
    int id = (int)(intptr_t)arg;
    long seen = 0;
    pthread_mutex_lock(&g_pool_mu);
    for (;;) {
        while (g_job_gen == seen) pthread_cond_wait(&g_pool_go, &g_pool_mu);
        seen = g_job_gen;
        range_fn fn = g_job_fn; void *ctx = g_job_ctx; int n = g_job_n;
        pthread_mutex_unlock(&g_pool_mu);
        int lo, hi;
        chunk(n, id, g_nthreads, &lo, &hi);
        if (lo < hi) fn(ctx, lo, hi);
        pthread_mutex_lock(&g_pool_mu);
        if (--g_job_left == 0) pthread_cond_signal(&g_pool_done);
    }
    return NULL;
}

/* Threads usable right now: starts the pool on first use; a forked child
 * (sub-agent) has no pool threads, so it runs single-core. */
static int pool_threads(void) {
    if (g_nthreads == 0) {
        long n = sysconf(_SC_NPROCESSORS_ONLN);
        const char *e = getenv("SLM_THREADS");
        if (e && atoi(e) > 0) n = atoi(e);
        if (n < 1) n = 1;
        if (n > MAX_THREADS) n = MAX_THREADS;
        g_nthreads = (int)n;
        g_pool_pid = getpid();
        pthread_attr_t a;
        pthread_attr_init(&a);
        pthread_attr_setstacksize(&a, (size_t)8 << 20);   /* kernels keep HIDDEN-sized scratch on the stack */
        for (int i = 1; i < g_nthreads; i++) {
            pthread_t t;
            if (pthread_create(&t, &a, pool_worker, (void *)(intptr_t)i) != 0) { g_nthreads = i; break; }
            pthread_detach(t);
        }
        pthread_attr_destroy(&a);
    }
    return getpid() == g_pool_pid ? g_nthreads : 1;
}

/* Run fn over [0,n) split across the pool; small jobs stay on this thread. */
static void parallel_for(int n, double work, range_fn fn, void *ctx) {
    if (work < PAR_MIN_WORK || pool_threads() <= 1) { fn(ctx, 0, n); return; }
    pthread_mutex_lock(&g_pool_mu);
    g_job_fn = fn; g_job_ctx = ctx; g_job_n = n;
    g_job_left = g_nthreads - 1;
    g_job_gen++;
    pthread_cond_broadcast(&g_pool_go);
    pthread_mutex_unlock(&g_pool_mu);
    int lo, hi;
    chunk(n, 0, g_nthreads, &lo, &hi);
    if (lo < hi) fn(ctx, lo, hi);
    pthread_mutex_lock(&g_pool_mu);
    while (g_job_left > 0) pthread_cond_wait(&g_pool_done, &g_pool_mu);
    pthread_mutex_unlock(&g_pool_mu);
}

/* The two inner kernels everything hot is built from: a dot product and
 * y += a*x. The double build keeps the plain loops (sums added strictly in
 * index order, exactly as before). The float build uses explicit SIMD
 * vectors (GCC/Clang vector extension: SSE/NEON, or AVX when enabled)
 * with several partial sums; the summation order is still fixed, so results
 * remain identical for any thread count. */
#ifdef USE_FLOAT
/* VL float lanes per vector: one native register (8 with AVX, else 4 with
 * SSE/NEON); wider generic vectors get split badly without the ISA. */
#if defined(__AVX__)
#define VL 8
#else
#define VL 4
#endif
typedef float vf __attribute__((vector_size(VL * sizeof(float))));
/* same vector, but allowed at any float-aligned address (unaligned load/store) */
typedef float vfu __attribute__((vector_size(VL * sizeof(float)), aligned(sizeof(float)), may_alias));
#define VLD(v, p) ((v) = *(const vfu *)(p))
#define VST(p, v) (*(vfu *)(p) = (v))
static inline real dot(const real *a, const real *b, int n) {
    vf s0 = {0}, s1 = {0}, s2 = {0}, s3 = {0}, x, y;
    int j = 0;
    for (; j + 4 * VL <= n; j += 4 * VL) {
        VLD(x, a + j);          VLD(y, b + j);          s0 += x * y;
        VLD(x, a + j + VL);     VLD(y, b + j + VL);     s1 += x * y;
        VLD(x, a + j + 2 * VL); VLD(y, b + j + 2 * VL); s2 += x * y;
        VLD(x, a + j + 3 * VL); VLD(y, b + j + 3 * VL); s3 += x * y;
    }
    for (; j + VL <= n; j += VL) { VLD(x, a + j); VLD(y, b + j); s0 += x * y; }
    s0 += s1; s2 += s3; s0 += s2;
    real acc = 0.0f;
    for (int k = 0; k < VL; k++) acc += s0[k];
    for (; j < n; j++) acc += a[j] * b[j];
    return acc;
}
static inline void axpy(real *y, real a, const real *x, int n) {
    vf va, vx, vy;
    for (int k = 0; k < VL; k++) va[k] = a;
    int j = 0;
    for (; j + VL <= n; j += VL) { VLD(vx, x + j); VLD(vy, y + j); vy += va * vx; VST(y + j, vy); }
    for (; j < n; j++) y[j] += a * x[j];
}
#else
static inline real dot(const real *a, const real *b, int n) {
    real acc = 0.0;
    for (int j = 0; j < n; j++) acc += a[j] * b[j];
    return acc;
}
static inline void axpy(real *y, real a, const real *x, int n) {
    for (int j = 0; j < n; j++) y[j] += a * x[j];
}
#endif

/* o1 = M1*v1 and (optionally) o2 = M2*v2, both rows x cols, in one pass. */
typedef struct { real *o1; const real *m1, *v1; real *o2; const real *m2, *v2; int cols; } MatvecJob;
static void matvec_rows(void *p, int lo, int hi) {
    const MatvecJob *jb = p;
    for (int i = lo; i < hi; i++) {
        jb->o1[i] = dot(jb->m1 + (size_t)i * jb->cols, jb->v1, jb->cols);
        if (jb->m2) jb->o2[i] = dot(jb->m2 + (size_t)i * jb->cols, jb->v2, jb->cols);
    }
}
static void matvec2(real *o1, const real *m1, const real *v1,
                    real *o2, const real *m2, const real *v2, int rows, int cols) {
    MatvecJob jb = { o1, m1, v1, o2, m2, v2, cols };
    parallel_for(rows, (double)rows * cols * (m2 ? 2 : 1), matvec_rows, &jb);
}
static void matvec(real *out, const real *M, const real *v,
                   int rows, int cols) {
    matvec2(out, M, v, NULL, NULL, NULL, rows, cols);
}

/* Numerically stable softmax over n logits. */
static void softmax(real *p, const real *x, int n) {
    real mx = x[0];
    for (int i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    real sum = 0.0;
    for (int i = 0; i < n; i++) { p[i] = r_exp(x[i] - mx); sum += p[i]; }
    real inv = (real)1 / sum;
    for (int i = 0; i < n; i++) p[i] *= inv;
}

/* Logistic sigmoid, used by the GRU update/reset gates.  Branch on sign so a
 * large-magnitude input never overflows exp() (avoids a spurious FP flag). */
static real sigmoid(real x) {
    if (x >= 0) return (real)1 / ((real)1 + r_exp(-x));
    real e = r_exp(x);
    return e / ((real)1 + e);
}

/* ------------------------------------------------------------------ */
/*  Weight initialisation (fixed seed -> reproducible static weights). */
/* ------------------------------------------------------------------ */
static void init_weights(void) {
    rng_state = 0x9E3779B97F4A7C15ULL;
    /* Xavier-ish scale keeps gate pre-activations sane at this width. */
    double s = 1.0 / sqrt((double)HIDDEN);
    for (int t = 0; t < VOCAB; t++)
        for (int j = 0; j < EMBED; j++)
            Wemb[t][j] = rnd_uniform(-0.1, 0.1);
    for (int l = 0; l < NUM_LAYERS; l++) {
        for (int gt = 0; gt < NGATE; gt++) {
            for (int i = 0; i < HIDDEN; i++) {
                for (int j = 0; j < HIDDEN; j++) {
                    Wg[l][gt][i][j] = rnd_uniform(-s, s);
                    Ug[l][gt][i][j] = rnd_uniform(-s, s);
                }
                bg[l][gt][i] = 0.0;
            }
        }
    }
    for (int i = 0; i < VOCAB; i++) {
        for (int j = 0; j < HIDDEN; j++) Why[i][j] = rnd_uniform(-0.1, 0.1);
        by[i] = 0.0;
    }
    memset(mWemb, 0, sizeof mWemb); memset(mWg, 0, sizeof mWg);
    memset(mUg, 0, sizeof mUg);     memset(mbg, 0, sizeof mbg);
    memset(mWhy, 0, sizeof mWhy);   memset(mby, 0, sizeof mby);
    memset(vWemb, 0, sizeof vWemb); memset(vWg, 0, sizeof vWg);
    memset(vUg, 0, sizeof vUg);     memset(vbg, 0, sizeof vbg);
    memset(vWhy, 0, sizeof vWhy);   memset(vby, 0, sizeof vby);
#ifdef USE_LN
    for (int l = 0; l < NUM_LAYERS; l++)
        for (int gt = 0; gt < NGATE; gt++)
            for (int i = 0; i < HIDDEN; i++) gln[l][gt][i] = 1.0;   /* identity scale */
    memset(mgln, 0, sizeof mgln); memset(vgln, 0, sizeof vgln);
#endif
    g_adam_t = 0;
}

/* ------------------------------------------------------------------ */
/*  One BPTT step over a SEQ_LEN window.  Returns the cross-entropy    */
/*  loss; updates weights in place (Adam) and carries hidden state.    */
/* ------------------------------------------------------------------ */
/* Adam update with bias correction.  bc1 = 1-B1^t, bc2 = 1-B2^t are passed in
 * so they're computed once per step, not once per weight. */
typedef struct { real *p, *g, *m, *v; double bc1, bc2, lr; } AdamJob;
static void adam_range(void *ctx, int lo, int hi);
static void adam(real *p, real *g, real *m, real *v, int n,
                 double bc1, double bc2, double lr) {
    AdamJob jb = { p, g, m, v, bc1, bc2, lr };
    parallel_for(n, (double)n * 8, adam_range, &jb);
}
static void adam_range(void *ctx, int lo, int hi) {
    const AdamJob *jb = ctx;
    real *restrict p = jb->p, *restrict m = jb->m, *restrict v = jb->v;
    const real *restrict g = jb->g;
    /* constants in the working precision, so the float build stays in float */
    const real bc1 = (real)jb->bc1, bc2 = (real)jb->bc2, lr = (real)jb->lr, wd = (real)g_wd;
    const real clip = (real)CLIP, eps = (real)ADAM_EPS;
    const real b1 = (real)ADAM_B1, b1c = (real)(1.0 - ADAM_B1);
    const real b2 = (real)ADAM_B2, b2c = (real)(1.0 - ADAM_B2);
    int i = lo;
#ifdef USE_FLOAT
    /* SIMD body: per element the very same operations as the scalar loop
     * below (only sqrt goes lane by lane), so results don't depend on where
     * a thread's range starts. */
    typedef int vi __attribute__((vector_size(sizeof(vf))));
    vf vclip, vnclip, vb1, vb1c, vb2, vb2c, vbc1, vbc2, vlr, veps, vwd;
    for (int k = 0; k < VL; k++) {
        vclip[k] = clip; vnclip[k] = -clip; vb1[k] = b1; vb1c[k] = b1c; vb2[k] = b2;
        vb2c[k] = b2c; vbc1[k] = bc1; vbc2[k] = bc2; vlr[k] = lr; veps[k] = eps; vwd[k] = wd;
    }
    for (; i + VL <= hi; i += VL) {
        vf gr, mm, vv, pp, sq = { 0 };
        VLD(gr, g + i);
        vi hi_ = gr > vclip, lo_ = gr < vnclip;
        gr = (vf)(((vi)gr & ~hi_) | ((vi)vclip & hi_));
        gr = (vf)(((vi)gr & ~lo_) | ((vi)vnclip & lo_));
        VLD(mm, m + i); mm = vb1 * mm + vb1c * gr; VST(m + i, mm);
        VLD(vv, v + i); vv = vb2 * vv + vb2c * gr * gr; VST(v + i, vv);
        vf mhat = mm / vbc1, vhat = vv / vbc2;
        for (int k = 0; k < VL; k++) sq[k] = r_sqrt(vhat[k]);
        VLD(pp, p + i);
        pp -= vlr * mhat / (sq + veps);
        if (wd > 0) pp -= vlr * vwd * pp;
        VST(p + i, pp);
    }
#endif
    for (; i < hi; i++) {
        real grad = g[i];
        if (grad >  clip) grad =  clip;
        if (grad < -clip) grad = -clip;
        m[i] = b1 * m[i] + b1c * grad;
        v[i] = b2 * v[i] + b2c * grad * grad;
        real mhat = m[i] / bc1;
        real vhat = v[i] / bc2;
        p[i] -= lr * mhat / (r_sqrt(vhat) + eps);
        if (wd > 0) p[i] -= lr * wd * p[i];   /* AdamW decoupled weight decay */
    }
}

/* Backprop one GRU gate: accumulate dWg/dUg/dbg, add input grad into dxin,
 * and return the recurrent grad drec = Ug^T * d (gradient w.r.t. the gate's
 * recurrent input vector). */
typedef struct { int l, gt; const real *d, *xin, *rec; real *dxin, *drec; } GateJob;
/* One thread's share: weight-grad rows [lo,hi) and input-grad columns [lo,hi).
 * The column sums walk the weight rows contiguously, but each sum still adds
 * its terms in row order i = 0..HIDDEN-1, as the plain column loop does. */
static void gate_backward_range(void *ctx, int lo, int hi) {
    const GateJob *jb = ctx;
    int l = jb->l, gt = jb->gt;
    const real *d = jb->d, *xin = jb->xin, *rec = jb->rec;
    for (int i = lo; i < hi; i++) {
        real di = d[i];
#ifndef USE_LN
        dbg[l][gt][i] += di;        /* with LN the bias grad is handled post-norm */
#endif
        axpy(&dWg[l][gt][i][0], di, xin, HIDDEN);
        axpy(&dUg[l][gt][i][0], di, rec, HIDDEN);
    }
    real sx[HIDDEN], sr[HIDDEN];
    for (int j = lo; j < hi; j++) { sx[j] = 0.0; sr[j] = 0.0; }
    for (int i = 0; i < HIDDEN; i++) {
        real di = d[i];
        axpy(sx + lo, di, &Wg[l][gt][i][lo], hi - lo);
        axpy(sr + lo, di, &Ug[l][gt][i][lo], hi - lo);
    }
    for (int j = lo; j < hi; j++) { jb->dxin[j] += sx[j]; jb->drec[j] = sr[j]; }
}
static void gate_backward(int l, int gt, const real *d, const real *xin,
                          const real *rec, real *dxin, real *drec) {
    GateJob jb = { l, gt, d, xin, rec, dxin, drec };
    parallel_for(HIDDEN, 4.0 * HIDDEN * HIDDEN, gate_backward_range, &jb);
}

/* Apply one Adam step to every parameter from the accumulated gradients.
 * Split out of train_step so quantization-aware training can run the
 * forward/backward on quantized weights but apply Adam to the latent ones. */
static void apply_adam(void) {
    g_adam_t++;
    double bc1 = 1.0 - pow(ADAM_B1, (double)g_adam_t);
    double bc2 = 1.0 - pow(ADAM_B2, (double)g_adam_t);
    /* linear warmup for a fresh model (g_adam_t small); a resumed checkpoint
     * has a large g_adam_t, so it trains at full LR immediately. */
    double lr = (g_adam_t < WARMUP) ? g_lr * (double)g_adam_t / (double)WARMUP : g_lr;
    if (g_sched_len > 0)
        lr *= 0.1 + 0.9 * 0.5 * (1.0 + cos(3.14159265358979 * (double)g_sched_pos / (double)g_sched_len));
    adam(&Wemb[0][0], &dWemb[0][0], &mWemb[0][0], &vWemb[0][0], VOCAB * EMBED, bc1, bc2, lr);
    adam(&Why[0][0],  &dWhy[0][0],  &mWhy[0][0],  &vWhy[0][0],  VOCAB * HIDDEN, bc1, bc2, lr);
    double wd = g_wd;       /* decay applies to weight matrices only: biases and */
    g_wd = 0.0;             /* LayerNorm gains (which rest at 1, not 0) are exempt */
    adam(by, dby, mby, vby, VOCAB, bc1, bc2, lr);
    g_wd = wd;
    for (int l = 0; l < NUM_LAYERS; l++) {
        adam(&Wg[l][0][0][0], &dWg[l][0][0][0], &mWg[l][0][0][0], &vWg[l][0][0][0],
             NGATE * HIDDEN * HIDDEN, bc1, bc2, lr);
        adam(&Ug[l][0][0][0], &dUg[l][0][0][0], &mUg[l][0][0][0], &vUg[l][0][0][0],
             NGATE * HIDDEN * HIDDEN, bc1, bc2, lr);
        g_wd = 0.0;
        adam(&bg[l][0][0], &dbg[l][0][0], &mbg[l][0][0], &vbg[l][0][0], NGATE * HIDDEN, bc1, bc2, lr);
        g_wd = wd;
    }
#ifdef USE_LN
    g_wd = 0.0;
    adam(&gln[0][0][0], &dgln[0][0][0], &mgln[0][0][0], &vgln[0][0][0],
         NUM_LAYERS * NGATE * HIDDEN, bc1, bc2, lr);
    g_wd = wd;
#endif
}

#ifdef USE_LN
/* LayerNorm over a HIDDEN vector. Fills nhat=(v-μ)/σ, returns rstd=1/σ.
 * The O(HIDDEN) mean/variance sums stay double in every build (cheap). */
static real ln_forward(const real *v, real *nhat) {
    double mu = 0.0;
    for (int i = 0; i < HIDDEN; i++) mu += v[i];
    mu /= HIDDEN;
    double var = 0.0;
    for (int i = 0; i < HIDDEN; i++) { double d = v[i] - mu; var += d * d; }
    var /= HIDDEN;
    double rstd = 1.0 / sqrt(var + 1e-5);
    for (int i = 0; i < HIDDEN; i++) nhat[i] = (real)((v[i] - mu) * rstd);
    return (real)rstd;
}
/* LayerNorm backward: given dnhat and cached nhat/rstd, fill dv (grad wrt v). */
static void ln_backward(const real *dnhat, const real *nhat, real rstd, real *dv) {
    double m1 = 0.0, m2 = 0.0;
    for (int i = 0; i < HIDDEN; i++) { m1 += dnhat[i]; m2 += dnhat[i] * nhat[i]; }
    m1 /= HIDDEN; m2 /= HIDDEN;
    for (int i = 0; i < HIDDEN; i++) dv[i] = rstd * (dnhat[i] - m1 - nhat[i] * m2);
}
/* Turn d_a (grad wrt the post-norm activation a=γ⊙nhat+β) into dpre (grad wrt
 * the pre-norm vector), accumulating the β (bg) and γ (gln) gradients. */
static void ln_gate_back(int l, int gt, int t, const real *da, real *dpre) {
    real dnhat[HIDDEN];
    const real *nhat = g_ln_nhat[l][gt][t];
    for (int i = 0; i < HIDDEN; i++) {
        dbg[l][gt][i]  += da[i];
        dgln[l][gt][i] += da[i] * nhat[i];
        dnhat[i] = da[i] * gln[l][gt][i];
    }
    ln_backward(dnhat, nhat, g_ln_rstd[l][gt][t], dpre);
}
#endif

/* Output-layer backward for hidden columns [lo,hi): the weight-grad columns
 * and dh += W^T dy (summed in vocab order i = 0..VOCAB-1, as before). */
typedef struct { const real *dy, *top; real *dh; } OutJob;
static void out_backward_range(void *ctx, int lo, int hi) {
    const OutJob *jb = ctx;
    real s[HIDDEN];
    for (int j = lo; j < hi; j++) s[j] = 0.0;
    for (int i = 0; i < VOCAB; i++) {
        real dyi = jb->dy[i];
#ifdef TIE_WEIGHTS
        real *wr = &dWemb[i][0];   /* output grad flows into the embedding */
        const real *w = &Wemb[i][0];
#else
        real *wr = &dWhy[i][0];
        const real *w = &Why[i][0];
#endif
        axpy(wr + lo, dyi, jb->top + lo, hi - lo);
        axpy(s + lo, dyi, w + lo, hi - lo);
    }
    for (int j = lo; j < hi; j++) jb->dh[j] += s[j];
}

static double train_step(const int *inputs, const int *targets,
                         real hprev[NUM_LAYERS][HIDDEN]) {
    /* ---- forward ---- */
    for (int l = 0; l < NUM_LAYERS; l++)
        for (int i = 0; i < HIDDEN; i++) g_h[l][0][i] = hprev[l][i];

    double loss = 0.0;
    real xin[HIDDEN], wx[HIDDEN], uh[HIDDEN];
#ifdef USE_LN
    real pre[HIDDEN];
#endif
    for (int t = 0; t < SEQ_LEN; t++) {
        int tok = inputs[t];
        g_in[t] = tok;
        for (int j = 0; j < EMBED; j++) g_emb[t][j] = Wemb[tok][j];

        for (int l = 0; l < NUM_LAYERS; l++) {
            const real *hp = g_h[l][t];
            if (l == 0) {
                for (int j = 0; j < EMBED;  j++) xin[j] = g_emb[t][j];
                for (int j = EMBED; j < HIDDEN; j++) xin[j] = 0.0;
            } else {
                for (int j = 0; j < HIDDEN; j++) xin[j] = g_h[l - 1][t + 1][j];
            }
            /* update gate z */
            matvec2(wx, &Wg[l][GZ][0][0], xin, uh, &Ug[l][GZ][0][0], hp, HIDDEN, HIDDEN);
#ifdef USE_LN
            for (int i = 0; i < HIDDEN; i++) pre[i] = wx[i] + uh[i];
            g_ln_rstd[l][GZ][t] = ln_forward(pre, g_ln_nhat[l][GZ][t]);
            for (int i = 0; i < HIDDEN; i++)
                g_z[l][t][i] = sigmoid(gln[l][GZ][i] * g_ln_nhat[l][GZ][t][i] + bg[l][GZ][i]);
#else
            for (int i = 0; i < HIDDEN; i++)
                g_z[l][t][i] = sigmoid(wx[i] + uh[i] + bg[l][GZ][i]);
#endif
            /* reset gate r */
            matvec2(wx, &Wg[l][GR][0][0], xin, uh, &Ug[l][GR][0][0], hp, HIDDEN, HIDDEN);
#ifdef USE_LN
            for (int i = 0; i < HIDDEN; i++) pre[i] = wx[i] + uh[i];
            g_ln_rstd[l][GR][t] = ln_forward(pre, g_ln_nhat[l][GR][t]);
            for (int i = 0; i < HIDDEN; i++)
                g_r[l][t][i] = sigmoid(gln[l][GR][i] * g_ln_nhat[l][GR][t][i] + bg[l][GR][i]);
#else
            for (int i = 0; i < HIDDEN; i++)
                g_r[l][t][i] = sigmoid(wx[i] + uh[i] + bg[l][GR][i]);
#endif
            /* candidate n with reset-gated hidden: hr = r (.) h_prev */
            for (int i = 0; i < HIDDEN; i++) g_hr[l][t][i] = g_r[l][t][i] * hp[i];
            matvec2(wx, &Wg[l][GN][0][0], xin, uh, &Ug[l][GN][0][0], g_hr[l][t], HIDDEN, HIDDEN);
#ifdef USE_LN
            for (int i = 0; i < HIDDEN; i++) pre[i] = wx[i] + uh[i];
            g_ln_rstd[l][GN][t] = ln_forward(pre, g_ln_nhat[l][GN][t]);
            for (int i = 0; i < HIDDEN; i++)
                g_n[l][t][i] = r_tanh(gln[l][GN][i] * g_ln_nhat[l][GN][t][i] + bg[l][GN][i]);
#else
            for (int i = 0; i < HIDDEN; i++)
                g_n[l][t][i] = r_tanh(wx[i] + uh[i] + bg[l][GN][i]);
#endif
            /* new hidden: h = (1 - z) (.) n + z (.) h_prev */
            for (int i = 0; i < HIDDEN; i++)
                g_h[l][t + 1][i] = (1.0 - g_z[l][t][i]) * g_n[l][t][i]
                                   + g_z[l][t][i] * hp[i];
        }
#ifdef TIE_WEIGHTS
        matvec(g_y[t], &Wemb[0][0], g_h[NUM_LAYERS - 1][t + 1], VOCAB, HIDDEN);
#else
        matvec(g_y[t], &Why[0][0], g_h[NUM_LAYERS - 1][t + 1], VOCAB, HIDDEN);
#endif
        for (int i = 0; i < VOCAB; i++) g_y[t][i] += by[i];
        softmax(g_p[t], g_y[t], VOCAB);
        loss += -log(g_p[t][targets[t]] + 1e-12);
    }

    /* ---- backward (through depth and time) ---- */
    memset(dWemb, 0, sizeof dWemb); memset(dWg, 0, sizeof dWg);
    memset(dUg, 0, sizeof dUg);     memset(dbg, 0, sizeof dbg);
    memset(dWhy, 0, sizeof dWhy);   memset(dby, 0, sizeof dby);
#ifdef USE_LN
    memset(dgln, 0, sizeof dgln);
#endif

    real dh_next[NUM_LAYERS][HIDDEN];
    memset(dh_next, 0, sizeof dh_next);

    for (int t = SEQ_LEN - 1; t >= 0; t--) {
        real dy[VOCAB];
        for (int i = 0; i < VOCAB; i++) dy[i] = g_p[t][i];
        dy[targets[t]] -= 1.0;

        const real *top = g_h[NUM_LAYERS - 1][t + 1];
        for (int i = 0; i < VOCAB; i++) dby[i] += dy[i];

        real dhtot[NUM_LAYERS][HIDDEN];
        for (int l = 0; l < NUM_LAYERS; l++)
            for (int i = 0; i < HIDDEN; i++) dhtot[l][i] = dh_next[l][i];
        OutJob oj = { dy, top, dhtot[NUM_LAYERS - 1] };
        parallel_for(HIDDEN, 2.0 * VOCAB * HIDDEN, out_backward_range, &oj);

        for (int l = NUM_LAYERS - 1; l >= 0; l--) {
            const real *hp = g_h[l][t];
            const real *z  = g_z[l][t];
            const real *r  = g_r[l][t];
            const real *nn = g_n[l][t];
            const real *hr = g_hr[l][t];
            real *dh = dhtot[l];

            if (l == 0) {
                for (int j = 0; j < EMBED;  j++) xin[j] = g_emb[t][j];
                for (int j = EMBED; j < HIDDEN; j++) xin[j] = 0.0;
            } else {
                for (int j = 0; j < HIDDEN; j++) xin[j] = g_h[l - 1][t + 1][j];
            }

            real dn[HIDDEN], dz[HIDDEN], dhp[HIDDEN];
            real dan[HIDDEN], daz[HIDDEN], dar[HIDDEN], dr[HIDDEN];
            real dxin[HIDDEN], drec[HIDDEN];
#ifdef USE_LN
            real dpre[HIDDEN];
#endif
            for (int i = 0; i < HIDDEN; i++) {
                dn[i]   = dh[i] * (1.0 - z[i]);
                dz[i]   = dh[i] * (hp[i] - nn[i]);
                dhp[i]  = dh[i] * z[i];          /* direct h_prev path */
                dxin[i] = 0.0;
            }
            /* candidate n = tanh(Wn x + Un hr + bn) */
            for (int i = 0; i < HIDDEN; i++) dan[i] = dn[i] * (1.0 - nn[i] * nn[i]);
#ifdef USE_LN
            ln_gate_back(l, GN, t, dan, dpre);
            gate_backward(l, GN, dpre, xin, hr, dxin, drec);  /* drec = grad wrt hr */
#else
            gate_backward(l, GN, dan, xin, hr, dxin, drec);   /* drec = grad wrt hr */
#endif
            for (int i = 0; i < HIDDEN; i++) {
                dr[i]   = drec[i] * hp[i];       /* hr = r (.) h_prev */
                dhp[i] += drec[i] * r[i];
            }
            /* update gate z = sigmoid(...) */
            for (int i = 0; i < HIDDEN; i++) daz[i] = dz[i] * z[i] * (1.0 - z[i]);
#ifdef USE_LN
            ln_gate_back(l, GZ, t, daz, dpre);
            gate_backward(l, GZ, dpre, xin, hp, dxin, drec);
#else
            gate_backward(l, GZ, daz, xin, hp, dxin, drec);
#endif
            for (int i = 0; i < HIDDEN; i++) dhp[i] += drec[i];
            /* reset gate r = sigmoid(...) */
            for (int i = 0; i < HIDDEN; i++) dar[i] = dr[i] * r[i] * (1.0 - r[i]);
#ifdef USE_LN
            ln_gate_back(l, GR, t, dar, dpre);
            gate_backward(l, GR, dpre, xin, hp, dxin, drec);
#else
            gate_backward(l, GR, dar, xin, hp, dxin, drec);
#endif
            for (int i = 0; i < HIDDEN; i++) dhp[i] += drec[i];

            /* temporal gradient for t-1, and route the input gradient down */
            for (int i = 0; i < HIDDEN; i++) dh_next[l][i] = dhp[i];
            if (l == 0) {
                int tok = g_in[t];
                for (int j = 0; j < EMBED; j++) dWemb[tok][j] += dxin[j];
            } else {
                for (int j = 0; j < HIDDEN; j++) dhtot[l - 1][j] += dxin[j];
            }
        }
    }

    /* ---- Adam update (deferred during quantization-aware training) ---- */
    if (!g_defer_adam) apply_adam();

    /* carry the last hidden state forward (continuous, no context limit) */
    for (int l = 0; l < NUM_LAYERS; l++)
        for (int i = 0; i < HIDDEN; i++) hprev[l][i] = g_h[l][SEQ_LEN][i];
    return loss;
}

/* ================================================================== */
/*  Tokenizer.  Default: one token per character (byte & (VOCAB-1)).   */
/*  With -DUSE_BPE: byte-level BPE.  Tokens 0-255 are raw bytes, token  */
/*  256+i is merge i (a pair of earlier tokens).  Text is first split   */
/*  into words (a run of letters, digits, punctuation or whitespace,    */
/*  taking at most one leading space, GPT-2 style) so merges never      */
/*  cross word boundaries.  The merges file is plain text:              */
/*      sentinel-bpe 1 <N>                                              */
/*      <a> <b>          (N lines; merge i makes token 256+i)           */
/* ================================================================== */
#ifndef BPE_PATH
#define BPE_PATH "sentinel.bpe"
#endif
#define BPE_MAX_WORD   64              /* longer runs are split into 64-byte words */
#define BPE_MAX_MERGES (65535 - 256)   /* ids fit in 16 bits; 0xFFFFFFFF = empty slot */

/* 0 = whitespace, 1 = letter (or any non-ASCII byte), 2 = digit, 3 = other */
static int pt_class(unsigned char c) {
    if (c == ' ' || c == '\n' || c == '\t' || c == '\r' || c == '\v' || c == '\f') return 0;
    if (c >= 128 || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return 1;
    if (c >= '0' && c <= '9') return 2;
    return 3;
}

/* End of the pre-token word that starts at s[i]. */
static size_t pretok_end(const unsigned char *s, size_t len, size_t i) {
    size_t j = i, lim = i + BPE_MAX_WORD < len ? i + BPE_MAX_WORD : len;
    if (s[j] == ' ' && j + 1 < lim && pt_class(s[j + 1]) != 0) j++;   /* " word" */
    int k = pt_class(s[j]);
    while (j < lim && pt_class(s[j]) == k) j++;
    /* a whitespace run leaves its last space to lead the next word */
    if (k == 0 && j < len && j - i > 1 && s[j - 1] == ' ' && pt_class(s[j]) != 0) j--;
    return j;
}

/* Open-addressing map from a token pair (a<<16|b) to an int64 (a count while
 * learning merges, a merge rank while encoding). */
typedef struct { uint32_t *key; int64_t *val; size_t cap, n; } PairMap;
#define PM_EMPTY 0xFFFFFFFFu
static size_t pm_hash(uint32_t k) {
    k ^= k >> 16; k *= 0x7feb352du; k ^= k >> 15; k *= 0x846ca68bu; k ^= k >> 16;
    return k;
}
static int pm_init(PairMap *m, size_t cap) {
    m->cap = cap; m->n = 0;
    m->key = malloc(cap * sizeof *m->key);
    m->val = calloc(cap, sizeof *m->val);
    if (!m->key || !m->val) { free(m->key); free(m->val); m->key = NULL; m->val = NULL; return 0; }
    memset(m->key, 0xFF, cap * sizeof *m->key);
    return 1;
}
static void pm_free(PairMap *m) { free(m->key); free(m->val); m->key = NULL; m->val = NULL; }
/* Value slot for k, or NULL if absent (create = 0) / out of memory. The
 * pointer is only valid until the next create. */
static int64_t *pm_slot(PairMap *m, uint32_t k, int create) {
    if (create && (m->n + 1) * 2 > m->cap) {         /* keep load <= 1/2 */
        PairMap g;
        if (!pm_init(&g, m->cap * 2)) return NULL;
        for (size_t i = 0; i < m->cap; i++)
            if (m->key[i] != PM_EMPTY) {
                size_t h = pm_hash(m->key[i]) & (g.cap - 1);
                while (g.key[h] != PM_EMPTY) h = (h + 1) & (g.cap - 1);
                g.key[h] = m->key[i]; g.val[h] = m->val[i];
            }
        g.n = m->n; pm_free(m); *m = g;
    }
    size_t h = pm_hash(k) & (m->cap - 1);
    while (m->key[h] != PM_EMPTY) {
        if (m->key[h] == k) return &m->val[h];
        h = (h + 1) & (m->cap - 1);
    }
    if (!create) return NULL;
    m->key[h] = k; m->n++;
    return &m->val[h];
}
#define PAIR(a, b) (((uint32_t)(a) << 16) | (uint32_t)(b))

/* FNV-1a over 32-bit words: identifies a merges list. */
static uint32_t fnv_u32(uint32_t h, uint32_t v) {
    for (int i = 0; i < 4; i++) { h ^= (v >> (8 * i)) & 0xFFu; h *= 16777619u; }
    return h;
}
static uint32_t bpe_hash(const int *ma, const int *mb, int n) {
    uint32_t h = fnv_u32(2166136261u, (uint32_t)n);
    for (int i = 0; i < n; i++) { h = fnv_u32(h, (uint32_t)ma[i]); h = fnv_u32(h, (uint32_t)mb[i]); }
    return h ? h : 1;      /* 0 in the checkpoint header means "character model" */
}

#ifdef USE_BPE
static PairMap  g_bpe_rank;                /* pair -> merge index               */
static uint32_t g_bpe_hash = 0;            /* stored in the checkpoint header   */
static unsigned char *g_tok_pool;          /* bytes of every token, back to back */
static int g_tok_off[VOCAB], g_tok_len[VOCAB];

/* Load the merges file; 1 = ok. Every token's byte string is precomputed. */
static int bpe_load(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "tokenizer '%s' not found: this is a BPE build (-DUSE_BPE). Make one with\n"
                "  --bpe-train %s %d FILE...   or point -DBPE_PATH at an existing .bpe file\n",
                path, path, VOCAB - 256);
        return 0;
    }
    int n = -1, ver = 0, ok = 1;
    if (fscanf(f, "sentinel-bpe %d %d", &ver, &n) != 2 || ver != 1 || n < 1 || n > BPE_MAX_MERGES) {
        fprintf(stderr, "tokenizer '%s': not a sentinel-bpe v1 merges file\n", path);
        fclose(f); return 0;
    }
    if (n != VOCAB - 256) {
        fprintf(stderr, "tokenizer '%s' has %d merges (%d tokens) but this build has VOCAB=%d;\n"
                "  rebuild with -DVOCAB=%d or train a tokenizer with %d merges\n",
                path, n, 256 + n, VOCAB, 256 + n, VOCAB - 256);
        fclose(f); return 0;
    }
    int *ma = malloc(n * sizeof *ma), *mb = malloc(n * sizeof *mb);
    if (!ma || !mb || !pm_init(&g_bpe_rank, 4096)) { free(ma); free(mb); fclose(f); return 0; }
    for (int i = 0; i < n && ok; i++) {
        if (fscanf(f, "%d %d", &ma[i], &mb[i]) != 2 ||
            ma[i] < 0 || mb[i] < 0 || ma[i] >= 256 + i || mb[i] >= 256 + i) ok = 0;
        else {
            int64_t *r = pm_slot(&g_bpe_rank, PAIR(ma[i], mb[i]), 1);
            if (!r) ok = 0; else if (*r == 0) *r = i + 1;      /* rank+1; first wins */
        }
    }
    fclose(f);
    size_t total = 256;
    for (int i = 0; i < 256; i++) { g_tok_off[i] = i; g_tok_len[i] = 1; }
    for (int i = 0; ok && i < n; i++) {
        g_tok_len[256 + i] = g_tok_len[ma[i]] + g_tok_len[mb[i]];
        total += (size_t)g_tok_len[256 + i];
    }
    if (ok && !(g_tok_pool = malloc(total))) ok = 0;
    if (ok) {
        for (int i = 0; i < 256; i++) g_tok_pool[i] = (unsigned char)i;
        size_t o = 256;
        for (int i = 0; i < n; i++) {
            g_tok_off[256 + i] = (int)o;
            memcpy(g_tok_pool + o, g_tok_pool + g_tok_off[ma[i]], (size_t)g_tok_len[ma[i]]);
            memcpy(g_tok_pool + o + g_tok_len[ma[i]], g_tok_pool + g_tok_off[mb[i]], (size_t)g_tok_len[mb[i]]);
            o += (size_t)g_tok_len[256 + i];
        }
        g_bpe_hash = bpe_hash(ma, mb, n);
    } else {
        fprintf(stderr, "tokenizer '%s': bad merge line\n", path);
    }
    free(ma); free(mb);
    return ok;
}

/* Encode one pre-token word: repeatedly merge the lowest-ranked adjacent pair
 * (all its occurrences, left to right) — the order the merges were learned. */
static int bpe_encode_word(const unsigned char *w, int len, int *out) {
    int s[BPE_MAX_WORD], n = len;
    for (int i = 0; i < n; i++) s[i] = w[i];
    while (n >= 2) {
        int64_t best = INT64_MAX;
        int a = -1, b = -1, o = 0;
        for (int i = 0; i < n - 1; i++) {
            int64_t *r = pm_slot(&g_bpe_rank, PAIR(s[i], s[i + 1]), 0);
            if (r && *r < best) { best = *r; a = s[i]; b = s[i + 1]; }
        }
        if (best == INT64_MAX) break;
        int c = 256 + (int)best - 1;
        for (int i = 0; i < n; ) {
            if (i < n - 1 && s[i] == a && s[i + 1] == b) { s[o++] = c; i += 2; }
            else s[o++] = s[i++];
        }
        n = o;
    }
    memcpy(out, s, (size_t)n * sizeof *out);
    return n;
}

/* Encode len bytes into out (room for len ids); returns the token count. */
static int bpe_encode(const char *text, size_t len, int *out) {
    const unsigned char *s = (const unsigned char *)text;
    int n = 0;
    for (size_t i = 0; i < len; ) {
        size_t j = pretok_end(s, len, i);
        n += bpe_encode_word(s + i, (int)(j - i), out + n);
        i = j;
    }
    return n;
}
#define TOK_HASH        g_bpe_hash
#define BYTE_TOK(c)     ((int)(unsigned char)(c))
#define TOK_AT(ids, data, i) ((ids)[i])
#else
#define TOK_HASH        0u
#define BYTE_TOK(c)     ((unsigned char)(c) & (VOCAB - 1))
#define TOK_AT(ids, data, i) ((unsigned char)(data)[i] & (VOCAB - 1))
#endif

/* Token ids of a text, for TOK_AT. A BPE build returns a malloc'd array (the
 * caller frees it; NULL + *n = 0 if out of memory); a character build needs
 * none, returns NULL and reads the bytes themselves. */
static int *text_ids(const char *s, int len, int *n) {
#ifdef USE_BPE
    int *ids = malloc(((size_t)len + 1) * sizeof *ids);
    *n = 0;
    if (!ids) return NULL;
    *n = bpe_encode(s, (size_t)len, ids);
    int *shrunk = realloc(ids, ((size_t)*n + 1) * sizeof *ids);
    return shrunk ? shrunk : ids;
#else
    (void)s;
    *n = len;
    return NULL;
#endif
}

/* The bytes token `id` stands for. */
static int tok_text(int id, const unsigned char **p) {
#ifdef USE_BPE
    *p = g_tok_pool + g_tok_off[id];
    return g_tok_len[id];
#else
    static unsigned char b[1];
    b[0] = (unsigned char)id; *p = b;
    return 1;
#endif
}

/* ------------------------------------------------------------------ */
/*  Train on a text buffer for a number of iterations.                 */
/* ------------------------------------------------------------------ */
static int save_model(const char *path);    /* defined below; used for auto-save */

static void train(const char *data, int data_len, int iters, int verbose) {
    int ntok;
    int *ids = text_ids(data, data_len, &ntok);
    if (ntok < SEQ_LEN + 1) { free(ids); return; }
#ifdef USE_BPE
    double cpt = (double)data_len / ntok;            /* chars per token */
    if (verbose)
        printf("BPE: %d bytes -> %d tokens (%.2f chars/token)\n", data_len, ntok, cpt);
#endif
    real hprev[NUM_LAYERS][HIDDEN];
    memset(hprev, 0, sizeof hprev);
    int p = 0;
    double ema = 0.0, corr = 1.0, smooth = 0.0;   /* bias-corrected running mean, ~100-iter window */
    int inputs[SEQ_LEN], targets[SEQ_LEN];

    { const char *d = getenv("SLM_LR_DECAY");
      g_sched_len = (d && strcmp(d, "cosine") == 0) ? iters : 0; }
    for (int it = 0; it < iters; it++) {
        g_sched_pos = it;
        if (p + SEQ_LEN + 1 >= ntok) { p = 0; memset(hprev, 0, sizeof hprev); }
        for (int k = 0; k < SEQ_LEN; k++) {
            inputs[k]  = TOK_AT(ids, data, p + k);
            targets[k] = TOK_AT(ids, data, p + k + 1);
        }
        double loss = train_step(inputs, targets, hprev);
        double per_char = loss / SEQ_LEN;
        ema = 0.99 * ema + 0.01 * per_char;
        corr *= 0.99;
        smooth = ema / (1.0 - corr);
        p += SEQ_LEN;
#ifdef USE_BPE
        if (verbose && (it % 200 == 0 || it == iters - 1))
            printf("  iter %5d/%d   loss/tok = %.4f  (~%.4f/char)\n", it, iters, smooth, smooth / cpt);
#else
        if (verbose && (it % 200 == 0 || it == iters - 1))
            printf("  iter %5d/%d   loss/char = %.4f\n", it, iters, smooth);
#endif
        if (verbose && it > 0 && it % CKPT_EVERY == 0) {
            if (save_model(CKPT_PATH))      /* crash-safety for long runs */
                printf("  [auto-saved checkpoint at iter %d]\n", it);
        }
    }
    free(ids);
}

/* ------------------------------------------------------------------ */
/*  Numerical gradient check — verify backprop against finite diffs.    */
/*  Proves the hand-written gradients (and any new ones: tying, LN) are */
/*  correct. Build tiny (e.g. HIDDEN=16 EMBED=8) and run --gradcheck.   */
/*  Double builds only: float finite differences at eps=1e-5 are noise. */
/* ------------------------------------------------------------------ */
#ifndef USE_FLOAT
static double forward_loss(const int *inputs, const int *targets,
                           real hprev0[NUM_LAYERS][HIDDEN]) {
    real hp[NUM_LAYERS][HIDDEN];
    memcpy(hp, hprev0, sizeof hp);
    g_defer_adam = 1;
    double L = train_step(inputs, targets, hp);   /* no weight update */
    g_defer_adam = 0;
    return L;
}

static void gradcheck(void) {
    const char seed[] =
        "the local slm studies cybersecurity and coding; a secure system validates input.";
    if ((int)(sizeof seed - 1) < SEQ_LEN + 1) { printf("gradcheck: seed too short\n"); return; }
    int inputs[SEQ_LEN], targets[SEQ_LEN];
    for (int k = 0; k < SEQ_LEN; k++) {
        inputs[k]  = BYTE_TOK(seed[k]);
        targets[k] = BYTE_TOK(seed[k + 1]);
    }
    real hprev0[NUM_LAYERS][HIDDEN];
    memset(hprev0, 0, sizeof hprev0);

    /* analytic gradients from one backward pass */
    real hp[NUM_LAYERS][HIDDEN];
    memcpy(hp, hprev0, sizeof hp);
    g_defer_adam = 1;
    train_step(inputs, targets, hp);
    g_defer_adam = 0;

    struct { real *w; double g; const char *name; } probes[] = {
        { &Wg[0][GZ][0][0], dWg[0][GZ][0][0], "Wg[0][GZ][0][0]" },
        { &Wg[0][GN][1][2], dWg[0][GN][1][2], "Wg[0][GN][1][2]" },
        { &Ug[0][GR][2][1], dUg[0][GR][2][1], "Ug[0][GR][2][1]" },
        { &Wemb[inputs[0]][0], dWemb[inputs[0]][0], "Wemb[tok][0]" },
        { &Why[1][3], dWhy[1][3], "Why[1][3]" },
        { &by[2], dby[2], "by[2]" },
        { &bg[0][GZ][4], dbg[0][GZ][4], "bg[0][GZ][4]" },
#ifdef USE_LN
        { &gln[0][GN][3], dgln[0][GN][3], "gln[0][GN][3]" },
        { &gln[1][GZ][2], dgln[1][GZ][2], "gln[1][GZ][2]" },
#endif
    };
    int np = (int)(sizeof probes / sizeof probes[0]);
    double eps = 1e-5;
    int fail = 0;
    printf("gradcheck (eps=%.0e):\n", eps);
    for (int i = 0; i < np; i++) {
        real *w = probes[i].w, orig = *w, a = probes[i].g;
        *w = orig + eps; double Lp = forward_loss(inputs, targets, hprev0);
        *w = orig - eps; double Lm = forward_loss(inputs, targets, hprev0);
        *w = orig;
        double num = (Lp - Lm) / (2.0 * eps);
        double adiff = fabs(a - num);
        double rel = adiff / (fabs(a) + fabs(num) + 1e-12);
        /* a gradient is wrong only if BOTH the relative and absolute error are
         * large; near-zero gradients fail relative error on FP noise alone. */
        int bad = (rel > 1e-4 && adiff > 1e-7);
        if (bad) fail = 1;
        printf("  %-18s analytic=% .6e  numeric=% .6e  relerr=%.2e%s\n",
               probes[i].name, a, num, rel, bad ? "  <-- BAD" : "");
    }
    printf("gradcheck  ->  %s\n", fail ? "FAIL" : "PASS");
}
#endif /* !USE_FLOAT */

/* ------------------------------------------------------------------ */
/*  Generate text by sampling the model character by character.        */
/* ------------------------------------------------------------------ */
/* Run the model. With force == NULL it samples and prints n characters
 * (generation); otherwise it reads force[0..n] as the input text and
 * returns the mean cross-entropy per CHARACTER (nats/char) of predicting
 * force[1..n]. A BPE build scores the tokens of force[1..n] (force[0] is
 * read as a lone byte token, so the span is exactly the same n chars) and
 * divides their total loss by n, so it compares fairly with a char model. */
/* Chat generation state (set by chat_reply): the model first reads g_prime
 * (teacher-forced, no output), then samples into g_out at temperature g_temp,
 * stopping at a blank line or when it starts a new "User:" turn. */
static const char *g_prime = NULL;
static char *g_out = NULL;
static size_t g_outsz = 0;
static double g_temp = 1.0;

static double rnn_run(int seed, int n, const unsigned char *force) {
    double nll = 0.0;
    /* seq[0..nseq-1]: tokens the model is fed (prompt / eval text); the
     * prediction after each of the first nseq-1 is not sampled */
    int *seq = NULL, nseq = 1;
    if (force) {
        seq = malloc(((size_t)n + 1) * sizeof *seq);
        if (!seq) return 0.0;
#ifdef USE_BPE
        seq[0] = force[0];
        nseq = 1 + bpe_encode((const char *)force + 1, (size_t)n, seq + 1);
#else
        for (int i = 0; i <= n; i++) seq[i] = force[i] & (VOCAB - 1);
        nseq = n + 1;
#endif
    } else if (g_prime && g_prime[0]) {
#ifdef USE_BPE
        seq = text_ids(g_prime, (int)strlen(g_prime), &nseq);
#else
        nseq = (int)strlen(g_prime);
        seq = malloc((size_t)nseq * sizeof *seq);
        for (int i = 0; seq && i < nseq; i++) seq[i] = BYTE_TOK(g_prime[i]);
#endif
        if (!seq || nseq < 1) { free(seq); return 0.0; }
    }
    int nforced = nseq - 1, emitted = 0, stop = 0;
    size_t olen = 0;
    real h[NUM_LAYERS][HIDDEN], hnew[NUM_LAYERS][HIDDEN];
    memset(h, 0, sizeof h);
    real xin[HIDDEN], wx[HIDDEN], uh[HIDDEN], hr[HIDDEN];
    real z[HIDDEN], rr[HIDDEN], nn[HIDDEN], emb[EMBED], y[VOCAB], p[VOCAB];
#ifdef USE_LN
    real pre[HIDDEN], nh[HIDDEN];
#endif
    int tok = seq ? seq[0] : BYTE_TOK(seed);

    for (int step = 0; !stop; step++) {
        if (step >= nforced && (force || emitted >= n)) break;
        for (int j = 0; j < EMBED; j++) emb[j] = Wemb[tok][j];
        for (int l = 0; l < NUM_LAYERS; l++) {
            const real *hp = h[l];
            if (l == 0) {
                for (int j = 0; j < EMBED;  j++) xin[j] = emb[j];
                for (int j = EMBED; j < HIDDEN; j++) xin[j] = 0.0;
            } else {
                for (int j = 0; j < HIDDEN; j++) xin[j] = hnew[l - 1][j];
            }
            matvec2(wx, &Wg[l][GZ][0][0], xin, uh, &Ug[l][GZ][0][0], hp, HIDDEN, HIDDEN);
#ifdef USE_LN
            for (int i = 0; i < HIDDEN; i++) pre[i] = wx[i] + uh[i];
            ln_forward(pre, nh);
            for (int i = 0; i < HIDDEN; i++) z[i] = sigmoid(gln[l][GZ][i] * nh[i] + bg[l][GZ][i]);
#else
            for (int i = 0; i < HIDDEN; i++) z[i]  = sigmoid(wx[i] + uh[i] + bg[l][GZ][i]);
#endif
            matvec2(wx, &Wg[l][GR][0][0], xin, uh, &Ug[l][GR][0][0], hp, HIDDEN, HIDDEN);
#ifdef USE_LN
            for (int i = 0; i < HIDDEN; i++) pre[i] = wx[i] + uh[i];
            ln_forward(pre, nh);
            for (int i = 0; i < HIDDEN; i++) rr[i] = sigmoid(gln[l][GR][i] * nh[i] + bg[l][GR][i]);
#else
            for (int i = 0; i < HIDDEN; i++) rr[i] = sigmoid(wx[i] + uh[i] + bg[l][GR][i]);
#endif
            for (int i = 0; i < HIDDEN; i++) hr[i] = rr[i] * hp[i];
            matvec2(wx, &Wg[l][GN][0][0], xin, uh, &Ug[l][GN][0][0], hr, HIDDEN, HIDDEN);
#ifdef USE_LN
            for (int i = 0; i < HIDDEN; i++) pre[i] = wx[i] + uh[i];
            ln_forward(pre, nh);
            for (int i = 0; i < HIDDEN; i++) nn[i] = r_tanh(gln[l][GN][i] * nh[i] + bg[l][GN][i]);
#else
            for (int i = 0; i < HIDDEN; i++) nn[i] = r_tanh(wx[i] + uh[i] + bg[l][GN][i]);
#endif
            for (int i = 0; i < HIDDEN; i++)
                hnew[l][i] = (1.0 - z[i]) * nn[i] + z[i] * hp[i];
        }
        for (int l = 0; l < NUM_LAYERS; l++)
            for (int i = 0; i < HIDDEN; i++) h[l][i] = hnew[l][i];
#ifdef TIE_WEIGHTS
        matvec(y, &Wemb[0][0], h[NUM_LAYERS - 1], VOCAB, HIDDEN);
#else
        matvec(y, &Why[0][0], h[NUM_LAYERS - 1], VOCAB, HIDDEN);
#endif
        for (int i = 0; i < VOCAB; i++) y[i] += by[i];
        softmax(p, y, VOCAB);

        if (step < nforced) {                  /* reading the prompt / eval text */
            int nx = seq[step + 1];
            if (force) nll -= log(p[nx] > 1e-300 ? p[nx] : 1e-300);
            tok = nx;
            continue;
        }
        if (g_temp != 1.0) {                   /* sharpen (T<1) or flatten (T>1) */
            double sum = 0.0;
            for (int i = 0; i < VOCAB; i++) { p[i] = pow(p[i], 1.0 / g_temp); sum += p[i]; }
            for (int i = 0; i < VOCAB; i++) p[i] /= sum;
        }
        double r = (double)rand() / ((double)RAND_MAX + 1.0), c = 0.0;
        int next = VOCAB - 1;
        for (int i = 0; i < VOCAB; i++) { c += p[i]; if (r < c) { next = i; break; } }
        /* print / collect the token's bytes; the chat stop rules are checked
         * on the decoded text after every byte */
        const unsigned char *tb;
        int tl = tok_text(next, &tb);
        for (int k = 0; k < tl && emitted < n; k++) {
            int ch = tb[k];
#ifdef USE_BPE
            char oc = (char)(ch >= 128 || isprint(ch) || ch == '\n' ? ch : ' ');   /* keep UTF-8 */
#else
            char oc = (char)(isprint(ch) || ch == '\n' ? ch : ' ');
#endif
            emitted++;
            if (!g_out) { putchar(oc); continue; }
            if (olen + 1 < g_outsz) { g_out[olen++] = oc; g_out[olen] = '\0'; }
            if ((olen >= 2 && g_out[olen - 1] == '\n' && g_out[olen - 2] == '\n') ||
                (olen >= 6 && memcmp(g_out + olen - 6, "\nUser:", 6) == 0) || olen + 1 >= g_outsz) {
                stop = 1;
                break;
            }
        }
        tok = next;
    }
    free(seq);
    if (force) return n > 0 ? nll / n : 0.0;
    if (g_out) return 0.0;
    putchar('\n');
    return 0.0;
}

static void sample(int seed, int n) { (void)rnn_run(seed, n, NULL); }

/* Reply to `prompt` (already formatted, ending in "Sentinel:"): returns the
 * generated turn in out, trimmed at the next "User:" / blank line. */
static void chat_reply(const char *prompt, char *out, size_t outsz, int maxn) {
    const char *e = getenv("SLM_TEMP");
    g_temp = e ? atof(e) : 0.7;
    if (g_temp <= 0.05) g_temp = 0.05;
    g_prime = prompt; g_out = out; g_outsz = outsz; out[0] = '\0';
    (void)rnn_run(0, maxn, NULL);
    g_prime = NULL; g_out = NULL; g_temp = 1.0;
    size_t L = strlen(out);
    if (L >= 5 && memcmp(out + L - 5, "User:", 5) == 0) L -= 5;
    while (L && (out[L - 1] == '\n' || out[L - 1] == ' ')) L--;
    out[L] = '\0';
}

/* ------------------------------------------------------------------ */
/*  Checkpoint persistence: lets the model accumulate skills across     */
/*  runs.  The architecture dims are written in a header; on a mismatch  */
/*  we fall back to a fresh initialisation rather than load garbage.    */
/* ------------------------------------------------------------------ */
/* Every tensor in the checkpoint, in file order (after the 24-byte header,
 * before the Adam step counter). n counts elements. On disk every element is
 * an 8-byte double whatever `real` is, so float and double builds share one
 * format. */
typedef struct { real *p; size_t n; } CkptBlob;
static int ckpt_blobs(CkptBlob *b) {
    int k = 0;
#define BLOB(a) (b[k].p = (real *)(a), b[k].n = sizeof (a) / sizeof(real), k++)
    BLOB(Wemb);  BLOB(Wg);  BLOB(Ug);  BLOB(bg);  BLOB(Why);  BLOB(by);
    BLOB(mWemb); BLOB(mWg); BLOB(mUg); BLOB(mbg); BLOB(mWhy); BLOB(mby);
    BLOB(vWemb); BLOB(vWg); BLOB(vUg); BLOB(vbg); BLOB(vWhy); BLOB(vby);
#ifdef USE_LN
    BLOB(gln); BLOB(mgln); BLOB(vgln);
#endif
#undef BLOB
    return k;
}
#define CKPT_MAX_BLOBS 24

/* Write / read n tensor elements as doubles. The float build converts through
 * a small stack buffer, chunk by chunk, so no large temporary is needed. */
static int ckpt_write(FILE *f, const real *p, size_t n) {
#ifdef USE_FLOAT
    double buf[4096];
    while (n > 0) {
        size_t k = n < 4096 ? n : 4096;
        for (size_t i = 0; i < k; i++) buf[i] = p[i];
        if (fwrite(buf, sizeof(double), k, f) != k) return 0;
        p += k; n -= k;
    }
    return 1;
#else
    return fwrite(p, n * sizeof(double), 1, f) == 1;
#endif
}
static int ckpt_read(FILE *f, real *p, size_t n) {
#ifdef USE_FLOAT
    double buf[4096];
    while (n > 0) {
        size_t k = n < 4096 ? n : 4096;
        if (fread(buf, sizeof(double), k, f) != k) return 0;
        for (size_t i = 0; i < k; i++) p[i] = (real)buf[i];
        p += k; n -= k;
    }
    return 1;
#else
    return fread(p, n * sizeof(double), 1, f) == 1;
#endif
}

/* Written to "<path>.tmp" and renamed into place only once every byte is on
 * disk, so a crash or a full disk mid-save can't destroy the last good
 * checkpoint. Returns 1 on success. */
static int save_model(const char *path) {
    char tmp[PATH_MAX + 8];
    if (snprintf(tmp, sizeof tmp, "%s.tmp", path) >= (int)sizeof tmp) return 0;
    FILE *f = fopen(tmp, "wb");
    if (!f) { fprintf(stderr, "checkpoint: cannot write '%s': %s\n", tmp, strerror(errno)); return 0; }
    /* word 5: 0 for a character model, the tokenizer hash for a BPE one */
    unsigned hdr[6] = { CKPT_MAGIC, VOCAB, EMBED, HIDDEN, NUM_LAYERS, TOK_HASH };
    CkptBlob b[CKPT_MAX_BLOBS];
    int nb = ckpt_blobs(b);
    int64_t step = g_adam_t;
    int ok = fwrite(hdr, sizeof(unsigned), 6, f) == 6;
    for (int i = 0; i < nb && ok; i++) ok = ckpt_write(f, b[i].p, b[i].n);
    ok = ok && fwrite(&step, sizeof step, 1, f) == 1;
    ok = (fclose(f) == 0) && ok;
    if (ok && rename(tmp, path) != 0) ok = 0;
    if (!ok) {
        fprintf(stderr, "checkpoint: saving '%s' FAILED (%s) — the previous file is untouched\n",
                path, strerror(errno));
        unlink(tmp);
    }
    return ok;
}

/* Returns 1 = loaded, 0 = no file there, -1 = a file is there but it can't be
 * used (other architecture / LayerNorm setting, truncated, corrupt). On -1 the
 * weights are left freshly initialised and the reason is printed; callers must
 * not go on to train and save over that file. */
static int load_model(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    CkptBlob b[CKPT_MAX_BLOBS];
    int nb = ckpt_blobs(b);
    long long want = 6 * (long long)sizeof(unsigned);
    for (int i = 0; i < nb; i++) want += (long long)(b[i].n * sizeof(double));

    const char *why = NULL;
    unsigned hdr[6];
    struct stat st;
    if (fread(hdr, sizeof(unsigned), 6, f) != 6)       why = "too short to be a checkpoint";
    else if (hdr[0] != CKPT_MAGIC)
        why = "wrong format tag (built with a different LayerNorm setting, or not a Sentinel checkpoint)";
    else if (hdr[1] != VOCAB || hdr[2] != EMBED || hdr[3] != HIDDEN || hdr[4] != NUM_LAYERS)
        why = "made for a different model size";
    else if (hdr[5] != TOK_HASH)
        why = !hdr[5] ? "a character-level model (this build uses BPE tokens)"
            : !TOK_HASH ? "a BPE model (this build is character-level; rebuild with -DUSE_BPE)"
            : "trained with a different tokenizer (.bpe merges file) than " BPE_PATH;
    else if (fstat(fileno(f), &st) != 0)               why = "cannot stat";
    /* the step counter is 8 bytes, or 4 from a 32-bit build */
    else if ((long long)st.st_size != want + 8 && (long long)st.st_size != want + 4)
        why = "wrong length (truncated or corrupt)";
    if (why && hdr[0] == CKPT_MAGIC && !strstr(why, "format") && !strstr(why, "short"))
        fprintf(stderr, "checkpoint '%s': header is VOCAB=%u EMBED=%u HIDDEN=%u LAYERS=%u, "
                "this build is %d/%d/%d/%d\n", path, hdr[1], hdr[2], hdr[3], hdr[4],
                VOCAB, EMBED, HIDDEN, NUM_LAYERS);
    if (!why) {
        int ok = 1;
        for (int i = 0; i < nb && ok; i++) ok = ckpt_read(f, b[i].p, b[i].n);
        int64_t step = 0;
        if (ok && (long long)st.st_size == want + 8) ok = fread(&step, 8, 1, f) == 1;
        else if (ok) { int32_t s32 = 0; ok = fread(&s32, 4, 1, f) == 1; step = s32; }
        if (ok && (step < 0 || step > (int64_t)1 << 40)) ok = 0;
        if (ok) g_adam_t = (long)step;
        else { why = "unreadable or corrupt"; init_weights(); }   /* drop any half-loaded tensors */
    }
    fclose(f);
    if (!why) return 1;
    fprintf(stderr, "checkpoint '%s' is not usable by this build: %s\n", path, why);
    return -1;
}

/* ================================================================== */
/*  Weight quantization — ship a SMALL model, keep the float one safe.  */
/*                                                                     */
/*  The trained weights live as 8-byte doubles (~1.85 GB at the 58M    */
/*  default).  That is huge to ship to a Pi / USB stick / ESP32.  These */
/*  routines export a compact quantized copy of the big weight matrices */
/*  WITHOUT touching the float checkpoint:                              */
/*                                                                     */
/*    int8  — 1 byte/param, per-row symmetric scale.  ~8x smaller than  */
/*            the double checkpoint, keeps ~all the quality.            */
/*    1-bit — 1 bit/param (the sign) + a per-row magnitude alpha        */
/*            (BinaryConnect / XNOR-Net style).  ~64x smaller; lossy,   */
/*            but small enough to fit a bigger model on tiny hardware.  */
/*                                                                     */
/*  Biases and the embedding stay full/float precision — they are tiny  */
/*  and quality-critical.  Quantization is done ROW BY ROW into a small */
/*  heap buffer, so no large extra array is ever allocated (the default */
/*  build must stay under the 2 GB static-data limit).                  */
/* ================================================================== */
#define QUANT_MAGIC 0x534C4D51u   /* "SLMQ" — quantized export format */
/* Header word 6 is a flags word: bit 0 is always set (it was the constant 1
 * in the first format); bit 1 says the LayerNorm gains follow the biases. */
#define QUANT_FLAG_LN 2u
#ifdef USE_LN
#define QUANT_FLAGS (1u | QUANT_FLAG_LN)
#else
#define QUANT_FLAGS 1u
#endif

/* Write one row-major tensor (rows x cols) to f, quantized per row. */
static int quant_write_tensor(FILE *f, const real *M, int rows, int cols, int qmode) {
    signed char   *q8 = (qmode == 8) ? malloc((size_t)cols)         : NULL;
    unsigned char *q1 = (qmode == 1) ? malloc(((size_t)cols + 7) / 8) : NULL;
    if ((qmode == 8 && !q8) || (qmode == 1 && !q1)) { free(q8); free(q1); return 0; }
    for (int i = 0; i < rows; i++) {
        const real *row = M + (size_t)i * cols;
        if (qmode == 8) {
            double mx = 0.0;
            for (int j = 0; j < cols; j++) { double a = fabs(row[j]); if (a > mx) mx = a; }
            float scale = (mx > 0.0) ? (float)(mx / 127.0) : 1.0f;
            fwrite(&scale, sizeof scale, 1, f);
            for (int j = 0; j < cols; j++) {
                long v = lround(row[j] / scale);
                if (v >  127) v =  127;
                if (v < -127) v = -127;
                q8[j] = (signed char)v;
            }
            fwrite(q8, 1, (size_t)cols, f);
        } else {
            double s = 0.0;
            for (int j = 0; j < cols; j++) s += fabs(row[j]);
            float alpha = (cols > 0 && s > 0.0) ? (float)(s / cols) : 1.0f;
            fwrite(&alpha, sizeof alpha, 1, f);
            size_t nb = ((size_t)cols + 7) / 8;
            memset(q1, 0, nb);
            for (int j = 0; j < cols; j++)
                if (row[j] >= 0.0) q1[j >> 3] |= (unsigned char)(1u << (j & 7));
            fwrite(q1, 1, nb, f);
        }
    }
    free(q8); free(q1);
    return 1;
}

/* Read one quantized tensor back, dequantizing into the double array M. */
static int quant_read_tensor(FILE *f, real *M, int rows, int cols, int qmode) {
    signed char   *q8 = (qmode == 8) ? malloc((size_t)cols)         : NULL;
    unsigned char *q1 = (qmode == 1) ? malloc(((size_t)cols + 7) / 8) : NULL;
    if ((qmode == 8 && !q8) || (qmode == 1 && !q1)) { free(q8); free(q1); return 0; }
    int ok = 1;
    for (int i = 0; i < rows && ok; i++) {
        real *row = M + (size_t)i * cols;
        if (qmode == 8) {
            float scale;
            ok &= fread(&scale, sizeof scale, 1, f) == 1;
            ok &= fread(q8, 1, (size_t)cols, f) == (size_t)cols;
            for (int j = 0; j < cols && ok; j++) row[j] = (double)q8[j] * scale;
        } else {
            float alpha;
            size_t nb = ((size_t)cols + 7) / 8;
            ok &= fread(&alpha, sizeof alpha, 1, f) == 1;
            ok &= fread(q1, 1, nb, f) == nb;
            for (int j = 0; j < cols && ok; j++)
                row[j] = (q1[j >> 3] & (1u << (j & 7))) ? (double)alpha : -(double)alpha;
        }
    }
    free(q8); free(q1);
    return ok;
}

/* Small full-precision tensors (biases) are stored as float32. */
static void f32_write(FILE *f, const real *a, int n) {
    for (int i = 0; i < n; i++) { float v = (float)a[i]; fwrite(&v, sizeof v, 1, f); }
}
static int f32_read(FILE *f, real *a, int n) {
    int ok = 1;
    for (int i = 0; i < n; i++) { float v; ok &= fread(&v, sizeof v, 1, f) == 1; a[i] = v; }
    return ok;
}

/* Export a quantized copy of the current weights.  Refuses to overwrite the
 * float checkpoint, so a trained model can never be clobbered by accident. */
static int save_quant(const char *path, int qmode) {
    if (strcmp(path, CKPT_PATH) == 0) {
        fprintf(stderr, "quantize: refusing to overwrite the float checkpoint '%s'\n", path);
        return 0;
    }
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    unsigned hdr[7] = { QUANT_MAGIC, (unsigned)qmode, VOCAB, EMBED, HIDDEN, NUM_LAYERS, QUANT_FLAGS };
    fwrite(hdr, sizeof(unsigned), 7, f);
    int ok = 1;
    ok &= quant_write_tensor(f, &Wemb[0][0], VOCAB, EMBED, qmode);
    for (int l = 0; l < NUM_LAYERS && ok; l++)
        for (int g = 0; g < NGATE && ok; g++) {
            ok &= quant_write_tensor(f, &Wg[l][g][0][0], HIDDEN, HIDDEN, qmode);
            ok &= quant_write_tensor(f, &Ug[l][g][0][0], HIDDEN, HIDDEN, qmode);
        }
    ok &= quant_write_tensor(f, &Why[0][0], VOCAB, HIDDEN, qmode);
    f32_write(f, &bg[0][0][0], NUM_LAYERS * NGATE * HIDDEN);   /* biases: full precision */
    f32_write(f, by, VOCAB);
#ifdef USE_LN
    f32_write(f, &gln[0][0][0], NUM_LAYERS * NGATE * HIDDEN);  /* LayerNorm gains */
#endif
    ok = !ferror(f) && ok;
    ok = (fclose(f) == 0) && ok;
    return ok;
}

/* Load a quantized export, dequantizing into the live weight arrays so the
 * existing sample()/forward path can run it unchanged. */
static int load_quant(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    unsigned hdr[7];
    if (fread(hdr, sizeof(unsigned), 7, f) != 7 || hdr[0] != QUANT_MAGIC ||
        hdr[2] != VOCAB || hdr[3] != EMBED || hdr[4] != HIDDEN || hdr[5] != NUM_LAYERS) {
        fclose(f);
        return 0;   /* wrong format or architecture -> caller handles it */
    }
    int qmode = (int)hdr[1], ok = 1;
    unsigned flags = hdr[6];
    if ((qmode != 1 && qmode != 8) || !(flags & 1u) || (flags & ~(1u | QUANT_FLAG_LN))) {
        fclose(f);
        return 0;   /* unknown precision or a newer format */
    }
#ifndef USE_LN
    if (flags & QUANT_FLAG_LN) {
        fprintf(stderr, "'%s' is a LayerNorm model; this binary was built without LayerNorm\n", path);
        fclose(f);
        return 0;
    }
#endif
    ok &= quant_read_tensor(f, &Wemb[0][0], VOCAB, EMBED, qmode);
    for (int l = 0; l < NUM_LAYERS && ok; l++)
        for (int g = 0; g < NGATE && ok; g++) {
            ok &= quant_read_tensor(f, &Wg[l][g][0][0], HIDDEN, HIDDEN, qmode);
            ok &= quant_read_tensor(f, &Ug[l][g][0][0], HIDDEN, HIDDEN, qmode);
        }
    ok &= quant_read_tensor(f, &Why[0][0], VOCAB, HIDDEN, qmode);
    ok &= f32_read(f, &bg[0][0][0], NUM_LAYERS * NGATE * HIDDEN);
    ok &= f32_read(f, by, VOCAB);
#ifdef USE_LN
    if (flags & QUANT_FLAG_LN) {
        ok &= f32_read(f, &gln[0][0][0], NUM_LAYERS * NGATE * HIDDEN);
    } else {            /* export from before the gains were stored: assume identity */
        fprintf(stderr, "note: '%s' predates LayerNorm-gain export; re-export it for full quality\n", path);
        for (int l = 0; l < NUM_LAYERS; l++)
            for (int g = 0; g < NGATE; g++)
                for (int i = 0; i < HIDDEN; i++) gln[l][g][i] = 1.0;
    }
#endif
    fclose(f);
    return ok;
}

/* ================================================================== */
/*  Quantization-aware training (QAT) — make a 1-bit / int8 model that   */
/*  is actually GOOD, not just small.                                    */
/*                                                                      */
/*  Plain quantization (above) rounds a finished float model and loses   */
/*  quality.  QAT instead trains the model to survive quantization: on   */
/*  every step the forward+backward pass runs on FAKE-QUANTIZED weights  */
/*  (so the model "sees" the low precision it will be deployed at), but  */
/*  Adam updates the full-precision LATENT weights.  Gradients flow      */
/*  through the quantizer via the straight-through estimator (treat the  */
/*  round/sign as identity in the backward pass).  Over training the     */
/*  latent weights move to values whose quantized form still works —     */
/*  this is the only way to get a genuinely strong 1-bit model.          */
/* ================================================================== */

/* In-place "fake quantize": round each row to the target precision and
 * immediately expand back to double (quantize->dequantize), so the forward
 * pass uses exactly the values the deployed model will. */
static void fake_quant_tensor(real *M, int rows, int cols, int qmode) {
    for (int i = 0; i < rows; i++) {
        real *row = M + (size_t)i * cols;
        if (qmode == 8) {
            double mx = 0.0;
            for (int j = 0; j < cols; j++) { double a = fabs(row[j]); if (a > mx) mx = a; }
            double scale = (mx > 0.0) ? mx / 127.0 : 1.0;
            for (int j = 0; j < cols; j++) {
                long v = lround(row[j] / scale);
                if (v >  127) v =  127;
                if (v < -127) v = -127;
                row[j] = (double)v * scale;
            }
        } else {
            double s = 0.0;
            for (int j = 0; j < cols; j++) s += fabs(row[j]);
            double alpha = (cols > 0 && s > 0.0) ? s / cols : 1.0;
            for (int j = 0; j < cols; j++) row[j] = (row[j] >= 0.0) ? alpha : -alpha;
        }
    }
}

/* Fake-quantize every weight matrix we export (biases stay full precision). */
static void fake_quant_all(int qmode) {
    fake_quant_tensor(&Wemb[0][0], VOCAB, EMBED, qmode);
    for (int l = 0; l < NUM_LAYERS; l++)
        for (int g = 0; g < NGATE; g++) {
            fake_quant_tensor(&Wg[l][g][0][0], HIDDEN, HIDDEN, qmode);
            fake_quant_tensor(&Ug[l][g][0][0], HIDDEN, HIDDEN, qmode);
        }
    fake_quant_tensor(&Why[0][0], VOCAB, HIDDEN, qmode);
}

/* One QAT step: back up latent weights, fake-quantize in place, run
 * forward+backward (grads only), restore latent, then Adam-update the latent
 * weights with the straight-through gradients. */
static double qat_step(const int *in, const int *tg, real hprev[NUM_LAYERS][HIDDEN],
                       int qmode, real *sWemb, real *sWg, real *sUg, real *sWhy) {
    memcpy(sWemb, Wemb, sizeof Wemb); memcpy(sWg, Wg, sizeof Wg);
    memcpy(sUg,   Ug,   sizeof Ug);   memcpy(sWhy, Why, sizeof Why);
    fake_quant_all(qmode);                       /* globals -> effective (quantized) */
    g_defer_adam = 1;
    double loss = train_step(in, tg, hprev);     /* forward+backward, no Adam */
    g_defer_adam = 0;
    memcpy(Wemb, sWemb, sizeof Wemb); memcpy(Wg, sWg, sizeof Wg);
    memcpy(Ug,   sUg,   sizeof Ug);   memcpy(Why, sWhy, sizeof Why);   /* restore latent */
    apply_adam();                                /* update latent via straight-through grads */
    return loss;
}

/* Train `iters` steps with QAT at the given precision.  Shadow (latent backup)
 * is heap-allocated, so it never counts against the 2 GB static-data limit. */
static void qat_train(const char *data, int data_len, int iters, int qmode) {
    int ntok;
    int *ids = text_ids(data, data_len, &ntok);
    if (ntok < SEQ_LEN + 1) { fprintf(stderr, "QAT: corpus too small\n"); free(ids); return; }
    real *sWemb = malloc(sizeof Wemb), *sWg = malloc(sizeof Wg);
    real *sUg   = malloc(sizeof Ug),   *sWhy = malloc(sizeof Why);
    if (!sWemb || !sWg || !sUg || !sWhy) {
        fprintf(stderr, "QAT: out of memory for shadow weights\n");
        free(sWemb); free(sWg); free(sUg); free(sWhy); free(ids); return;
    }
    real hprev[NUM_LAYERS][HIDDEN];
    memset(hprev, 0, sizeof hprev);
    int p = 0, inputs[SEQ_LEN], targets[SEQ_LEN];
    double ema = 0.0, corr = 1.0, smooth = 0.0;   /* bias-corrected running mean, ~100-iter window */
    for (int it = 0; it < iters; it++) {
        if (p + SEQ_LEN + 1 >= ntok) { p = 0; memset(hprev, 0, sizeof hprev); }
        for (int k = 0; k < SEQ_LEN; k++) {
            inputs[k]  = TOK_AT(ids, data, p + k);
            targets[k] = TOK_AT(ids, data, p + k + 1);
        }
        double loss = qat_step(inputs, targets, hprev, qmode, sWemb, sWg, sUg, sWhy);
        double per_char = loss / SEQ_LEN;
        ema = 0.99 * ema + 0.01 * per_char;
        corr *= 0.99;
        smooth = ema / (1.0 - corr);
        p += SEQ_LEN;
        if (it % 200 == 0 || it == iters - 1)
#ifdef USE_BPE
            printf("  qat iter %5d/%d   loss/tok = %.4f\n", it, iters, smooth);
#else
            printf("  qat iter %5d/%d   loss/char = %.4f\n", it, iters, smooth);
#endif
        if (it > 0 && it % CKPT_EVERY == 0) {
            if (save_model(CKPT_PATH))      /* crash-safety: save latent weights */
                printf("  [auto-saved latent checkpoint at iter %d]\n", it);
        }
    }
    free(sWemb); free(sWg); free(sUg); free(sWhy); free(ids);
}

/* ================================================================== */
/*  Optional online advisor — Sentinel can ask Claude Opus for safe,    */
/*  structural neural-net / security ideas, and (opt-in) learn from the  */
/*  answers.  This is the ONE part of Sentinel that talks to the cloud:  */
/*                                                                      */
/*    * OFF by default.  It does nothing unless ANTHROPIC_API_KEY is set */
/*      AND you explicitly run --ask-opus / --self-study.  The core      */
/*      stays 100% local.                                                */
/*    * The question is JSON-escaped in C and written to a temp file, so */
/*      it never passes through the shell (no injection).  The API key   */
/*      is read from the environment by curl, never by this program.     */
/*    * Opus output is only ever PRINTED or LEARNED FROM AS TEXT.  It is  */
/*      never executed as a command and never rewrites Sentinel's source.*/
/*      "Self-updating" here means the model updates its own WEIGHTS by   */
/*      studying the answer — not its code.                              */
/* ================================================================== */
#define OPUS_MODEL_DEFAULT "claude-opus-5-5"
#define OPUS_ENDPOINT      "https://api.anthropic.com/v1/messages"

/* Escape a string for embedding inside a JSON string literal. */
static void json_escape(const char *in, char *out, size_t outsz) {
    size_t o = 0;
    for (const unsigned char *p = (const unsigned char *)in; *p && o + 7 < outsz; p++) {
        unsigned char c = *p;
        switch (c) {
            case '"':  out[o++] = '\\'; out[o++] = '"';  break;
            case '\\': out[o++] = '\\'; out[o++] = '\\'; break;
            case '\n': out[o++] = '\\'; out[o++] = 'n';  break;
            case '\r': out[o++] = '\\'; out[o++] = 'r';  break;
            case '\t': out[o++] = '\\'; out[o++] = 't';  break;
            default:
                if (c < 0x20) o += (size_t)snprintf(out + o, outsz - o, "\\u%04x", c);
                else          out[o++] = (char)c;
        }
    }
    out[o] = '\0';
}

/* Pull the first "type":"text" block's text out of an API response, undoing
 * JSON string escapes.  Parsed in C (not the shell), so response content —
 * whatever it is — can never be executed. */
static int json_extract_text(const char *resp, char *out, size_t outsz) {
    const char *t = strstr(resp, "\"type\":\"text\"");
    const char *k = strstr(t ? t : resp, "\"text\":");
    if (!k) return 0;
    k = strchr(k + 7, '"');
    if (!k) return 0;
    k++;
    size_t o = 0;
    while (*k && o + 4 < outsz) {
        if (*k == '"') break;                      /* end of the JSON string */
        if (*k == '\\') {
            k++;
            switch (*k) {
                case 'n': out[o++] = '\n'; break;
                case 'r': out[o++] = '\r'; break;
                case 't': out[o++] = '\t'; break;
                case '"': out[o++] = '"';  break;
                case '\\': out[o++] = '\\'; break;
                case '/': out[o++] = '/';  break;
                case 'u': {
                    int full = k[1] && k[2] && k[3] && k[4];   /* never read past the NUL */
                    char hex[5] = { 0, 0, 0, 0, 0 };
                    if (full) memcpy(hex, k + 1, 4);
                    long cp = full ? strtol(hex, NULL, 16) : 0;
                    if (cp < 0x80) out[o++] = (char)cp;
                    else if (cp < 0x800) { out[o++] = (char)(0xC0 | (cp >> 6)); out[o++] = (char)(0x80 | (cp & 0x3F)); }
                    else { out[o++] = (char)(0xE0 | (cp >> 12)); out[o++] = (char)(0x80 | ((cp >> 6) & 0x3F)); out[o++] = (char)(0x80 | (cp & 0x3F)); }
                    if (full) k += 4;
                    break;
                }
                default: out[o++] = *k; break;
            }
            if (*k) k++;
        } else {
            out[o++] = *k++;
        }
    }
    out[o] = '\0';
    return 1;
}

/* Ask Claude Opus a question; fill `answer`.  Returns 0 on success, -1 on any
 * failure (no key, no network, no curl, empty response) with a message in
 * `answer`.  Opt-in: does nothing without ANTHROPIC_API_KEY. */
static int ask_opus(const char *question, const char *system_prompt,
                    char *answer, size_t ansz) {
    if (!getenv("ANTHROPIC_API_KEY")) {
        snprintf(answer, ansz,
                 "ANTHROPIC_API_KEY is not set. The online advisor is opt-in and off by "
                 "default — run `export ANTHROPIC_API_KEY=...` to enable it.");
        return -1;
    }
    const char *model = getenv("SENTINEL_OPUS_MODEL");
    if (!model || !*model) model = OPUS_MODEL_DEFAULT;

    char esc_q[8192], esc_s[2048], esc_m[128];
    json_escape(question, esc_q, sizeof esc_q);
    json_escape(system_prompt ? system_prompt : "", esc_s, sizeof esc_s);
    json_escape(model, esc_m, sizeof esc_m);

    char tmpl[] = "/tmp/sentinel_opus_XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd < 0) { snprintf(answer, ansz, "could not create a temp request file"); return -1; }
    FILE *bf = fdopen(fd, "w");
    if (!bf) { close(fd); unlink(tmpl); snprintf(answer, ansz, "temp file error"); return -1; }
    fprintf(bf,
        "{\"model\":\"%s\",\"max_tokens\":1024,"
        "\"system\":\"%s\","
        "\"messages\":[{\"role\":\"user\",\"content\":\"%s\"}]}",
        esc_m, esc_s, esc_q);
    fclose(bf);

    /* The API key goes into a private (0600) curl config file, not onto the
     * command line, so it never shows up in `ps`. Only fixed strings + our
     * temp paths reach the shell; the request body is @file. */
    const char *key = getenv("ANTHROPIC_API_KEY");
    if (strpbrk(key, "\"\\\r\n")) {
        unlink(tmpl); snprintf(answer, ansz, "ANTHROPIC_API_KEY contains invalid characters"); return -1;
    }
    char ktmpl[] = "/tmp/sentinel_key_XXXXXX";
    int kfd = mkstemp(ktmpl);
    FILE *kf = kfd >= 0 ? fdopen(kfd, "w") : NULL;
    if (!kf) {
        if (kfd >= 0) { close(kfd); unlink(ktmpl); }
        unlink(tmpl); snprintf(answer, ansz, "could not create a temp config file"); return -1;
    }
    fprintf(kf, "header = \"x-api-key: %s\"\n", key);
    fclose(kf);

    char cmd[4096];
    snprintf(cmd, sizeof cmd,
        "curl -s --max-time 60 %s "
        "-K %s "
        "-H 'content-type: application/json' "
        "-H 'anthropic-version: 2023-06-01' "
        "--data-binary @%s",
        OPUS_ENDPOINT, ktmpl, tmpl);

    FILE *pp = popen(cmd, "r");
    if (!pp) { unlink(tmpl); unlink(ktmpl); snprintf(answer, ansz, "could not launch curl (is it installed?)"); return -1; }
    static char resp[1 << 16];
    size_t rn = fread(resp, 1, sizeof resp - 1, pp);
    resp[rn] = '\0';
    pclose(pp);
    unlink(tmpl);
    unlink(ktmpl);

    if (rn == 0) { snprintf(answer, ansz, "empty response (network blocked, or curl missing?)"); return -1; }
    if (!json_extract_text(resp, answer, ansz)) {
        const char *e = strstr(resp, "\"message\":");
        snprintf(answer, ansz, "no text block in response. raw: %.700s", e ? e : resp);
        return -1;
    }
    return 0;
}

/* Self-study loop: ask Opus a rotating set of safe neural-net / security
 * questions and LEARN from each answer (online training on the answer text),
 * checkpointing after each round.  The model updates its own weights — never
 * its code.  Opt-in; stops immediately if the advisor is unavailable. */
static int self_study(int rounds) {
    static const char *QBANK[] = {
        "In 3 short sentences, suggest one concrete, safe improvement to a character-level "
        "stacked-GRU language model trained with Adam in pure C. Be specific and practical.",
        "In 3 short sentences, explain gradient clipping and a good clip value for a small GRU, "
        "and why it helps training stability.",
        "In 3 short sentences, name one data-preprocessing or curriculum step that improves a "
        "small, security-focused character-level language model.",
        "In 3 short sentences, explain the tradeoff between widening (more hidden units) and "
        "deepening (more layers) a small GRU for a fixed parameter budget.",
        "In 3 short sentences, explain how int8 weight quantization keeps model quality while "
        "shrinking the model, and one pitfall to avoid.",
    };
    int nq = (int)(sizeof QBANK / sizeof QBANK[0]);
    const char *sys =
        "You are a concise neural-network engineering tutor helping a small, local, pure-C "
        "GRU language model understand how it can improve itself. Give short, practical, "
        "safe, legal guidance only — no exploit code, no attack instructions.";
    static char answer[1 << 16];
    int learned = 0;
    for (int r = 0; r < rounds; r++) {
        const char *q = QBANK[r % nq];
        printf("\n[self-study %d/%d] asking Opus:\n  Q: %s\n", r + 1, rounds, q);
        fflush(stdout);
        if (ask_opus(q, sys, answer, sizeof answer) != 0) {
            printf("  ! advisor unavailable: %s\n", answer);
            break;
        }
        printf("  A: %s\n", answer);
        size_t al = strlen(answer);
        if (al >= SEQ_LEN + 1) {
            int iters = (int)(al / SEQ_LEN) * 4;
            if (iters < 20) iters = 20;
            train(answer, (int)al, iters, 0);
            learned++;
            printf("  [self-update] studied the answer (%zu chars, %d iters) and checkpointed.\n",
                   al, iters);
        }
        save_model(CKPT_PATH);
    }
    printf("\n[self-study] updated the model from %d Opus answer(s); '%s' saved.\n",
           learned, CKPT_PATH);
    return learned;
}

/* ================================================================== */
/*  Sub-agent layer                                                    */
/* ================================================================== */

/* Resolve an absolute path to this very executable for re-exec. */
static void self_path(char *buf, size_t n, const char *argv0) {
    ssize_t r = readlink("/proc/self/exe", buf, n - 1);
    if (r > 0) { buf[r] = '\0'; return; }
    snprintf(buf, n, "%s", argv0);
}

/*
 * Hard safety guard.  Returns 0 (unsafe) if the command string contains any
 * privilege-escalation or destructive pattern.  This is a best-effort denylist,
 * not a sandbox: the whole command is scanned (no truncation), and an
 * over-long command is refused outright rather than silently passed.
 */
static int is_command_safe(const char *cmd) {
    char low[4096];
    size_t n = strlen(cmd);
    if (n >= sizeof low) return 0;            /* refuse — never scan a partial cmd */
    for (size_t i = 0; i < n; i++) low[i] = (char)tolower((unsigned char)cmd[i]);
    low[n] = '\0';

    static const char *deny[] = {
        /* privilege escalation */
        "sudo", "su -", "su -l", "su root", "doas", "pkexec", "setpriv",
        "runuser", "/sudo", "\tsudo",
        /* destructive filesystem ops */
        "rm -rf /", "rm -rf /*", "rm -rf ~", "rm -fr /", "rm -r -f /",
        "rm -rf $home", "rm -rf .", "mkfs", "dd if=", "dd of=", "of=/dev/",
        "> /dev/sd", ">/dev/sd", "> /dev/sda", "mv / ",
        /* fork bombs / power state */
        ":(){", "fork()", "shutdown", "reboot", "halt", "poweroff",
        "init 0", "init 6", "systemctl ",
        /* perms / ownership */
        "chmod -r 777 /", "chmod 777 /", "chown -r",
        /* pipe-to-shell (the real RCE vector), reverse shells, persistence.
         * Note: a bare curl/wget is allowed (used for live CVE lookup); only
         * piping fetched content into a shell is blocked. */
        "|sh", "| sh", "|bash", "| bash", "curl|", "wget|", "|python", "| python",
        "nc -", "ncat", "socat", "/dev/tcp/", "mkfifo",
        ".ssh/", "authorized_keys", "bashrc", "crontab", "/etc/cron",
        /* credential files / firewall flush */
        "/etc/passwd", "/etc/shadow", "iptables -f", "ufw disable",
        NULL
    };
    for (int i = 0; deny[i]; i++)
        if (strstr(low, deny[i])) return 0;
    return 1;
}

/* Light keyword classifier: 0 = cyber, 1 = coding, 2 = general. */
static int classify_task(const char *task) {
    char low[512];
    size_t n = strlen(task);
    if (n >= sizeof low) n = sizeof low - 1;
    for (size_t i = 0; i < n; i++) low[i] = (char)tolower((unsigned char)task[i]);
    low[n] = '\0';

    static const char *cyber[] = {
        "scan","port","nmap","vuln","exploit","sql","inject","xss","recon",
        "firewall","pentest","hash","encrypt","decrypt","payload","cve",
        "security","malware","forensic","network","packet","ssl","tls", NULL };
    static const char *code[] = {
        "write","function","code","compile","program","script","reverse",
        "algorithm","python","java","rust","golang"," c ","header","struct",
        "loop","array","string","sort","build","refactor","debug", NULL };

    for (int i = 0; cyber[i]; i++) if (strstr(low, cyber[i])) return 0;
    for (int i = 0; code[i];  i++) if (strstr(low, code[i]))  return 1;
    return 2;
}

/* Does this input look like an actionable task, so Sentinel should spawn a
 * sub-agent for it even without an explicit "TASK:"? Conservative on purpose:
 * the line must START with an imperative verb, so notes / prose fall through to
 * online learning instead of running commands. `low` must be lowercased. */
static int looks_like_task(const char *low) {
    static const char *verbs[] = {
        "scan ","list ","write ","find ","check ","show ","search ","hash ",
        "compile ","analyze ","analyse ","build ","run ","enumerate ","detect ",
        "fetch ","grep ","reverse ","encrypt ","decrypt ","lookup ", NULL };
    while (*low == ' ') low++;
    for (int i = 0; verbs[i]; i++) {
        size_t n = strlen(verbs[i]);
        if (strncmp(low, verbs[i], n) == 0) return 1;   /* starts with "verb " */
    }
    return 0;
}

/*
 * Build a concrete, safe shell command for a task.  `cmd` is filled in.
 * Returns the classification used.  For coding tasks it first emits a small
 * C snippet into a private temp dir (returned in `tmpdir`, for the caller to
 * remove with cleanup_tmpdir) — unless `plan_only`, which touches nothing.
 */
/*
 * Pull safe search keywords out of a task string: alphanumeric tokens of
 * length >= 4 that aren't common stop-words, joined by '|' into a grep -E
 * alternation. Only [A-Za-z0-9|] ever reaches the shell, so this can't be
 * used for command injection.
 */
static void extract_keywords(const char *task, char *out, size_t outsz) {
    static const char *stop[] = {
        "show","find","that","this","with","from","what","which","your","you",
        "might","right","there","here","about","please","could","would","some",
        "look","give","tell","need","want","have","does","into","them","they",
        "cve","cves","vuln","vulnerability","vulnerabilities","lookup","search",
        "the","and","for","are","how","any","all","get","new","latest",
        "exploit","exploits","exploited","known","public","there",
        "vulnerable","secure","safe","being","attacked","attack","attacks","issues","security",
        "bugs","list","should","worry","update","patch","fix", NULL };
    char tok[64];
    size_t oi = 0; int first = 1;
    const char *p = task;
    while (*p && oi + 2 < outsz) {
        while (*p && !isalnum((unsigned char)*p)) p++;
        size_t ti = 0;
        while (*p && isalnum((unsigned char)*p) && ti < sizeof tok - 1)
            tok[ti++] = (char)tolower((unsigned char)*p++);
        tok[ti] = '\0';
        if (ti < 3) continue;
        int skip = 0;
        for (int i = 0; stop[i]; i++) if (strcmp(tok, stop[i]) == 0) { skip = 1; break; }
        if (skip) continue;
        if (!first && oi + 1 < outsz) out[oi++] = '|';
        for (size_t i = 0; i < ti && oi + 1 < outsz; i++) out[oi++] = tok[i];
        first = 0;
    }
    out[oi] = '\0';
    if (oi == 0)   /* nothing useful -> default to mobile/common terms */
        snprintf(out, outsz, "android|ios|mobile|bluetooth|wifi|kernel|webkit");
}

static int g_cmd_is_lookup = 0;   /* last build_command produced a corpus search */

/* facts gathered by lookups during one chat turn, handed to the LLM voice */
static char g_facts[6000]; static size_t g_facts_len = 0; static int g_facts_on = 0;
static void facts_add(const char *s) {
    if (!g_facts_on) return;
    size_t n = strlen(s);
    if (g_facts_len + n >= sizeof g_facts) n = sizeof g_facts - g_facts_len - 1;
    memcpy(g_facts + g_facts_len, s, n); g_facts_len += n; g_facts[g_facts_len] = '\0';
}
static int build_command(const char *task, char *cmd, size_t cmdsz,
                         char *tmpdir, size_t tmpsz, int plan_only) {
    if (tmpsz) tmpdir[0] = '\0';
    g_cmd_is_lookup = 0;
    int kind = classify_task(task);
    char low[512];
    size_t n = strlen(task);
    if (n >= sizeof low) n = sizeof low - 1;
    for (size_t i = 0; i < n; i++) low[i] = (char)tolower((unsigned char)task[i]);
    low[n] = '\0';

    /* Extract a sanitized CVE id (CVE-YYYY-NNNN..) from the task, if present;
     * only [0-9-] + the literal "CVE" reach the shell, so it's injection-safe. */
    char cve_id[24] = "";
    {
        const char *u = low;
        while ((u = strstr(u, "cve-")) != NULL) {
            int y = 0, d = 0; const char *q = u + 4;
            while (isdigit((unsigned char)q[y])) y++;
            if (y == 4 && q[4] == '-') {
                const char *r = q + 5;
                while (isdigit((unsigned char)r[d]) && d < 9) d++;
                if (d >= 4) {
                    snprintf(cve_id, sizeof cve_id, "CVE-%.4s-%.*s", q, d, r);
                    break;
                }
            }
            u += 4;
        }
    }

    /* Knowledge retrieval (RAG): grep the local corpus for CVE / malware /
     * OSINT facts.  This is how the SMALL LM stays small — knowledge lives in
     * the corpus and is retrieved, not baked into weights.  With SLM_ONLINE=1
     * and a CVE id in the query, it also fetches that CVE LIVE from the net. */
    if (strstr(low, "cve") || strstr(low, "vuln") || strstr(low, "malware") ||
        strstr(low, "ransomware") || strstr(low, "apt") || strstr(low, "ioc") ||
        strstr(low, "yara") || strstr(low, "trojan") || strstr(low, "osint") ||
        strstr(low, "recon") || strstr(low, "subdomain") || strstr(low, "breach") ||
        strstr(low, "threat")) {
        const char *topic = "knowledge";
        if (strstr(low,"cve")||strstr(low,"vuln"))                 topic = "cve";
        else if (strstr(low,"malware")||strstr(low,"ransomware")||
                 strstr(low,"apt")||strstr(low,"ioc")||
                 strstr(low,"yara")||strstr(low,"trojan"))         topic = "malware";
        else if (strstr(low,"osint")||strstr(low,"recon")||
                 strstr(low,"subdomain")||strstr(low,"breach"))    topic = "osint";
        /* The keywords travel in the environment, not in the command text, so
         * the safety guard judges only the fixed template: a lookup about
         * "sudo" or "pkexec" is a search, not a command. */
        char kw[256];
        extract_keywords(task, kw, sizeof kw);
        setenv("SLM_KW", kw, 1);
        g_cmd_is_lookup = 1;
        snprintf(cmd, cmdsz,
            /* live internet fetch of a specific CVE id (opt-in via SLM_ONLINE) */
            "if [ -n \"$SLM_ONLINE\" ] && [ -n '%s' ] && command -v curl >/dev/null; then "
            "  id='%s'; yr=$(echo \"$id\" | cut -d- -f2); "
            "  echo \"[online] fetching $id live from the internet...\"; "
            "  curl -s --max-time 12 \"https://raw.githubusercontent.com/trickest/cve/main/$yr/$id.md\""
            "  | sed -n '1,18p'; echo; fi; "
            /* exact CVE entry from the structured corpus (cve2txt.py /
             * train-cve.sh): the exploit-annotated set first, then all CVEs */
            "if [ -n '%s' ] && ls corpus/cve_*/*.txt >/dev/null 2>&1; then "
            "  e=$(awk -v id='%s' 'BEGIN{RS=\"\"} $1==id {print; exit}' "
            /* list only files that exist: mawk aborts on a missing one */
            "      $(ls corpus/cve_exploited/*.txt corpus/cve_all/*.txt 2>/dev/null) /dev/null 2>/dev/null); "
            "  if [ -n \"$e\" ]; then echo \"[retrieval agent] exact entry:\"; echo \"$e\"; "
            /* add the known-exploited record too, so 'is it being exploited?' has an answer */
            "    k=$(awk -v id=\"$(echo \"$e\" | head -1 | cut -d' ' -f1)\" 'BEGIN{RS=\"\"} $1==id {print; exit}' "
            "        $(ls corpus/cve_kev/*.txt 2>/dev/null) /dev/null 2>/dev/null); "
            "    if [ -n \"$k\" ]; then echo; echo \"$k\"; else echo; echo \"Not on CISA's known-exploited list.\"; fi; "
            "    exit 0; fi; "
            "fi; "
            /* keyword search over structured CVE entries (whole entries, not file heads) */
            "if [ '%s' = cve ] && [ -n \"$SLM_KW\" ] && ls corpus/cve_*/*.txt >/dev/null 2>&1; then "
            /* every keyword must appear (command words ignored). Pass 1: the
             * exploit-annotated sets, newest 3 matches by date. Pass 2 (only if
             * none): all CVEs, newest years first, first 3 matches. */
            "  aw='BEGIN{RS=\"\"; n=split(tolower(kw), w, \"|\"); "
            "      split(\"what is the for in of on\", sw, \" \"); for (i in sw) stop[sw[i]]=1; "
            "      k=0; for (i=1;i<=n;i++) if (w[i]!=\"\" && !(w[i] in stop)) m[++k]=w[i]} "
            "      function hit(t, i) { t=tolower(t); for (i=1;i<=k;i++) if (index(t, m[i])==0) return 0; return k>0 }'; "
            "  e=$(awk -v kw=\"$SLM_KW\" \"$aw\"' hit($0) { d=\"\"; if (match($0, /[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]/)) d=substr($0, RSTART, 10); "
            "      for (j=1;j<=3;j++) if (d > bd[j]) { for (q=3;q>j;q--) { bd[q]=bd[q-1]; be[q]=be[q-1] } bd[j]=d; be[j]=$0; break } } "
            "      END { for (j=1;j<=3;j++) if (be[j]!=\"\") print be[j] \"\\n\" }' "
            "      $(ls corpus/cve_exploited/*.txt corpus/cve_kev/*.txt 2>/dev/null) /dev/null 2>/dev/null); "
            "  [ -z \"$e\" ] && e=$(awk -v kw=\"$SLM_KW\" \"$aw\"' hit($0) { print; print \"\"; if (++c >= 3) exit }' "
            "      $(ls -r corpus/cve_all/*.txt) 2>/dev/null); "
            "  if [ -n \"$e\" ]; then echo \"[retrieval agent] matching CVEs for: $SLM_KW\"; echo \"$e\"; exit 0; fi; "
            "fi; "
            /* local corpus retrieval (works fully offline) */
            "dir=corpus; [ -d \"$dir\" ] || dir=.; topic=%s; "
            "echo \"[retrieval agent] topic=$topic  searching $dir for: $SLM_KW\"; "
            "sub=$(ls -d \"$dir\"/*\"$topic\"* 2>/dev/null | head -1); "
            "[ -n \"$sub\" ] && dir=\"$sub\"; "
            "hits=$(grep -rIl -i -E \"$SLM_KW\" \"$dir\" --include='*.md' 2>/dev/null | head -3); "
            "[ -z \"$hits\" ] && hits=$(grep -rIl -i -E \"$SLM_KW\" corpus 2>/dev/null --include='*.md' | head -3); "
            "if [ -z \"$hits\" ]; then "
            "echo 'no local match — run ./fetch_corpus.sh, or set SLM_ONLINE=1 with a CVE id'; "
            "else for f in $hits; do echo \"=== $f ===\"; "
            "grep -v -E '^!\\[|^[[:space:]]*$' \"$f\" 2>/dev/null | sed -n '1,8p'; "
            "echo; done; fi",
            cve_id, cve_id, cve_id, cve_id, topic, topic);
        return 0;  /* cyber specialism */
    }

    if (strstr(low, "list") && (strstr(low, "file") || strstr(low, "dir"))) {
        snprintf(cmd, cmdsz, "ls -la");
        return kind;
    }

    if (kind == 0) { /* cyber: read-only local recon only */
        if (strstr(low, "port") || strstr(low, "listen") || strstr(low, "network"))
            snprintf(cmd, cmdsz,
                "echo '[recon] local listening sockets:'; "
                "(ss -tlnp 2>/dev/null || netstat -tlnp 2>/dev/null || "
                "echo 'no socket tool available') | head -n 15");
        else if (strstr(low, "hash") || strstr(low, "sha") || strstr(low, "integrity"))
            snprintf(cmd, cmdsz,
                "echo -n 'hash-this-sample-input' | sha256sum");
        else if (strstr(low, "nmap") || strstr(low, "scan"))
            snprintf(cmd, cmdsz,
                "command -v nmap >/dev/null && echo 'nmap is available' "
                "|| echo 'nmap not installed (recon stub) — would scan authorised targets only'");
        else
            snprintf(cmd, cmdsz,
                "echo '[cyber agent] environment fingerprint:'; uname -a; id -un");
        return kind;
    }

    if (kind == 1) { /* coding: actually write, compile and run a C snippet */
        if (plan_only) {     /* describe it; create nothing on disk */
            snprintf(cmd, cmdsz, "gcc snippet.c -o snippet && ./snippet   (in a private temp dir)");
            return kind;
        }
        /* Unique 0700 dir avoids the /tmp symlink-race of a fixed path. */
        char dir[64] = "/tmp/sentinel_agent_XXXXXX";
        char src[96], bin[96];
        if (!mkdtemp(dir)) {
            snprintf(cmd, cmdsz, "echo '[coding agent] could not create temp dir'");
            return kind;
        }
        snprintf(src, sizeof src, "%s/snippet.c", dir);
        snprintf(bin, sizeof bin, "%s/snippet", dir);
        FILE *fp = fopen(src, "w");
        if (fp) {
            if (strstr(low, "reverse") && strstr(low, "string")) {
                fputs(
                    "#include <stdio.h>\n#include <string.h>\n"
                    "void rev(char*s){int i=0,j=strlen(s)-1;while(i<j){char t=s[i];s[i]=s[j];s[j]=t;i++;j--;}}\n"
                    "int main(){char b[]=\"cybersecurity\";rev(b);printf(\"reversed: %s\\n\",b);return 0;}\n",
                    fp);
            } else {
                fputs(
                    "#include <stdio.h>\n"
                    "int main(){printf(\"[coding agent] hello from a compiled C sub-agent\\n\");"
                    "for(int i=1;i<=5;i++)printf(\"  fib-ish %d\\n\",i*i);return 0;}\n",
                    fp);
            }
            fclose(fp);
            snprintf(cmd, cmdsz,
                "gcc %s -o %s 2>&1 && echo '[coding agent] compiled OK, running:' && %s",
                src, bin, bin);
        } else {
            snprintf(cmd, cmdsz, "echo '[coding agent] could not write snippet'");
        }
        snprintf(tmpdir, tmpsz, "%s", dir);   /* caller removes it (cleanup_tmpdir) */
        return kind;
    }

    /* general */
    snprintf(cmd, cmdsz,
        "echo '[general agent] working dir + date:'; pwd; date");
    return kind;
}

/* ------------------------------------------------------------------ */
/*  Difficulty-tiered sub-agents.                                      */
/*                                                                     */
/*  Easy tasks get a small compute/parameter budget; hard tasks get a  */
/*  larger one.  A sub-agent re-execs into "--agent" mode, which never  */
/*  touches the big GRU weight arrays (demand-zero BSS stays            */
/*  unallocated), so each agent is only a few MB — that is why ~100 can */
/*  run at once.  The budget caps each agent's wall-clock compute so an */
/*  easy job can't hog resources.                                      */
/* ------------------------------------------------------------------ */
#define MAX_AGENTS 100

static const char *TIER_NAME[3]    = { "light", "medium", "heavy" };
static const int   TIER_BUDGET_K[3] = { 64, 512, 4096 };  /* notional param budget (x1000) */
static const int   TIER_TIMEOUT[3]  = { 3, 8, 20 };        /* compute cap, seconds          */

/* 0 = light, 1 = medium, 2 = heavy, from task length + keyword signals. */
static int estimate_difficulty(const char *task) {
    char low[512];
    size_t n = strlen(task);
    if (n >= sizeof low) n = sizeof low - 1;
    for (size_t i = 0; i < n; i++) low[i] = (char)tolower((unsigned char)task[i]);
    low[n] = '\0';
    static const char *hard[] = {
        "compile","analyze","exploit","reverse","optimize","encrypt","decrypt",
        "vulnerability","algorithm","train","benchmark","fuzz","disassemble",
        "parser","recursion","simulate", NULL };
    static const char *med[] = {
        "write","build","scan","search","hash","cve","network","function",
        "script","convert","sort","port", NULL };
    for (int i = 0; hard[i]; i++) if (strstr(low, hard[i])) return 2;
    if (n > 80) return 2;
    for (int i = 0; med[i]; i++) if (strstr(low, med[i])) return 1;
    if (n > 40) return 1;
    return 0;
}

/* The safety guard. The command that would run is always checked. The task
 * text is checked too, so "TASK: sudo rm -rf /" is refused outright — except
 * for corpus lookups, where the text is only a search query and never reaches
 * a shell: asking about a CVE in sudo or pkexec must work. */
static int task_allowed(const char *task, const char *cmd) {
    if (!is_command_safe(cmd)) return 0;
    return g_cmd_is_lookup || is_command_safe(task);
}

/* Remove the coding agent's private temp dir (snippet.c, snippet, the dir). */
static void cleanup_tmpdir(const char *dir) {
    if (!dir || !dir[0]) return;
    char path[128];
    snprintf(path, sizeof path, "%s/snippet.c", dir); unlink(path);
    snprintf(path, sizeof path, "%s/snippet", dir);   unlink(path);
    rmdir(dir);
}

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

/* Run `cmd` under /bin/sh with a hard wall-clock cap, handing its stdout to
 * `emit` as it arrives. The command runs in its own process group, so when
 * the cap hits, everything it started is killed too. It runs exactly once.
 * Returns the exit status, 124 if the cap was hit, -1 if it couldn't start. */
typedef void (*emit_fn)(void *ctx, const char *buf, size_t n);
static int run_capped(const char *cmd, int secs, emit_fn emit, void *ctx) {
    int fd[2];
    if (pipe(fd) < 0) return -1;
    fflush(stdout);
    pid_t pid = fork();
    if (pid < 0) { close(fd[0]); close(fd[1]); return -1; }
    if (pid == 0) {
        setpgid(0, 0);
        signal(SIGPIPE, SIG_DFL);
        signal(SIGINT, SIG_DFL);
        dup2(fd[1], STDOUT_FILENO);
        close(fd[0]); close(fd[1]);
        execl("/bin/sh", "sh", "-c", cmd, (char *)NULL);
        _exit(127);
    }
    setpgid(pid, pid);          /* also set here, so the kill below can't race the child */
    close(fd[1]);

    double deadline = now_seconds() + secs;
    int timed_out = 0, status = 0, reaped = 0;
    char buf[4096];
    for (;;) {                                  /* stream output until EOF or the cap */
        double left = deadline - now_seconds();
        if (left <= 0) { timed_out = 1; break; }
        struct pollfd pf = { fd[0], POLLIN, 0 };
        int r = poll(&pf, 1, (int)(left * 1000) + 1);
        if (r < 0) { if (errno == EINTR) continue; break; }
        if (r == 0) { timed_out = 1; break; }
        ssize_t n = read(fd[0], buf, sizeof buf);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        emit(ctx, buf, (size_t)n);
    }
    close(fd[0]);
    while (!timed_out && !reaped) {             /* output closed; wait for exit, still capped */
        pid_t w = waitpid(pid, &status, WNOHANG);
        if (w == pid || (w < 0 && errno != EINTR)) { reaped = 1; break; }
        if (now_seconds() >= deadline) timed_out = 1;
        else usleep(10000);
    }
    if (timed_out) kill(-pid, SIGKILL);
    if (!reaped) while (waitpid(pid, &status, 0) < 0 && errno == EINTR) { }
    if (timed_out) return 124;
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    return WIFSIGNALED(status) ? 128 + WTERMSIG(status) : -1;
}

/* emit target for run_agent: print each line behind the box-drawing gutter,
 * or (terse) just remember the first line. */
typedef struct { int terse, at_bol; char first[512]; size_t fl; int first_done; } AgentOut;
static void agent_emit(void *ctx, const char *buf, size_t n) {
    AgentOut *o = ctx;
    for (size_t i = 0; i < n; i++) {
        char ch = buf[i];
        if (o->terse) {
            if (o->first_done) return;
            if (ch == '\n') o->first_done = 1;
            else if (o->fl + 1 < sizeof o->first) o->first[o->fl++] = ch;
            continue;
        }
        if (o->at_bol) { fputs("  │  ", stdout); o->at_bol = 0; }
        putchar(ch);
        { char s[2] = { ch, 0 }; facts_add(s); }
        if (ch == '\n') o->at_bol = 1;
    }
}

/* Runs as the spawned sub-agent at a given difficulty tier. */
static int run_agent(int tier, const char *task) {
    if (tier < 0 || tier > 2) tier = 1;
    int terse = getenv("SLM_AGENT_TERSE") != NULL;   /* compact output for big fan-outs */
    int facts = getenv("SLM_AGENT_FACTS") != NULL;   /* chat: only the command output */
    int plan_only = getenv("SLM_NO_EXEC") != NULL;
    const char *kinds[] = { "CYBERSECURITY", "CODING", "GENERAL" };
    char cmd[4096], tmpdir[64];
    int kind = build_command(task, cmd, sizeof cmd, tmpdir, sizeof tmpdir, plan_only);
    if (kind < 0 || kind > 2) kind = 2;

    if (!terse && !facts) {
        printf("\n  ┌─ sub-agent pid=%d  specialism=%s  tier=%s "
               "(param-budget≈%dK, %ds cap)\n",
               (int)getpid(), kinds[kind], TIER_NAME[tier],
               TIER_BUDGET_K[tier], TIER_TIMEOUT[tier]);
        printf("  │  task: %s\n", task);
    }

    if (plan_only) {
        if (terse) printf("  · agent pid=%d tier=%s PLAN-ONLY\n", (int)getpid(), TIER_NAME[tier]);
        else printf("  │  [plan-only mode: SLM_NO_EXEC set]\n  └─ would run: %s\n", cmd);
        return 0;
    }
    if (!task_allowed(task, cmd)) {
        cleanup_tmpdir(tmpdir);
        if (terse) printf("  · agent pid=%d tier=%s REFUSED (unsafe)\n", (int)getpid(), TIER_NAME[tier]);
        else printf("  │  REFUSED by safety guard (sudo/destructive pattern).\n  └─ no action.\n");
        return 2;
    }

    if (!terse && !facts) { printf("  │  exec: %s\n  │  ----- output -----\n", cmd); fflush(stdout); }

    AgentOut ao; memset(&ao, 0, sizeof ao);
    ao.terse = terse; ao.at_bol = 1;
    int code = run_capped(cmd, TIER_TIMEOUT[tier], agent_emit, &ao);   /* difficulty-scaled cap */
    cleanup_tmpdir(tmpdir);
    if (code == -1) { printf("  · agent pid=%d failed to launch shell\n", (int)getpid()); return 1; }
    if (terse) {
        ao.first[ao.fl] = '\0';
        printf("  · agent pid=%d tier=%s %s%s%s(exit %d)\n", (int)getpid(),
               TIER_NAME[tier], code == 124 ? "[budget-capped] " : "",
               ao.first, ao.fl ? " " : "", code);
    } else {
        if (!ao.at_bol) putchar('\n');
        if (facts) return code;
        if (code == 124) printf("  │  [compute budget exceeded — stopped at %ds cap]\n",
                                 TIER_TIMEOUT[tier]);
        printf("  └─ sub-agent pid=%d finished (exit %d)\n", (int)getpid(), code);
    }
    return 0;
}

/* Spawn ONE sub-agent process for `task` at `tier` and wait for it. */
static void spawn_agent_tier(const char *selfexe, const char *task, int tier) {
    pid_t pid = fork();
    if (pid < 0) { perror("fork"); return; }
    if (pid == 0) {
        char ts[8]; snprintf(ts, sizeof ts, "%d", tier);
        execl(selfexe, selfexe, "--agent", ts, task, (char *)NULL);
        perror("execl");
        _exit(127);
    }
    waitpid(pid, NULL, 0);
}

/* Fan out `count` sub-agents (capped at MAX_AGENTS) CONCURRENTLY for `task`,
 * each at `tier`, then reap them all.  Returns how many were launched. */
static int spawn_batch(const char *selfexe, const char *task, int count, int tier) {
    if (count < 1) count = 1;
    if (count > MAX_AGENTS) count = MAX_AGENTS;
    setenv("SLM_AGENT_TERSE", "1", 1);          /* compact per-agent output */
    pid_t pids[MAX_AGENTS];
    int launched = 0;
    for (int i = 0; i < count; i++) {
        pid_t pid = fork();
        if (pid < 0) { perror("fork"); break; }
        if (pid == 0) {
            char ts[8]; snprintf(ts, sizeof ts, "%d", tier);
            execl(selfexe, selfexe, "--agent", ts, task, (char *)NULL);
            perror("execl");
            _exit(127);
        }
        pids[launched++] = pid;
    }
    for (int i = 0; i < launched; i++) waitpid(pids[i], NULL, 0);
    unsetenv("SLM_AGENT_TERSE");
    return launched;
}

/* Bounded string builder for captured agent output: never writes past the
 * buffer, and says so when output had to be dropped. */
typedef struct { char *buf; size_t len, cap; int truncated; } OutBuf;
static void outbuf_add(void *ctx, const char *data, size_t n) {
    OutBuf *o = ctx;
    size_t room = o->cap - 1 - o->len;
    if (n > room) { n = room; o->truncated = 1; }
    memcpy(o->buf + o->len, data, n);
    o->len += n;
    o->buf[o->len] = '\0';
}
static void outbuf_str(OutBuf *o, const char *str) { outbuf_add(o, str, strlen(str)); }

/* Run a task and capture the agent output into `out` (for the GUI/TUI).
 * Honors the safety guard and SLM_NO_EXEC. Returns bytes written (< outsz). */
static size_t run_task_capture(const char *task, char *out, size_t outsz) {
    static const char trunc_note[] = "\n[output truncated]\n";
    OutBuf o = { out, 0, outsz - sizeof trunc_note, 0 };   /* keep room for the note */
    out[0] = '\0';
    int tier = estimate_difficulty(task);
    int plan_only = getenv("SLM_NO_EXEC") != NULL;
    char cmd[4096], tmpdir[64], head[96];
    int kind = build_command(task, cmd, sizeof cmd, tmpdir, sizeof tmpdir, plan_only);
    if (kind < 0 || kind > 2) kind = 2;
    const char *kn[] = { "cybersecurity", "coding", "general" };
    snprintf(head, sizeof head, "[%s agent · tier %s]\n", kn[kind], TIER_NAME[tier]);
    outbuf_str(&o, head);
    if (plan_only) {
        outbuf_str(&o, "[plan-only] would run:\n");
        outbuf_str(&o, cmd);
        outbuf_str(&o, "\n");
    } else if (!task_allowed(task, cmd)) {
        outbuf_str(&o, "REFUSED by safety guard (sudo/destructive pattern).\n");
    } else {
        int code = run_capped(cmd, TIER_TIMEOUT[tier], outbuf_add, &o);
        if (code == -1) outbuf_str(&o, "failed to launch shell\n");
        else if (code == 124) {
            snprintf(head, sizeof head, "[compute budget exceeded — stopped at %ds cap]\n",
                     TIER_TIMEOUT[tier]);
            outbuf_str(&o, head);
        }
    }
    cleanup_tmpdir(tmpdir);
    if (o.truncated) { o.cap = outsz; outbuf_str(&o, trunc_note); }
    return o.len;
}

/* ================================================================== */
/*  Web GUI — a tiny HTTP server in pure C (POSIX sockets, no deps).    */
/*                                                                     */
/*  Binds to 127.0.0.1 ONLY (localhost): the agent runs shell commands, */
/*  so it must not be exposed to the network.  Serves a chat page and a */
/*  /api endpoint that runs a task and returns the output.             */
/* ================================================================== */
static const char *GUI_HTML =
"<!doctype html><html><head><meta charset=utf-8><title>Sentinel</title>"
"<meta name=viewport content='width=device-width,initial-scale=1'>"
"<style>body{background:#0a0f1f;color:#e6f6ff;font-family:ui-monospace,Menlo,Consolas,monospace;margin:0}"
"header{padding:14px 18px;border-bottom:1px solid #18324a;color:#22d3ee;font-weight:700;font-size:20px}"
"#log{padding:16px 18px;height:calc(100vh - 150px);overflow:auto;white-space:pre-wrap;font-size:13px}"
".u{color:#34d399}.a{color:#cfe8ff}.s{color:#5b7a99}"
"form{display:flex;gap:8px;padding:12px 18px;border-top:1px solid #18324a}"
"input{flex:1;background:#0b1426;border:1px solid #18324a;color:#e6f6ff;padding:10px;border-radius:8px;font:inherit}"
"button{background:#22d3ee;border:0;color:#04121c;padding:10px 16px;border-radius:8px;font-weight:700;cursor:pointer}"
"</style></head><body>"
"<header>\xe2\x97\x86 Sentinel \xc2\xb7 local AI agent</header>"
"<div id=log><span class=s>Type a task (e.g. \"list files\", \"show me a cve about android\", "
"\"write a C function to reverse a string\"). Runs locally on your machine.</span>\n\n</div>"
"<form onsubmit=\"send();return false\"><input id=q autofocus placeholder='ask Sentinel...'>"
"<button>Send</button></form>"
"<script>"
"var log=document.getElementById('q');var L=document.getElementById('log');"
"function add(c,t){var s=document.createElement('span');s.className=c;s.textContent=t;L.appendChild(s);L.scrollTop=L.scrollHeight;}"
"async function send(){var q=document.getElementById('q');var t=q.value.trim();if(!t)return;q.value='';"
"add('u','\\u25b8 '+t+'\\n');add('s','running...\\n');"
"try{var r=await fetch('/api',{method:'POST',headers:{'X-Sentinel':'1'},body:t});var x=await r.text();"
"L.lastChild.remove();add('a',x+'\\n\\n');}catch(e){L.lastChild.remove();add('s','error: '+e+'\\n');}}"
"</script></body></html>";

static volatile sig_atomic_t g_serve_stop = 0;
static void on_sigint(int s) { (void)s; g_serve_stop = 1; }

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0          /* macOS: SO_NOSIGPIPE is set on the socket instead */
#endif

static void http_send(int c, const char *status, const char *ctype, const char *body, size_t blen) {
    char hdr[256];
    int hl = snprintf(hdr, sizeof hdr,
        "HTTP/1.0 %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n"
        "X-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n", status, ctype, blen);
    if (send(c, hdr, (size_t)hl, MSG_NOSIGNAL) < 0) return;
    size_t off = 0;
    while (off < blen) {
        ssize_t w = send(c, body + off, blen - off, MSG_NOSIGNAL);
        if (w <= 0) break;
        off += (size_t)w;
    }
}
static void http_error(int c, const char *status) {
    http_send(c, status, "text/plain; charset=utf-8", status, strlen(status));
}

/* Copy the value of header `name` (e.g. "host") into out; 0 if absent. */
static int http_header(const char *req, const char *hdr_end, const char *name,
                       char *out, size_t outsz) {
    size_t nl = strlen(name);
    for (const char *p = strstr(req, "\r\n"); p && p < hdr_end; p = strstr(p, "\r\n")) {
        p += 2;
        if (strncasecmp(p, name, nl) == 0 && p[nl] == ':') {
            p += nl + 1;
            while (*p == ' ' || *p == '\t') p++;
            size_t o = 0;
            while (*p && *p != '\r' && *p != '\n' && o + 1 < outsz) out[o++] = *p++;
            while (o && (out[o-1] == ' ' || out[o-1] == '\t')) o--;
            out[o] = '\0';
            return 1;
        }
    }
    return 0;
}

/* Is `v` this server's own address ("127.0.0.1:port" or "localhost:port"),
 * optionally behind `scheme` ("http://")? Anything else is a foreign site
 * (or a DNS-rebinding attempt) and must not reach the agent. */
static int http_is_self(const char *v, const char *scheme, int port) {
    char want[64];
    static const char *hosts[] = { "127.0.0.1", "localhost", NULL };
    for (int i = 0; hosts[i]; i++) {
        snprintf(want, sizeof want, "%s%s:%d", scheme, hosts[i], port);
        if (strcasecmp(v, want) == 0) return 1;
    }
    return 0;
}

static int serve_http(int port) {
    struct sigaction sa; memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_sigint;                    /* no SA_RESTART: Ctrl-C interrupts accept() */
    sigaction(SIGINT, &sa, NULL);
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) { perror("socket"); return 1; }
    int one = 1; setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a; memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);   /* localhost ONLY */
    a.sin_port = htons((unsigned short)port);
    if (bind(s, (struct sockaddr *)&a, sizeof a) < 0) { perror("bind"); close(s); return 1; }
    if (listen(s, 16) < 0) { perror("listen"); close(s); return 1; }
    printf("Sentinel GUI on http://127.0.0.1:%d  (localhost only — Ctrl-C to stop)\n", port);
    fflush(stdout);

    static char req[8192], out[1 << 16];
    while (!g_serve_stop) {
        int c = accept(s, NULL, NULL);
        if (c < 0) { if (g_serve_stop) break; continue; }
        struct timeval tv = { 5, 0 };             /* a silent client can't hang the server */
        setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
#ifdef SO_NOSIGPIPE
        setsockopt(c, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
        /* Read the whole request: headers, then Content-Length bytes of body. */
        size_t n = 0, need = 0;
        char *hdr_end = NULL;
        const char *err = NULL;
        for (;;) {
            if (n >= sizeof req - 1) { err = "413 Payload Too Large"; break; }
            ssize_t r = recv(c, req + n, sizeof req - 1 - n, 0);
            if (r < 0 && errno == EINTR && !g_serve_stop) continue;
            if (r <= 0) { err = n ? "408 Request Timeout" : ""; break; }
            n += (size_t)r;
            req[n] = '\0';
            if (!hdr_end && (hdr_end = strstr(req, "\r\n\r\n")) != NULL) {
                char cl[32];
                long len = http_header(req, hdr_end, "content-length", cl, sizeof cl) ? atol(cl) : 0;
                size_t hl = (size_t)(hdr_end + 4 - req);
                if (len < 0 || (size_t)len > sizeof req - 1 - hl) { err = "413 Payload Too Large"; break; }
                need = hl + (size_t)len;
            }
            if (hdr_end && n >= need) break;
        }
        if (err) { if (*err) http_error(c, err); close(c); continue; }
        req[need] = '\0';

        char host[128] = "", origin[160] = "", marker[8] = "";
        int has_origin = http_header(req, hdr_end, "origin", origin, sizeof origin);
        if (!http_header(req, hdr_end, "host", host, sizeof host) ||
            !http_is_self(host, "", port) ||
            (has_origin && !http_is_self(origin, "http://", port))) {
            http_error(c, "403 Forbidden");       /* another site, or DNS rebinding */
        } else if (strncmp(req, "POST /api ", 10) == 0) {
            /* The page sends X-Sentinel; a cross-site form or fetch can't. */
            if (!http_header(req, hdr_end, "x-sentinel", marker, sizeof marker)) {
                http_error(c, "403 Forbidden");
            } else {
                size_t blen = run_task_capture(hdr_end + 4, out, sizeof out);
                http_send(c, "200 OK", "text/plain; charset=utf-8", out, blen);
            }
        } else if (strncmp(req, "GET / ", 6) == 0) {
            http_send(c, "200 OK", "text/html; charset=utf-8", GUI_HTML, strlen(GUI_HTML));
        } else {
            http_error(c, "404 Not Found");
        }
        close(c);
    }
    close(s);
    printf("\nGUI stopped.\n");
    return 0;
}

/* ================================================================== */
/*  TUI — an ANSI-styled interactive terminal interface (no ncurses).  */
/* ================================================================== */
/* fgets filled the buffer without reaching the newline: discard the rest of
 * that input line, so its tail isn't read back as a separate command. */
static void drain_long_line(const char *line, size_t len) {
    if (len == 0 || line[len - 1] == '\n') return;
    int ch;
    while ((ch = getchar()) != EOF && ch != '\n') { }
}

static void run_tui(const char *selfexe, int params) {
    printf("\033[2J\033[H");                       /* clear screen, home */
    printf("\033[36m");
    printf("  ╔══════════════════════════════════════════════════════════╗\n");
    printf("  ║   ◆  S E N T I N E L   ·   local deep-GRU AI agent        ║\n");
    printf("  ╚══════════════════════════════════════════════════════════╝\033[0m\n");
    printf("  \033[90m%d params · Adam · fork-spawned sub-agents · 100%% local\033[0m\n\n", params);
    printf("  \033[90mTASK: <x> | FANOUT: <n> <x> | \"show me a cve about <x>\" | /quit\033[0m\n\n");
    fflush(stdout);

    char line[4096];
    int spawned = 0;
    for (;;) {
        printf("\033[32m sentinel \033[36m\xe2\x9d\xaf\033[0m ");   /* green/cyan prompt */
        fflush(stdout);
        if (!fgets(line, sizeof line, stdin)) break;
        size_t len = strlen(line);
        drain_long_line(line, len);
        while (len && (line[len-1] == '\n' || line[len-1] == '\r')) line[--len] = '\0';
        if (len == 0) continue;
        if (strcmp(line, "/quit") == 0 || strcmp(line, "/exit") == 0) break;

        char low[256]; size_t ln = len < sizeof low - 1 ? len : sizeof low - 1;
        for (size_t i = 0; i < ln; i++) low[i] = (char)tolower((unsigned char)line[i]);
        low[ln] = '\0';
        char *fan = strstr(line, "FANOUT:");
        char *trig = strstr(line, "TASK:");
        int cve = (!fan && !trig) && (strstr(low, "cve") || strstr(low, "vuln"));

        printf("\033[90m  ┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄\033[0m\n");
        if (fan) {
            char *p = fan + 7;
            while (*p == ' ') p++;
            int count = atoi(p);
            while (*p && *p != ' ') p++;
            while (*p == ' ') p++;
            if (count < 1) count = 1;
            if (count > MAX_AGENTS) count = MAX_AGENTS;
            int tier = estimate_difficulty(p);
            printf("  \033[36mfan-out %d agents (tier %s)\033[0m\n", count, TIER_NAME[tier]);
            fflush(stdout);
            spawned += spawn_batch(selfexe, p, count, tier);
        } else {
            char *task = trig ? trig + 5 : line; while (*task == ' ') task++;
            int tier = estimate_difficulty(task);
            printf("  \033[36m▸ %s  \033[90m(tier %s)\033[0m\n", task, TIER_NAME[tier]);
            fflush(stdout);
            spawn_agent_tier(selfexe, task, tier);
            spawned++;
            (void)cve;
        }
        printf("\n");
    }
    printf("\n  \033[90m%d sub-agents this session. bye.\033[0m\n", spawned);
}

/* ================================================================== */
/*  Data consolidation                                                 */
/*                                                                     */
/*  More parameters need more data.  These helpers fold many text /    */
/*  code files (or a whole directory tree) into ONE training corpus    */
/*  held in a growable buffer, so a bigger network has enough to learn */
/*  from.  Used by `--train <path...>`.                                */
/* ================================================================== */
#define CORPUS_CAP_MAX (64u * 1024u * 1024u)   /* 64 MB safety ceiling */

typedef struct { char *buf; size_t len; size_t cap; int files; } Corpus;

static void corpus_reserve(Corpus *c, size_t extra) {
    if (c->len + extra + 1 <= c->cap) return;
    size_t want = c->cap ? c->cap : 65536;
    while (want < c->len + extra + 1) want *= 2;
    if (want > CORPUS_CAP_MAX) want = CORPUS_CAP_MAX;
    char *n = realloc(c->buf, want);
    if (n) { c->buf = n; c->cap = want; }
}

/* Is this a text-ish file worth feeding to a character model? */
static int has_text_ext(const char *name) {
    static const char *ext[] = {
        ".txt",".md",".c",".h",".cpp",".hpp",".cc",".py",".js",".ts",
        ".json",".yaml",".yml",".cfg",".ini",".log",".csv",".html",".css",
        ".java",".rs",".go",".sh",".rb",".php",".sql",".xml",".tex", NULL };
    const char *dot = strrchr(name, '.');
    if (!dot) return 0;
    for (int i = 0; ext[i]; i++) if (strcasecmp(dot, ext[i]) == 0) return 1;
    return 0;
}

static void corpus_append_file(Corpus *c, const char *path) {
    if (c->len >= CORPUS_CAP_MAX) return;
    FILE *f = fopen(path, "rb");
    if (!f) return;
    char chunk[65536];
    size_t r, added = 0;
    while ((r = fread(chunk, 1, sizeof chunk, f)) > 0) {
        if (c->len >= CORPUS_CAP_MAX) break;
        corpus_reserve(c, r);
        if (c->len + r > c->cap - 1) r = (c->cap > c->len + 1) ? c->cap - 1 - c->len : 0;
        if (r == 0) break;
        memcpy(c->buf + c->len, chunk, r);
        c->len += r; added += r;
    }
    fclose(f);
    if (added) {
        corpus_reserve(c, 2);
        if (c->len + 1 < c->cap) c->buf[c->len++] = '\n';
        c->files++;
        printf("  + consolidated %-48s (%zu bytes)\n", path, added);
    }
}

/* Recursively walk a directory tree, consolidating every text file. */
static void corpus_append_dir(Corpus *c, const char *dir, int depth) {
    if (depth > 16 || c->len >= CORPUS_CAP_MAX) return;
    DIR *d = opendir(dir);
    if (!d) return;
    struct dirent *e;
    char path[PATH_MAX];
    while ((e = readdir(d)) != NULL) {
        if (e->d_name[0] == '.') continue;          /* skip . .. and dotfiles (.git) */
        snprintf(path, sizeof path, "%s/%s", dir, e->d_name);
        struct stat st;
        if (lstat(path, &st) != 0) continue;        /* lstat: symlinks are skipped, so a
                                                     * link back up the tree can't loop */
        if (S_ISDIR(st.st_mode))      corpus_append_dir(c, path, depth + 1);
        else if (S_ISREG(st.st_mode) && has_text_ext(e->d_name))
                                       corpus_append_file(c, path);
    }
    closedir(d);
}

/* Consolidate a path that may be a file or a directory. */
static void corpus_append_path(Corpus *c, const char *path) {
    struct stat st;
    if (stat(path, &st) != 0) { fprintf(stderr, "  ! skip %s (not found)\n", path); return; }
    if (S_ISDIR(st.st_mode)) corpus_append_dir(c, path, 0);
    else                     corpus_append_file(c, path);
}

/* ================================================================== */
/*  --bpe-train OUT N FILE...: learn N byte-pair merges from a corpus.  */
/*  Pair counts are kept over the UNIQUE pre-token words (with their     */
/*  frequencies), not the raw stream, and only the words that contain    */
/*  the chosen pair are rewritten after each merge, so tens of MB of     */
/*  text take seconds to minutes on one core.                            */
/* ================================================================== */
typedef struct { int *sym; int len; int64_t cnt; } BpeWord;

static uint32_t bytes_hash(const unsigned char *p, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 16777619u; }
    return h;
}

static void pairs_add(PairMap *pm, const BpeWord *w, int64_t sign) {
    for (int i = 0; i + 1 < w->len; i++) {
        int64_t *v = pm_slot(pm, PAIR(w->sym[i], w->sym[i + 1]), 1);
        if (v) *v += sign * w->cnt;
    }
}

static int bpe_train_cmd(const char *out, int nmerges, int nfiles, char **files) {
    if (nmerges < 1 || nmerges > BPE_MAX_MERGES) {
        fprintf(stderr, "--bpe-train: N (merges) must be 1..%d\n", BPE_MAX_MERGES);
        return 2;
    }
    Corpus c = {0};
    printf("Consolidating tokenizer corpus from %d path(s):\n", nfiles);
    for (int i = 0; i < nfiles; i++) corpus_append_path(&c, files[i]);
    if (c.len < 2) { fprintf(stderr, "corpus too small\n"); free(c.buf); return 1; }
    const unsigned char *s = (const unsigned char *)c.buf;

    /* 1. unique words with counts (open addressing on the word's bytes) */
    size_t wcap = 1 << 16, nw = 0, singles = 0;
    size_t *woff = malloc(wcap * sizeof *woff);
    int *wlen = calloc(wcap, sizeof *wlen);
    int64_t *wcnt = calloc(wcap, sizeof *wcnt);
    if (!woff || !wlen || !wcnt) { fprintf(stderr, "out of memory\n"); return 1; }
    for (size_t i = 0; i < c.len; ) {
        size_t j = pretok_end(s, c.len, i);
        int L = (int)(j - i);
        if (L < 2) { singles++; i = j; continue; }      /* nothing to merge in it */
        if ((nw + 1) * 2 > wcap) {                       /* grow */
            size_t nc = wcap * 2;
            size_t *no = malloc(nc * sizeof *no);
            int *nl = calloc(nc, sizeof *nl);
            int64_t *ncn = calloc(nc, sizeof *ncn);
            if (!no || !nl || !ncn) { fprintf(stderr, "out of memory\n"); return 1; }
            for (size_t k = 0; k < wcap; k++) if (wlen[k]) {
                size_t h = bytes_hash(s + woff[k], (size_t)wlen[k]) & (nc - 1);
                while (nl[h]) h = (h + 1) & (nc - 1);
                no[h] = woff[k]; nl[h] = wlen[k]; ncn[h] = wcnt[k];
            }
            free(woff); free(wlen); free(wcnt);
            woff = no; wlen = nl; wcnt = ncn; wcap = nc;
        }
        size_t h = bytes_hash(s + i, (size_t)L) & (wcap - 1);
        while (wlen[h] && !(wlen[h] == L && memcmp(s + woff[h], s + i, (size_t)L) == 0))
            h = (h + 1) & (wcap - 1);
        if (!wlen[h]) { woff[h] = i; wlen[h] = L; nw++; }
        wcnt[h]++;
        i = j;
    }

    /* 2. words as symbol arrays, all in one pool */
    size_t total = 0;
    for (size_t k = 0; k < wcap; k++) total += (size_t)wlen[k];
    BpeWord *W = malloc((nw ? nw : 1) * sizeof *W);
    int *pool = malloc((total ? total : 1) * sizeof *pool);
    if (!W || !pool) { fprintf(stderr, "out of memory\n"); return 1; }
    size_t wi = 0, po = 0;
    for (size_t k = 0; k < wcap; k++) if (wlen[k]) {
        W[wi].sym = pool + po; W[wi].len = wlen[k]; W[wi].cnt = wcnt[k];
        for (int q = 0; q < wlen[k]; q++) pool[po + q] = s[woff[k] + q];
        po += (size_t)wlen[k]; wi++;
    }
    free(woff); free(wlen); free(wcnt);
    printf("%zu bytes -> %zu unique multi-byte words. Learning %d merges...\n", c.len, nw, nmerges);
    fflush(stdout);

    /* 3. pair counts, then greedy merges */
    PairMap pm;
    if (!pm_init(&pm, 1 << 16)) { fprintf(stderr, "out of memory\n"); return 1; }
    for (size_t k = 0; k < nw; k++) pairs_add(&pm, &W[k], 1);
    int *ma = malloc((size_t)nmerges * sizeof *ma), *mb = malloc((size_t)nmerges * sizeof *mb);
    if (!ma || !mb) { fprintf(stderr, "out of memory\n"); return 1; }
    int m;
    for (m = 0; m < nmerges; m++) {
        int64_t bestv = 1; uint32_t bestk = PM_EMPTY;    /* a pair must occur >= 2 times */
        for (size_t h = 0; h < pm.cap; h++)
            if (pm.key[h] != PM_EMPTY &&
                (pm.val[h] > bestv || (pm.val[h] == bestv && bestk != PM_EMPTY && pm.key[h] < bestk))) {
                bestv = pm.val[h]; bestk = pm.key[h];
            }
        if (bestk == PM_EMPTY) break;
        int a = (int)(bestk >> 16), b = (int)(bestk & 0xFFFFu), nt = 256 + m;
        ma[m] = a; mb[m] = b;
        for (size_t k = 0; k < nw; k++) {
            BpeWord *w = &W[k];
            int hit = 0;
            for (int i = 0; i + 1 < w->len; i++) if (w->sym[i] == a && w->sym[i + 1] == b) { hit = 1; break; }
            if (!hit) continue;
            pairs_add(&pm, w, -1);
            int o = 0;
            for (int i = 0; i < w->len; ) {
                if (i + 1 < w->len && w->sym[i] == a && w->sym[i + 1] == b) { w->sym[o++] = nt; i += 2; }
                else w->sym[o++] = w->sym[i++];
            }
            w->len = o;
            pairs_add(&pm, w, 1);
        }
        if ((m + 1) % 128 == 0 || m + 1 == nmerges) {
            printf("  merge %4d/%d  (pair seen %lld times)\n", m + 1, nmerges, (long long)bestv);
            fflush(stdout);
        }
    }
    if (m < nmerges)
        printf("  only %d merges possible (no pair occurs twice any more)\n", m);

    /* tokens the corpus encodes to = words' final lengths (+1 per 1-byte word) */
    double ntok = (double)singles;
    for (size_t k = 0; k < nw; k++) ntok += (double)W[k].len * (double)W[k].cnt;

    FILE *f = fopen(out, "w");
    int ok = f != NULL;
    if (ok) {
        fprintf(f, "sentinel-bpe 1 %d\n", m);
        for (int i = 0; i < m; i++) fprintf(f, "%d %d\n", ma[i], mb[i]);
        ok = !ferror(f);
        ok = (fclose(f) == 0) && ok;
    }
    if (!ok) fprintf(stderr, "--bpe-train: cannot write '%s'\n", out);
    else {
        printf("Wrote '%s': %d merges = %d tokens (hash %08x).\n", out, m, 256 + m, bpe_hash(ma, mb, m));
        printf("Corpus: %zu bytes -> %.0f tokens = %.3f chars/token.\n", c.len, ntok, (double)c.len / ntok);
        printf("Build with:  -DUSE_BPE -DVOCAB=%d -DBPE_PATH='\"%s\"'\n", 256 + m, out);
    }
    pm_free(&pm); free(W); free(pool); free(ma); free(mb); free(c.buf);
    return ok ? 0 : 1;
}

/* ================================================================== */
/*  Embedded bootstrap corpus (cybersecurity + coding flavoured).      */
/* ================================================================== */
static const char CORPUS[] =
    "the local slm studies cybersecurity and coding. a secure system "
    "validates every input, never trusts user data, and patches known "
    "vulnerabilities quickly. scan the network, enumerate open ports, "
    "and check for sql injection and cross site scripting. write clean "
    "c code: declare functions, allocate memory, free what you allocate, "
    "and handle every error. hash passwords, encrypt secrets, and rotate "
    "keys. a firewall blocks untrusted traffic while logging suspicious "
    "packets. compile the program, run the tests, fix the bugs, repeat. "
    "defense in depth means many layers: authentication, authorization, "
    "encryption, monitoring, and least privilege for every process. ";

/* ================================================================== */
/*  main                                                               */
/* ================================================================== */
static void print_usage(const char *prog) {
    printf(
"Sentinel v%s — a self-contained deep-GRU AI agent in pure C.\n"
"A character-level neural net (no libraries) that learns from text, answers\n"
"CVE questions from its corpus, and forks sub-agents to do small tasks.\n"
"\n"
"USAGE\n"
"  %s                      train on the built-in/checkpointed model, print a\n"
"                            sample, then enter the interactive AI loop\n"
"  %s --train <path...>    consolidate files/dirs into a corpus and train on it\n"
"  %s --agent \"<task>\"     run once as a single sub-agent for <task>\n"
"  %s --tui                styled terminal UI (interactive agent console)\n"
"  %s --serve [port]       web GUI on http://127.0.0.1:8080 (localhost only)\n"
"  %s --quantize <int8|1bit> [out]\n"
"                            export a SMALL quantized copy of the model for\n"
"                            shipping (int8 ~8x / 1bit ~64x smaller); the float\n"
"                            checkpoint is never touched\n"
"  %s --sample-quant <file> [n]\n"
"                            load a quantized model and print an n-char sample\n"
"                            (verify the small model still generates)\n"
"  %s --quantize-train <int8|1bit> [corpus...]\n"
"                            quantization-AWARE training: train a model that is\n"
"                            actually GOOD at low precision (straight-through\n"
"                            estimator). Writes a robust float ckpt + deployable\n"
"                            quantized model. Iters via SLM_EPOCHS.\n"
"  %s --ask-opus \"<question>\"\n"
"                            OPT-IN online advisor: ask Claude Opus one safe\n"
"                            neural-net/security question (needs ANTHROPIC_API_KEY)\n"
"  %s --self-study [rounds]\n"
"                            OPT-IN: the model asks Opus for ideas and LEARNS from\n"
"                            the answers (updates its weights, never its code)\n"
"  %s --generate [n] [seed]  print n chars from the checkpoint (no training)\n"
"  (binary) --chat               talk to the model (CVE questions also run a corpus lookup); SLM_TEMP=0.7\n"
"  (binary) --decode [FILE]      peel malware obfuscation (base64, -enc, gzip, hex, XOR, char codes); list IOCs + ATT&CK\n"
"  (binary) --guard [--apply] [--watch N]  find live attacks (SSH brute force, reverse shells, miners, bad cron); --apply blocks/kills\n"
"  (binary) --eval FILE [n]      score the model on FILE: mean loss/char over n chars (default 20000)\n"
"  (binary) --bpe-train OUT N FILE...  learn N BPE merges from FILE(s) for a -DUSE_BPE build\n"
"  %s --gradcheck          numerically verify backprop (build tiny first)\n"
"  %s --help | -h          show this help\n"
"  %s --version            print version\n"
"\n"
"INTERACTIVE LOOP (what to type once it's running)\n"
"  TASK: <something>         spawn ONE sub-agent (cyber / coding / general):\n"
"      TASK: list files in this directory\n"
"      TASK: write a C function to reverse a string\n"
"      TASK: scan local network ports\n"
"  FANOUT: <n> <something>   spawn up to 100 sub-agents CONCURRENTLY for a task,\n"
"                            e.g.  FANOUT: 100 scan local network ports\n"
"  cve / malware / osint <x> retrieval (RAG): greps the local corpus for real\n"
"                            CVE / malware-analysis / OSINT facts (no 'TASK:' needed).\n"
"                            Mention a CVE-id (e.g. CVE-2021-44228) with SLM_ONLINE=1\n"
"                            to fetch it LIVE from the internet.\n"
"  (each agent is auto-assigned a difficulty tier — light/medium/heavy — which\n"
"   sets its compute/parameter budget; easy tasks get a smaller budget.)\n"
"  <task-looking input>      auto-spawns a sub-agent (e.g. 'scan ...', 'write ...');\n"
"                            set SLM_NO_AUTO=1 to disable and treat it as text\n"
"  <any other text>          is absorbed as live training data (online learning)\n"
"  Ctrl-D                    quit (the model is checkpointed on exit)\n"
"\n"
"USING IT AS AN AI (typical first run)\n"
"  ./start.sh                build + fetch data + train + launch, one command\n"
"  ./fetch_corpus.sh         download real security/coding/CVE data into ./corpus\n"
"  %s --train corpus       teach it everything you fetched\n"
"\n"
"ENVIRONMENT VARIABLES\n"
"  SLM_EPOCHS=N              training iterations (default 2000)\n"
"  SLM_THREADS=N             CPU threads (default: every core; 1 = single-core;\n"
"                            results are identical for any value)\n"
"  SLM_LR=F                  override the base learning rate (default 0.002)\n"
"  SLM_LR_DECAY=cosine       glide the rate from SLM_LR down to 10%% over each training run\n"
"  SLM_WD=F                  AdamW weight decay for stronger generalization (default 0)\n"
"  SLM_NO_AUTO=1             don't auto-spawn agents from task-looking input\n"
"  SLM_NO_EXEC=1             agents PLAN ONLY — print commands, run nothing\n"
"  ANTHROPIC_API_KEY=...     enables the OPT-IN online advisor (--ask-opus /\n"
"                            --self-study). Unset = the core is 100%% local.\n"
"  SENTINEL_OPUS_MODEL=...   advisor model id (default claude-opus-5-5)\n"
"\n"
"SAFETY\n"
"  Sub-agents run real shell commands but a hard guard refuses 'sudo' and\n"
"  destructive patterns (rm -rf /, mkfs, dd, fork bombs, shutdown, ...).\n"
"  Set SLM_NO_EXEC=1 to disable command execution entirely.\n",
        VERSION, prog, prog, prog, prog, prog, prog, prog, prog, prog, prog, prog, prog, prog, prog, prog);
}

/* Dictionary lookup for chat: "define X", "what does X mean", "meaning of X".
 * Prints up to 5 senses of X from corpus/dictionary/dictionary.txt
 * (fetch_dictionary.sh). Returns 1 if the line was a definition question. */
/* ---- optional LLM voice: a small pre-trained model (e.g. SmolLM2 via llama.cpp)
 * writes the chat reply, grounded in the facts Sentinel's lookups found.
 *   SLM_LLM_BIN=/path/llama-completion  SLM_LLM_MODEL=/path/model.gguf  ./sentinel --chat */
typedef struct { char *buf; size_t len, cap; } CapBuf;
static void cap_emit(void *ctx, const char *b, size_t n) {
    CapBuf *c = ctx;
    if (c->len + n >= c->cap) n = c->cap - c->len - 1;
    memcpy(c->buf + c->len, b, n); c->len += n; c->buf[c->len] = '\0';
}

#include "tfm.c"                                   /* Sentinel's own transformer engine */
#include "decode.c"                                /* malware decoder (--decode) */
#include "guard.c"                                 /* live attack guard (--guard) */

/* First CVE id in s (case-insensitive), upper-cased into id. Returns 1 if found. */
static int find_cve_id(const char *s, char *id, size_t idsz) {
    for (const char *p = s; *p; p++) {
        if (strncasecmp(p, "cve-", 4) || (p > s && isalnum((unsigned char)p[-1]))) continue;
        const char *q = p + 4; int y = 0, n = 0;
        while (isdigit((unsigned char)q[y])) y++;
        if (y != 4 || q[4] != '-') continue;
        while (isdigit((unsigned char)q[5 + n])) n++;
        if (n < 4 || (size_t)(9 + n) >= idsz) continue;
        snprintf(id, idsz, "CVE-%.*s", 5 + n, q);
        return 1;
    }
    return 0;
}

/* Keyword lookups: make sure every CVE Sentinel found is in the reply. Small
 * models sometimes stop a list early; any id they skipped is added after the
 * last "- CVE-" line, with its Name: line from the facts. */
static void complete_cve_list(const char *facts, char *out, size_t outsz) {
    if (!strstr(facts, "matching CVEs for")) return;
    char add[2048]; size_t al = 0; add[0] = '\0';
    for (const char *p = facts; (p = strstr(p, "CVE-")); p++) {
        if (p != facts && p[-1] != '\n') continue;      /* entry headers start a line */
        char id[40];
        if (!find_cve_id(p, id, sizeof id) || strstr(out, id)) continue;
        const char *end = strstr(p, "\n\n"), *nm = strstr(p, "\nName: ");
        char name[300] = "";
        if (nm && (!end || nm < end)) {
            nm += 7; size_t k = strcspn(nm, "\n");
            snprintf(name, sizeof name, ": %.*s", (int)(k < 280 ? k : 280), nm);
        }
        int w = snprintf(add + al, sizeof add - al, "\n- %s%s", id, name);
        if (w < 0 || (size_t)w >= sizeof add - al) break;
        al += (size_t)w;
    }
    if (!al) return;
    char *last = NULL;
    for (char *q = out; (q = strstr(q, "\n- CVE-")); q++) last = q;
    char *at = last ? last + 1 + strcspn(last + 1, "\n") : out + strlen(out);
    size_t ol = strlen(out);
    if (ol + al >= outsz) return;
    memmove(at + al, at, (size_t)(out + ol - at) + 1);
    memcpy(at, add, al);
}

/* A small model can get stuck repeating a line, or a group of up to 4 lines:
 * cut the reply after the first copy once the group has come up 4 times in a row. */
static void cut_loop(char *out) {
    enum { ML = 512 };
    char *ls[ML]; size_t ln[ML]; int n = 0;
    for (char *l = out; *l && n < ML; ) {
        ls[n] = l; ln[n] = strcspn(l, "\n"); l += ln[n]; if (*l) l++;
        n++;
    }
    for (int i = 0; i < n; i++)
        for (int k = 1; k <= 4 && i + 4 * k <= n; k++) {
            int same = 1; size_t text = 0;
            for (int j = 0; j < k; j++) text += ln[i + j];
            for (int j = i + k; j < i + 4 * k && same; j++)
                same = ln[j] == ln[j - k] && !memcmp(ls[j], ls[j - k], ln[j]);
            if (same && text > (size_t)(3 * k)) { ls[i + k - 1][ln[i + k - 1]] = '\0'; return; }
        }
}

/* Questions where a wrong detail does harm and the right answer doesn't change:
 * answer from here, not from the model (it made up ssh options). NULL = ask the model. */
static const char *fixed_answer(const char *low) {
    static const char *code[] = { "write ", "script", "function", "regex", "cve-", NULL };
    for (int i = 0; code[i]; i++) if (strstr(low, code[i])) return NULL;
    static const char *hit[] = { "failed log", "failed ssh", "login attempt", "login fail", "logins fail", "brute", "attack", "hammer", NULL };
    if (strstr(low, "ssh"))
        for (int i = 0; hit[i]; i++) if (strstr(low, hit[i]))
            return "Someone is guessing SSH passwords. Do these in order:\n"
                   "1. Check whether anyone got in: `sudo journalctl -u ssh -u sshd | grep Accepted`. If you see a login you don't recognise, "
                   "take the server off the network and treat it as compromised.\n"
                   "2. Block the guessers: `sudo apt install fail2ban` (on other systems, install fail2ban and turn on its sshd jail).\n"
                   "3. Turn off password logins. First make sure you can log in with an SSH key, and keep that session open. Then set "
                   "`PasswordAuthentication no` and `KbdInteractiveAuthentication no` in /etc/ssh/sshd_config, and run "
                   "`sudo sshd -t && sudo systemctl reload ssh` (the service is called sshd on some systems). "
                   "`sudo sshd -T | grep -i passwordauth` should now say no.\n"
                   "4. In your firewall, allow port 22 only from your own address or VPN.\n"
                   "To have Sentinel look for the attackers and offer to block them, run `sudo ./sentinel --guard --apply` on that server.";
    static const char *pre[] = { "what is ", "what's ", "what are ", "explain ", NULL };
    static const char *zd[] = { "zero-day", "zero day", "0-day", "0day", NULL };
    for (int i = 0; pre[i]; i++) {
        if (strncmp(low, pre[i], strlen(pre[i]))) continue;
        const char *w = low + strlen(pre[i]);
        if (!strncmp(w, "a ", 2)) w += 2;
        for (int j = 0; zd[j]; j++) {
            size_t l = strlen(zd[j]);
            if (strncmp(w, zd[j], l)) continue;
            w += l; if (*w == 's') w++;
            static const char *tail[] = { " vulnerabilit", " exploit", " attack", " bug", " flaw", NULL };
            for (int t = 0; tail[t]; t++) if (!strncmp(w, tail[t], strlen(tail[t]))) { w += strlen(tail[t]); while (isalpha((unsigned char)*w)) w++; break; }
            if (w[strspn(w, " ?.!")]) return NULL;         /* "... in Chrome": look it up instead */
            return "A zero-day is a security flaw that attackers know about before the vendor has a fix, so there is no patch yet. "
                   "The vendor has had zero days to fix it.\n"
                   "Until a patch comes out, use any workaround the vendor gives, turn off or restrict the affected feature, keep it off "
                   "the internet if you can, and watch for signs of attack. Install the patch as soon as it's released.";
        }
    }
    return NULL;
}

/* ---- solved-problem lookup: before writing Python, find a similar tested solution (corpus/code-lib.txt, made by
 * finetune/build_codelib.py) and show it to the model. Off unless SLM_CODELIB=path is set: it helped on two test sets but
 * hurt on 40 fresh tasks, because the model copies near-misses instead of adapting them. */
static char g_example[2600];                                 /* for the next llm_reply; empty = none */
#define CW_MAX 64
typedef struct { char w[24]; int n; } CodeWord;

/* Lowercase words and numbers, camelCase split, common words dropped, endings trimmed. Must match words() in build_codelib.py. */
static int code_words(const char *t, size_t len, int weight, CodeWord *q, int nq) {
    static const char *stop = " a an the of to in and or that is are write python function returns return given takes from for with by it as if on be "
        "this which your task you should using use such like c def str int list bool each its into will has have not input output example true false ";
    for (size_t i = 0; i < len; ) {
        unsigned char c = (unsigned char)t[i];
        if (!isascii(c) || !isalnum(c)) { i++; continue; }
        char w[24], pat[28]; int n = 0, digit = isdigit(c) != 0; size_t j = i;
        for (; j < len && isascii((unsigned char)t[j]) && (digit ? isdigit((unsigned char)t[j]) : isalpha((unsigned char)t[j])); j++) {
            if (!digit && j > i && isupper((unsigned char)t[j]) && islower((unsigned char)t[j - 1])) break;
            if (n < (int)sizeof w - 1) w[n++] = (char)tolower((unsigned char)t[j]);
        }
        w[n] = '\0'; i = j;
        snprintf(pat, sizeof pat, " %s ", w);
        if (strstr(stop, pat)) continue;
        if (n > 4) {
            if (!strcmp(w + n - 3, "ing")) w[n - 3] = '\0';
            else if (!strcmp(w + n - 2, "ed") || !strcmp(w + n - 2, "es")) w[n - 2] = '\0';
            else if (w[n - 1] == 's') w[n - 1] = '\0';
        }
        int k = 0;
        while (k < nq && strcmp(q[k].w, w)) k++;
        if (k == nq) { if (nq == CW_MAX) continue; snprintf(q[nq].w, sizeof q[nq].w, "%s", w); q[nq++].n = 0; }
        q[k].n += weight;
    }
    return nq;
}

static int ident_char(int c) { return isalnum((unsigned char)c) || c == '_'; }

/* Does this question ask for Python code? A bare "write a function" counts; any other language named does not. */
static int python_wanted(const char *low) {
    static const char *other[] = { "c++", "c#", "java", "rust", "golang", "bash", "shell", "sql", "php", "ruby", "perl", "swift", "kotlin", "typescript",
                                   "powershell", "assembly", "html", "css", "yara", "lua", "scala", "haskell", " in c", " c function", " c program", " in go", " go function", NULL };
    if (!strstr(low, "write") && !strstr(low, "implement") && !strstr(low, "create") && !strstr(low, "code") && !strstr(low, "make") && !strstr(low, "give me")) return 0;
    if (strstr(low, "python")) return 1;
    if (!strstr(low, "function")) return 0;
    for (int i = 0; other[i]; i++) if (strstr(low, other[i])) return 0;
    return 1;
}

/* Fill g_example with the best match, its function renamed to the one the user asked for. Returns 1 on a good match. */
static int code_example(const char *user) {
    g_example[0] = '\0';
    const char *path = getenv("SLM_CODELIB");
    if (!path || !path[0]) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    static CodeWord q[CW_MAX];
    int nq = code_words(user, strlen(user), 1, q, 0);
    char want[64] = "";
    for (const char *p = strchr(user, '('); p && !want[0]; p = strchr(p + 1, '(')) {     /* name(args): the function they want */
        const char *b = p; while (b > user && ident_char(b[-1])) b--;
        if (b < p && p - b < (int)sizeof want && !isdigit((unsigned char)*b)) snprintf(want, sizeof want, "%.*s", (int)(p - b), b);
        char pat[68]; snprintf(pat, sizeof pat, " %s ", want);
        if (strstr(" len print range sum max min sorted set list dict tuple str int float bool open input abs round map zip filter any all O log ", pat)) want[0] = '\0';
    }
    if (want[0]) nq = code_words(want, strlen(want), 2, q, nq);
    char *buf = NULL; long sz = 0;
    if (fseek(f, 0, SEEK_END) == 0 && (sz = ftell(f)) > 0 && sz < 256L << 20 && (buf = malloc((size_t)sz + 1))) {
        rewind(f);
        if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); buf = NULL; }
    }
    fclose(f);
    if (!buf || !nq) { free(buf); return 0; }
    buf[sz] = '\0';
    int nd = 0, best = -1;
    for (char *p = buf; (p = strchr(p, '\x1e')); p++) nd++;
    unsigned char *tf = calloc((size_t)nd + 1, (size_t)nq);       /* how often each question word is in each entry */
    int *dl = calloc((size_t)nd + 1, sizeof *dl); char **rec = calloc((size_t)nd + 1, sizeof *rec);
    if (!tf || !dl || !rec) { free(tf); free(dl); free(rec); free(buf); return 0; }
    int df[CW_MAX] = { 0 }; double av = 0, top = 0, bs = 0;
    int d = 0;
    for (char *p = buf; d < nd && (p = strchr(p, '\x1e')); d++) {
        rec[d] = ++p;
        char *nl = strchr(p, '\n'), *x = strchr(p, '\t');
        if (!nl || !x || x > nl) { rec[d] = NULL; continue; }
        dl[d] = atoi(x + 1); av += dl[d];
        for (x = strchr(x, ' '); x && x < nl; x = strchr(x, ' ')) {
            char *eq = strchr(++x, '=');
            if (!eq || eq > nl) break;
            for (int k = 0; k < nq; k++)
                if (q[k].w[0] == *x && !strncmp(q[k].w, x, (size_t)(eq - x)) && !q[k].w[eq - x]) { int c = atoi(eq + 1); tf[(size_t)d * nq + k] = (unsigned char)(c > 255 ? 255 : c); df[k]++; break; }
        }
    }
    av = nd && av > 0 ? av / nd : 1;
    double idf[CW_MAX];
    for (int k = 0; k < nq; k++) { idf[k] = log(1 + (nd - df[k] + .5) / (df[k] + .5)); top += q[k].n * idf[k] * 2.2; }
    for (d = 0; d < nd; d++) {
        double s = 0;
        for (int k = 0; k < nq; k++) { int c = tf[(size_t)d * nq + k]; if (c) s += q[k].n * idf[k] * c * 2.2 / (c + 1.2 * (.25 + .75 * dl[d] / av)); }
        if (rec[d] && s > bs) { bs = s; best = d; }
    }
    int ok = 0;
    if (best >= 0 && bs >= 0.3 * top) {
        char *nm = rec[best], *prob = strchr(nm, '\n') + 1, *code = strchr(prob, '\x1f'), *end = strchr(nm, '\x1e');
        if (end) *end = '\0';
        if (code && (!end || code < end)) {
            size_t nl = strcspn(nm, "\t"); *code++ = '\0';
            nm[nl] = '\0';
            int ren = want[0] && nl && strcmp(want, nm);           /* rename, unless their name already means something else in it */
            size_t wl = strlen(want);
            for (char *p = code; ren && (p = strstr(p, want)); p += wl) if ((p == code || !ident_char(p[-1])) && !ident_char(p[wl])) ren = 0;
            size_t o = (size_t)snprintf(g_example, sizeof g_example, "Problem: %s\n```python\n", prob);
            for (char *p = code; *p && o + wl + 8 < sizeof g_example; )
                if (ren && !strncmp(p, nm, nl) && (p == code || !ident_char(p[-1])) && !ident_char(p[nl])) { memcpy(g_example + o, want, wl); o += wl; p += nl; }
                else g_example[o++] = *p++;
            while (o && g_example[o - 1] == '\n') o--;
            snprintf(g_example + o, sizeof g_example - o, "\n```\n");
            printf("  \u2502  similar solved problem: %s\n", nm);
            ok = 1;
        }
    }
    free(tf); free(dl); free(rec); free(buf);
    return ok;
}

#define EXAMPLE_INTRO " Here is a tested solution to a similar problem. Reuse what fits, but follow the user's request exactly, " \
                      "including the function name, arguments and return value:\n"

/* IBM Granite models mark turns differently from Qwen (ChatML). Told apart by the file name. */
static int granite_model(const char *path) {
    const char *b = strrchr(path, '/');
    for (b = b ? b + 1 : path; *b; b++) if (!strncasecmp(b, "granite", 7)) return 1;
    return 0;
}

/* Rewrite a ChatML prompt file with Granite's markers. */
static int granite_prompt(const char *path) {
    static char in[32768];
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    size_t n = fread(in, 1, sizeof in - 1, f); fclose(f); in[n] = '\0';
    if (!(f = fopen(path, "wb"))) return 0;
    for (char *p = in; *p; ) {
        size_t r;
        if (!strncmp(p, "<|im_start|>", 12) && p[12 + (r = strcspn(p + 12, "\n"))]) {
            fprintf(f, "<|start_of_role|>%.*s<|end_of_role|>", (int)r, p + 12); p += 12 + r + 1;
        } else if (!strncmp(p, "<|im_end|>", 10)) { fputs("<|end_of_text|>", f); p += 10; }
        else fputc(*p++, f);
    }
    return fclose(f) == 0;
}

static int llm_reply(const char *facts, const char *hist, const char *user, char *out, size_t outsz) {
    const char *tfm = getenv("SLM_TFM");             /* built-in engine: no llama.cpp needed */
    if (tfm && tfm[0]) {
        if (!tfm_load(tfm)) { fprintf(stderr, "cannot load transformer model '%s'\n", tfm); return 0; }
        static char pr[16384];
        snprintf(pr, sizeof pr, "<|im_start|>system\nYou are Sentinel, a friendly, concise security assistant. "
                 "Answer in clear modern English, in a few short sentences or a short list. "
                 "To fix a vulnerability, tell the user to upgrade to a fixed version named in the facts or apply the listed action; never invent commands.%s%s%s%s"
                 "<|im_end|>\n%s<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n",
                 facts && facts[0] ? " Use these facts from Sentinel's database; do not invent CVE ids, versions or dates:\n" : "",
                 facts && facts[0] ? facts : "", g_example[0] ? EXAMPLE_INTRO : "", g_example, hist, user);
        return tfm_generate(pr, out, outsz, 260, 0.3f) && out[0];
    }
    const char *bin = getenv("SLM_LLM_BIN"), *model = getenv("SLM_LLM_MODEL");
    if (!bin || !model || strchr(bin, '\'') || strchr(model, '\'')) return 0;
    char path[] = "/tmp/sentinel-prompt-XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) return 0;
    FILE *f = fdopen(fd, "w");
    fprintf(f, "<|im_start|>system\nYou are Sentinel, a friendly, concise security assistant. "
               "Answer in clear modern English, in a few short sentences or a short list. "
               "To fix a vulnerability, tell the user to upgrade to a fixed version named in the facts or apply the listed action; never invent commands.");
    if (facts && facts[0])
        fprintf(f, " Use these facts from Sentinel's database; do not invent CVE ids, versions or dates:\n%s", facts);
    if (g_example[0]) fprintf(f, EXAMPLE_INTRO "%s", g_example);
    fprintf(f, "<|im_end|>\n%s<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", hist, user);
    fclose(f);
    if (granite_model(model) && !granite_prompt(path)) { unlink(path); return 0; }
    const char *th = getenv("SLM_THREADS");
    char cmd[1024];
    const char *tp = getenv("SLM_TEMP"), *rp = getenv("SLM_REPEAT");   /* greedy, no repeat penalty: code repeats tokens legitimately (bench: code 61% -> 92%) */
    snprintf(cmd, sizeof cmd, "'%s' -m '%s' -no-cnv --no-display-prompt -n 600 --temp %.2f --repeat-penalty %.2f -c 4096 -t %d -f %s 2>/dev/null",
             bin, model, tp ? atof(tp) : 0.0, rp ? atof(rp) : 1.0, th ? atoi(th) : 4, path);
    CapBuf c = { out, 0, outsz }; out[0] = '\0';
    const char *ts = getenv("SLM_LLM_TIMEOUT");
    int code = run_capped(cmd, ts && atoi(ts) > 0 ? atoi(ts) : 300, cap_emit, &c);
    unlink(path);
    char *e = strstr(out, "[end of text]"); if (e) *e = '\0';
    size_t n = strlen(out);
    while (n && isspace((unsigned char)out[n - 1])) out[--n] = '\0';
    size_t lead = strspn(out, " \t\r\n");
    if (lead) memmove(out, out + lead, n - lead + 1), n -= lead;
    cut_loop(out); n = strlen(out);
    if (code == 124 && n > 0) {                          /* slow machine: keep what was written instead of dropping it */
        snprintf(out + n, outsz - n, "\n(Stopped at the time limit; set SLM_LLM_TIMEOUT to allow more seconds.)");
        return 1;
    }
    return code == 0 && n > 0;
}

/* "What is a zero-day vulnerability?" asks for a definition, not a product search:
 * looking it up only feeds the model unrelated CVEs. A named CVE or a product
 * ("a vulnerability in nginx") still gets looked up. */
static int concept_question(const char *low) {
    static const char *pre[] = { "what is a ", "what is an ", "what's a ", "what's an ", "explain what a ", "explain what an ", NULL };
    static const char *about[] = { "cve-", " in ", " for ", " affecting ", " on ", NULL };
    for (int i = 0; about[i]; i++) if (strstr(low, about[i])) return 0;
    for (int i = 0; pre[i]; i++) if (strncmp(low, pre[i], strlen(pre[i])) == 0) return 1;
    return 0;
}

static int dict_query(const char *low) {
    static const char *pre[] = { "define ", "definition of ", "meaning of ", "what does ", "what is the meaning of ", NULL };
    const char *w = NULL;
    for (int i = 0; pre[i] && !w; i++) {
        const char *p = strstr(low, pre[i]);
        if (p && (p == low || p[-1] == ' ')) w = p + strlen(pre[i]);
    }
    if (!w) return 0;
    if (strncmp(w, "the word ", 9) == 0) w += 9;
    char word[64]; size_t n = 0;
    while (*w && n < sizeof word - 1 && (isalnum((unsigned char)*w) || *w == '-' || *w == '\'' ||
           (*w == ' ' && strncmp(w, " mean", 5) != 0 && w[1] && w[1] != '?')))
        word[n++] = *w++;
    while (n && word[n - 1] == ' ') n--;
    word[n] = '\0';
    if (!n) return 0;
    FILE *f = fopen("corpus/dictionary/dictionary.txt", "r");
    if (!f) { printf("  (no dictionary yet: run ./fetch_dictionary.sh)\n"); return 1; }
    char line[1024]; int found = 0;
    while (fgets(line, sizeof line, f) && found < 5) {
        if (strncasecmp(line, word, n) == 0 && line[n] == ' ' && line[n + 1] == '(') {
            printf("  %s", line); facts_add(line); found++;
        } else if (found) break;              /* entries are sorted: senses are adjacent */
    }
    fclose(f);
    if (!found) printf("  (\"%s\" is not in the dictionary)\n", word);
    return 1;
}

int main(int argc, char **argv) {
    /* ---- help / version ---- */
    if (argc >= 2 && (strcmp(argv[1], "--help") == 0 ||
                      strcmp(argv[1], "-h") == 0 ||
                      strcmp(argv[1], "help") == 0)) {
        print_usage(argv[0]);
        return 0;
    }
    if (argc >= 2 && (strcmp(argv[1], "--version") == 0 ||
                      strcmp(argv[1], "-v") == 0)) {
        printf("Sentinel v%s\n", VERSION);
        return 0;
    }

    /* ---- refuse unknown or incomplete options: they must never fall through
     * to the default mode, which trains and rewrites the checkpoint ---- */
    if (argc >= 2 && argv[1][0] == '-') {
        static const struct { const char *name; int min_args; } opts[] = {
            { "--train", 1 }, { "--agent", 1 }, { "--tui", 0 }, { "--serve", 0 },
            { "--quantize", 1 }, { "--sample-quant", 1 }, { "--quantize-train", 1 },
            { "--ask-opus", 1 }, { "--self-study", 0 }, { "--generate", 0 },
            { "--gradcheck", 0 }, { "--eval", 1 }, { "--chat", 0 }, { "--decode", 0 }, { "--guard", 0 }, { "--bpe-train", 3 },
            { NULL, 0 } };
        int i = 0;
        while (opts[i].name && strcmp(argv[1], opts[i].name) != 0) i++;
        if (!opts[i].name) {
            fprintf(stderr, "%s: unknown option '%s' (try --help)\n", argv[0], argv[1]);
            return 2;
        }
        if (argc - 2 < opts[i].min_args) {
            fprintf(stderr, "%s: %s needs an argument (try --help)\n", argv[0], argv[1]);
            return 2;
        }
    }

    /* ---- learn a BPE tokenizer (any build; no model weights involved) ---- */
    if (argc >= 5 && strcmp(argv[1], "--bpe-train") == 0)
        return bpe_train_cmd(argv[2], atoi(argv[3]), argc - 4, argv + 4);

    /* ---- optional online advisor: ask Claude Opus one question (opt-in) ---- */
    if (argc >= 3 && strcmp(argv[1], "--ask-opus") == 0) {
        static char ans[1 << 16];
        const char *sys =
            "You are a concise neural-network and security engineering advisor for a small, "
            "local, pure-C GRU model. Give short, practical, safe, legal guidance only.";
        int rc = ask_opus(argv[2], sys, ans, sizeof ans);
        printf("%s\n", ans);
        return rc == 0 ? 0 : 1;
    }

    /* ---- sub-agent mode:  --agent <tier> <task>  (legacy:  --agent <task>) ---- */
    if (argc >= 4 && strcmp(argv[1], "--agent") == 0)
        return run_agent(atoi(argv[2]), argv[3]);
    if (argc == 3 && strcmp(argv[1], "--agent") == 0)
        return run_agent(1, argv[2]);

    /* ---- GUI / TUI agent consoles (don't allocate the big LM weights) ---- */
    if (argc >= 2 && strcmp(argv[1], "--serve") == 0) {
        long port = 8080;
        if (argc >= 3) {
            char *end;
            port = strtol(argv[2], &end, 10);
            if (*end || port < 1 || port > 65535) {
                fprintf(stderr, "%s: --serve needs a port from 1 to 65535, got '%s'\n", argv[0], argv[2]);
                return 2;
            }
        }
        return serve_http((int)port);
    }
    if (argc >= 2 && strcmp(argv[1], "--tui") == 0) {
        char selfexe[PATH_MAX]; self_path(selfexe, sizeof selfexe, argv[0]);
        int params = (int)(VOCAB*EMBED + NUM_LAYERS*NGATE*(2*HIDDEN*HIDDEN + HIDDEN)
                           + VOCAB*HIDDEN + VOCAB);
        run_tui(selfexe, params);
        return 0;
    }

#ifdef USE_BPE
    if (!bpe_load(BPE_PATH)) return 1;      /* every model mode below needs the tokenizer */
#endif
    srand(1234567u);
    init_weights();

#ifdef USE_FLOAT
    if (argc >= 2 && strcmp(argv[1], "--gradcheck") == 0) {
        fprintf(stderr, "--gradcheck needs a double build (rebuild without -DUSE_FLOAT)\n");
        return 2;
    }
#else
    if (argc >= 2 && strcmp(argv[1], "--gradcheck") == 0) { gradcheck(); return 0; }
#endif

    /* ---- quantized export (non-destructive) and quantized-sample verify ---- */
    if (argc >= 3 && strcmp(argv[1], "--quantize") == 0) {
        int qmode = (strcmp(argv[2], "1bit") == 0 || strcmp(argv[2], "1") == 0) ? 1 : 8;
        const char *out = (argc >= 4) ? argv[3]
                        : (qmode == 1 ? "sentinel-1bit.bin" : "sentinel-int8.bin");
        int lm = load_model(CKPT_PATH);
        if (lm < 0) return 1;                   /* there is a checkpoint, but not for this build */
        if (lm)
            printf("Loaded float checkpoint '%s'.\n", CKPT_PATH);
        else
            printf("No float checkpoint '%s' — quantizing current (untrained) weights.\n",
                   CKPT_PATH);
        if (!save_quant(out, qmode)) {
            fprintf(stderr, "quantize: failed to write '%s'\n", out);
            return 1;
        }
        struct stat sf, sq;
        long params = (long)(VOCAB*EMBED + NUM_LAYERS*NGATE*(2*HIDDEN*HIDDEN + HIDDEN)
                             + VOCAB*HIDDEN + VOCAB);
        printf("Quantized to %s and wrote '%s'.\n", qmode == 1 ? "1-bit" : "int8", out);
        printf("  params: %ld   (~%.2f bytes/param in this file)\n", params,
               stat(out, &sq) == 0 ? (double)sq.st_size / (double)params : 0.0);
        if (stat(CKPT_PATH, &sf) == 0 && stat(out, &sq) == 0 && sq.st_size > 0)
            printf("  float checkpoint: %.1f MB  ->  quantized: %.1f MB  (%.1fx smaller)\n",
                   sf.st_size / 1e6, sq.st_size / 1e6, (double)sf.st_size / (double)sq.st_size);
        printf("  your float checkpoint '%s' is untouched.\n", CKPT_PATH);
        return 0;
    }
    if (argc >= 3 && strcmp(argv[1], "--sample-quant") == 0) {
        if (!load_quant(argv[2])) {
            fprintf(stderr, "cannot load quantized model '%s' (wrong format or arch)\n", argv[2]);
            return 1;
        }
        int n = (argc >= 4) ? atoi(argv[3]) : 200;
        if (n <= 0) n = 200;
        printf("Loaded quantized model '%s'. Sample (seeded 't'):\n  \"", argv[2]);
        sample('t', n);
        printf("\"\n");
        return 0;
    }

    /* ---- live attack guard: find attacks in progress, optionally stop them ---- */
    if (argc >= 2 && strcmp(argv[1], "--guard") == 0) return guard_main(argc, argv);

    /* ---- malware decoder: peel encodings, list indicators and ATT&CK behaviours ---- */
    if (argc >= 2 && strcmp(argv[1], "--decode") == 0) {
        FILE *f = argc >= 3 ? fopen(argv[2], "rb") : stdin;
        if (!f) { perror(argv[2]); return 1; }
        size_t cap = 4 << 20, n = 0;
        char *buf = malloc(cap + 1);
        if (!buf) return 1;
        n = fread(buf, 1, cap, f);
        if (f != stdin) fclose(f);
        buf[n] = 0;
        static char rep[16384];
        decode_report(buf, n, rep, sizeof rep);
        fputs(rep, stdout);
        free(buf);
        return 0;
    }

    /* ---- chat: the model reads the conversation so far and writes a reply ---- */
    if (argc >= 2 && strcmp(argv[1], "--chat") == 0) {
        /* with an LLM voice configured the GRU checkpoint is only a fallback */
        if (load_model(CKPT_PATH) != 1 && !(getenv("SLM_LLM_BIN") && getenv("SLM_LLM_MODEL")) && !getenv("SLM_TFM")) {
            fprintf(stderr, "no usable checkpoint '%s'\n", CKPT_PATH); return 1;
        }
        static char hist[1024], prompt[1400], reply[700], line[8192];
        hist[0] = '\0';
        { const char *sd = getenv("SLM_SEED");   /* varied replies unless a seed is pinned */
          srand(sd ? (unsigned)atoi(sd) : (unsigned)time(NULL) ^ (unsigned)getpid()); }
        int tty = isatty(0);
        printf("Sentinel chat (Ctrl-D to quit). Ask about CVEs, attacks, defences, or just talk.\n");
        for (;;) {
            if (tty) { printf("\nYou: "); fflush(stdout); }
            if (!fgets(line, sizeof line, stdin)) break;
            line[strcspn(line, "\r\n")] = '\0';
            if (!line[0]) continue;
            static char low[8192]; size_t i;
            for (i = 0; line[i] && i < sizeof low - 1; i++) low[i] = (char)tolower((unsigned char)line[i]);
            low[i] = '\0';
            g_facts_len = 0; g_facts[0] = '\0'; g_facts_on = 1; g_decode_benign = 0;
            int decoded = 0;
            const char *fixed = NULL;
            if (decode_wanted(line, low)) {
                static char rep[8192];
                decode_report(line, strlen(line), rep, sizeof rep);
                for (char *p = rep, *e; *p; p = e) {       /* show it like other lookups, keep it as facts */
                    e = strchr(p, '\n'); e = e ? e + 1 : p + strlen(p);
                    printf("  \u2502  %.*s", (int)(e - p), p);
                }
                fflush(stdout);
                facts_add(rep);
                decoded = 1;
                if (g_decode_benign) {                     /* the allowlist decided: don't let the model second-guess it */
                    const char *d = strstr(rep, "\ndecoded:\n"), *v = strstr(rep, "\nverdict: ");
                    int dl = d && v && v > d + 10 ? (int)(v - d - 10) : 0;
                    printf("Sentinel: This looks harmless. Sentinel removed 1 layer of base64 encoding.\n\nDecoded, it reads:\n```\n%.*s\n```\n\n"
                           "It only runs ordinary commands. If you don't know who put it there, find out why it was encoded.\n", dl, d ? d + 10 : "");
                    fflush(stdout);
                    g_facts_on = 0;
                    continue;
                }
            } else if ((fixed = fixed_answer(low)) && !guard_wanted(low)) {
                /* no lookup needed */
            } else if (guard_wanted(low)) {
                static char rep[16384];
                guard_scan(rep, sizeof rep);
                for (char *p = rep, *e; *p; p = e) {
                    e = strchr(p, '\n'); e = e ? e + 1 : p + strlen(p);
                    printf("  \u2502  %.*s", (int)(e - p), p);
                }
                fflush(stdout);
                facts_add(rep);
            } else if (!strstr(low, "cve") && !strstr(low, "vuln") && !strstr(low, "exploit") && attack_lookup(line, low, g_facts + 3000, 3000)) {
                static char rep[3000];                  /* ATT&CK technique + MITRE's mitigations */
                snprintf(rep, sizeof rep, "%s", g_facts + 3000);
                g_facts[3000] = 0;
                for (char *p = rep, *e; *p; p = e) {
                    e = strchr(p, '\n'); e = e ? e + 1 : p + strlen(p);
                    printf("  \u2502  %.*s", (int)(e - p), p);
                }
                printf("\n"); fflush(stdout);
                facts_add(rep);
            } else if (dict_query(low)) {
                /* definition printed from the dictionary */
            } else if (concept_question(low)) {
                /* the model explains it from what it learned */
            } else if (strstr(low, "cve") || strstr(low, "vuln") || strstr(low, "exploit")) {
                setenv("SLM_AGENT_FACTS", "1", 1);
                char task[600];                        /* "exploits for X" -> a CVE corpus search, not recon */
                snprintf(task, sizeof task, "%s%s", strstr(low, "cve") || strstr(low, "vuln") ? "" : "cve ", line);
                (void)run_agent(2, task);              /* 20 s cap: the CVE corpus is ~200 MB on a cold cache */
                unsetenv("SLM_AGENT_FACTS");          /* facts come from the corpus */
            }
            g_facts_on = 0;
            static char llm_hist[3000], llm_out[4096];
            char asked[40];
            int llm_on = (getenv("SLM_LLM_BIN") && getenv("SLM_LLM_MODEL")) || getenv("SLM_TFM");
            if (llm_on && find_cve_id(line, asked, sizeof asked) && !strstr(g_facts, asked)) {
                /* an id Sentinel has no record of: say so instead of letting the model guess */
                snprintf(llm_out, sizeof llm_out, "%s isn't in Sentinel's database, so I can't tell you anything "
                         "reliable about it. Check the ID for typos, or run with SLM_ONLINE=1 to fetch it live.", asked);
                printf("Sentinel: %s\n", llm_out);
                fflush(stdout);
                continue;
            }
            g_example[0] = '\0';
            if (llm_on && !fixed && !g_facts[0] && python_wanted(low)) code_example(line);
            if (fixed) snprintf(llm_out, sizeof llm_out, "%s", fixed);
            if (fixed || llm_reply(g_facts, llm_hist, line, llm_out, sizeof llm_out)) {
                if (!fixed) complete_cve_list(g_facts, llm_out, sizeof llm_out);
                if (decoded) decode_check_reply(llm_out, sizeof llm_out);
                printf("Sentinel: %s\n", llm_out);
                fflush(stdout);
                /* keep the last couple of turns as ChatML context */
                char t[2400];
                snprintf(t, sizeof t, "<|im_start|>user\n%.300s<|im_end|>\n<|im_start|>assistant\n%.1500s<|im_end|>\n", line, llm_out);
                if (strlen(llm_hist) + strlen(t) >= sizeof llm_hist) llm_hist[0] = '\0';
                strcat(llm_hist, t);
                continue;
            }
            snprintf(prompt, sizeof prompt, "%sUser: %s\nSentinel:", hist, line);
            chat_reply(prompt, reply, sizeof reply, 400);
            if (decoded) decode_check_reply(reply, sizeof reply);
            printf("Sentinel:%s\n", reply);
            fflush(stdout);
            /* keep the tail of the conversation as context for the next turn */
            char turn[1300];
            snprintf(turn, sizeof turn, "User: %s\nSentinel:%s\n\n", line, reply);
            size_t hl = strlen(hist), tl = strlen(turn);
            if (hl + tl >= sizeof hist) {
                size_t drop = hl + tl - sizeof hist + 1;
                if (drop > hl) { hist[0] = '\0'; hl = 0; }
                else { memmove(hist, hist + drop, hl - drop + 1); hl -= drop; }
            }
            if (tl < sizeof hist) memcpy(hist + hl, turn, tl + 1);
        }
        return 0;
    }

    /* ---- evaluation: mean loss/char on a text file, weights unchanged ---- */
    if (argc >= 3 && strcmp(argv[1], "--eval") == 0) {
        if (load_model(CKPT_PATH) != 1) { fprintf(stderr, "no usable checkpoint '%s'\n", CKPT_PATH); return 1; }
        FILE *f = fopen(argv[2], "rb");
        if (!f) { perror(argv[2]); return 1; }
        size_t cap = 1 << 20;   /* score the first 1 MB at most */
        unsigned char *buf = malloc(cap);
        size_t len = buf ? fread(buf, 1, cap, f) : 0;
        fclose(f);
        if (len < 2) { fprintf(stderr, "eval file too small\n"); free(buf); return 1; }
        int max = (argc >= 4) ? atoi(argv[3]) : 20000;
        int n = (int)len - 1 < max ? (int)len - 1 : max;
        printf("eval loss/char = %.4f over %d chars of %s\n", rnn_run(0, n, buf), n, argv[2]);
        free(buf);
        return 0;
    }

    /* ---- pure inference: generate n chars from the checkpoint, no training ---- */
    if (argc >= 2 && strcmp(argv[1], "--generate") == 0) {
        int lm = load_model(CKPT_PATH);
        if (lm < 0) return 1;
        if (!lm)
            fprintf(stderr, "no checkpoint '%s' — generating from untrained weights\n", CKPT_PATH);
        int n = (argc >= 3) ? atoi(argv[2]) : 400;
        if (n <= 0) n = 400;
        int seed = (argc >= 4 && argv[3][0]) ? BYTE_TOK(argv[3][0]) : 't';
        sample(seed, n);          /* prints n chars + newline to stdout */
        return 0;
    }

    int loaded = load_model(CKPT_PATH);
    if (loaded < 0) {
        fprintf(stderr, "Refusing to train: that would overwrite '%s' with a new model.\n"
                "Rebuild with the settings it was trained with, or move the file away first.\n",
                CKPT_PATH);
        return 1;
    }
    if (loaded) printf("Loaded checkpoint '%s' — continuing to learn.\n", CKPT_PATH);
    else        printf("No checkpoint — starting from fixed static weights.\n");

    int iters = 2000;
    const char *env_ep = getenv("SLM_EPOCHS");
    if (env_ep) { int v = atoi(env_ep); if (v > 0 || strcmp(env_ep, "0") == 0) iters = v; }   /* 0 = no warm-up */
    const char *env_lr = getenv("SLM_LR");
    if (env_lr) { double v = atof(env_lr); if (v > 0.0) g_lr = v; }
    const char *env_wd = getenv("SLM_WD");
    if (env_wd) { double v = atof(env_wd); if (v >= 0.0) g_wd = v; }

    /* ---- self-study: learn neural-net/security ideas from Opus (opt-in) ---- */
    if (argc >= 2 && strcmp(argv[1], "--self-study") == 0) {
        int rounds = (argc >= 3) ? atoi(argv[2]) : 3;
        if (rounds < 1) rounds = 1;
        if (rounds > 50) rounds = 50;
        printf("=== self-study: the model asks Opus for ideas and learns from the answers ===\n");
        printf("(opt-in online mode; the local core otherwise never phones home)\n");
        self_study(rounds);
        return 0;
    }

    /* ---- quantization-aware training: make a GOOD 1-bit / int8 model ---- */
    if (argc >= 3 && strcmp(argv[1], "--quantize-train") == 0) {
        int qmode = (strcmp(argv[2], "1bit") == 0 || strcmp(argv[2], "1") == 0) ? 1 : 8;
        const char *data = CORPUS;
        int dlen = (int)(sizeof(CORPUS) - 1);
        Corpus c = {0};
        if (argc >= 4) {                       /* optional corpus path(s) to QAT on */
            printf("Consolidating QAT corpus from %d path(s):\n", argc - 3);
            for (int i = 3; i < argc; i++) corpus_append_path(&c, argv[i]);
            if (c.len < (size_t)(SEQ_LEN + 1)) {
                fprintf(stderr, "QAT corpus too small — using the embedded corpus.\n");
            } else { c.buf[c.len] = '\0'; data = c.buf; dlen = (int)c.len; }
        }
        printf("=== quantization-aware training (%s) for %d iters ===\n",
               qmode == 1 ? "1-bit" : "int8", iters);
        qat_train(data, dlen, iters, qmode);
        free(c.buf);
        save_model(CKPT_PATH);                 /* latent float ckpt (quantization-robust) */
        const char *out = (qmode == 1) ? "sentinel-1bit-qat.bin" : "sentinel-int8-qat.bin";
        if (save_quant(out, qmode))
            printf("Saved quantization-robust float checkpoint '%s' + deployable %s model '%s'.\n",
                   CKPT_PATH, qmode == 1 ? "1-bit" : "int8", out);
        if (load_quant(out)) {                 /* prove the deployable model generates well */
            printf("Sample from the %s QAT model (seeded 't'):\n  \"",
                   qmode == 1 ? "1-bit" : "int8");
            sample('t', 160);
            printf("\"\n");
        }
        return 0;
    }

    /* ---- external-corpus training mode (with data consolidation) ---- */
    if (argc >= 3 && strcmp(argv[1], "--train") == 0) {
        Corpus c = {0};
        printf("Consolidating training data from %d path(s):\n", argc - 2);
        for (int i = 2; i < argc; i++) corpus_append_path(&c, argv[i]);
        if (c.len < SEQ_LEN + 1) {
            fprintf(stderr, "consolidated corpus too small (%zu bytes)\n", c.len);
            free(c.buf);
            return 1;
        }
        c.buf[c.len] = '\0';
        printf("Consolidated %d file(s) -> %zu bytes. Training for %d iters...\n",
               c.files, c.len, iters);
        train(c.buf, (int)c.len, iters, 1);
        free(c.buf);
        if (!save_model(CKPT_PATH)) return 1;
        printf("Checkpoint saved to '%s'.\n", CKPT_PATH);
        return 0;
    }

    /* ---- default mode: train on the embedded corpus, sample, then serve ---- */
    printf("=== Sentinel : self-contained deep GRU network ===\n");
    printf("arch: VOCAB=%d EMBED=%d HIDDEN=%d LAYERS=%d SEQ_LEN=%d  (%d params)\n",
           VOCAB, EMBED, HIDDEN, NUM_LAYERS, SEQ_LEN,
           (int)(VOCAB*EMBED + NUM_LAYERS*NGATE*(2*HIDDEN*HIDDEN + HIDDEN)
                 + VOCAB*HIDDEN + VOCAB));
    printf("Training loop (BPTT through %d stacked GRU layers):\n", NUM_LAYERS);
    train(CORPUS, (int)(sizeof(CORPUS) - 1), iters, 1);

    printf("\nGenerated sample after training (seeded with 't'):\n  \"");
    sample('t', 180);
    printf("\"\n");

    int dirty = iters > 0;      /* weights changed since the checkpoint was loaded/saved? */
    if (dirty && save_model(CKPT_PATH)) {
        printf("Checkpoint saved to '%s'.\n", CKPT_PATH);
        dirty = 0;
    }

    /* ---- serve loop: read stdin, online-learn, spawn agents on TASK: ---- */
    char selfexe[PATH_MAX];
    self_path(selfexe, sizeof selfexe, argv[0]);

    printf("\n=== read loop ===\n");
    printf("Type text to teach the model online, or 'TASK: ...' to spawn a "
           "sub-agent. (EOF / Ctrl-D to stop)\n");
    fflush(stdout);

    char line[4096];
    int spawned = 0;
    real hprev[NUM_LAYERS][HIDDEN];
    memset(hprev, 0, sizeof hprev);

    while (fgets(line, sizeof line, stdin)) {
        size_t len = strlen(line);
        drain_long_line(line, len);
        while (len && (line[len - 1] == '\n' || line[len - 1] == '\r'))
            line[--len] = '\0';
        if (len == 0) continue;

        char *fan = strstr(line, "FANOUT:");
        char *trig = strstr(line, "TASK:");
        /* also treat a plain CVE/vuln question as a lookup, no "TASK:" needed */
        char low[256]; size_t ln = len < sizeof low - 1 ? len : sizeof low - 1;
        for (size_t i = 0; i < ln; i++) low[i] = (char)tolower((unsigned char)line[i]);
        low[ln] = '\0';
        int is_cve_q = (!trig && !fan) && (strstr(low, "cve") || strstr(low, "vuln"));
        /* auto-spawn when the line looks like a task (disable with SLM_NO_AUTO=1) */
        int auto_task = (!trig && !fan && !is_cve_q) && !getenv("SLM_NO_AUTO")
                        && looks_like_task(low);

        if (fan) {
            /* FANOUT: <count> <task>  — spawn up to 100 concurrent sub-agents */
            char *p = fan + 7;
            while (*p == ' ') p++;
            int count = atoi(p);
            while (*p && *p != ' ') p++;     /* skip the number */
            while (*p == ' ') p++;
            if (count < 1) count = 1;
            int tier = estimate_difficulty(p);
            printf("[fan-out] launching %d concurrent sub-agents (tier=%s) for: \"%s\"\n",
                   count > MAX_AGENTS ? MAX_AGENTS : count, TIER_NAME[tier], p);
            fflush(stdout);
            int n = spawn_batch(selfexe, p, count, tier);
            printf("[fan-out] %d sub-agents completed.\n", n);
            spawned += n;
        } else if (trig || is_cve_q || auto_task) {
            char *task = trig ? trig + 5 : line;
            while (*task == ' ') task++;
            int tier = estimate_difficulty(task);
            printf("%s spawning sub-agent (tier=%s) for: \"%s\"\n",
                   auto_task ? "[auto-agent: looks like a task]" : "[trigger detected]",
                   TIER_NAME[tier], task);
            fflush(stdout);
            spawn_agent_tier(selfexe, task, tier);
            spawned++;
        } else {
            /* online learning: turn the incoming stream into weight updates */
            int ntok;
            int *ids = text_ids(line, (int)len, &ntok);
            if (ntok >= SEQ_LEN + 1) {
                int inp[SEQ_LEN], tgt[SEQ_LEN];
                for (int s = 0; s + SEQ_LEN + 1 <= ntok; s += SEQ_LEN) {
                    for (int k = 0; k < SEQ_LEN; k++) {
                        inp[k] = TOK_AT(ids, line, s + k);
                        tgt[k] = TOK_AT(ids, line, s + k + 1);
                    }
                    train_step(inp, tgt, hprev);
                }
                dirty = 1;
                printf("[online-learn] absorbed %zu chars into the network.\n", len);
            } else {
                printf("[input too short to train on: \"%s\"]\n", line);
            }
            free(ids);
        }
        fflush(stdout);
    }

    int saved = dirty ? save_model(CKPT_PATH) : 1;   /* nothing learned -> nothing to rewrite */
    printf("\n=== session over ===\n");
    printf("sub-agents spawned this session: %d\n", spawned);
    if (saved && dirty) printf("checkpoint persisted to '%s' (skills retained for next run).\n", CKPT_PATH);
    return saved ? 0 : 1;
}
