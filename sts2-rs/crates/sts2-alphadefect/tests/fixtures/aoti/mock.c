/* A stand-in for libsts2_aoti.so (the interface of sts2_aoti_runner.h): the "model" is a hash of each frame's
 * tensors, so that an answer tells whose rows it was made from, and the same frame gets the same answer in any batch.
 *
 * Inputs: tok_feats [S+1,30] f32, glob_tok [S] i64, cand_ints [B*M,5] i64, cand_step [B*M] i64, cand_slot [B*M] i64,
 * glob_dc [S,32] f32. Outputs: logits [B+1,M] f32, v_pub [B+1] f32. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { const void *data; int32_t dtype, ndim; const int64_t *shape; } Desc;
typedef struct { int32_t device; char *scratch; } Handle;
static int loads, frees, runs, running;

int mock_count(int what) { return what == 0 ? loads : what == 1 ? frees : runs; }

Handle *sts2_aoti_load(const char *path, int32_t device, char *err, size_t n) {
    FILE *f = fopen(path, "r");
    if (!f) { snprintf(err, n, "cannot open %s", path); return NULL; }
    fclose(f);
    Handle *h = malloc(sizeof *h);
    h->device = device;
    h->scratch = malloc(1 << 16);
    __atomic_add_fetch(&loads, 1, __ATOMIC_SEQ_CST);
    return h;
}

void sts2_aoti_free(Handle *h) {
    if (!h) return;
    free(h->scratch);
    free(h);
    __atomic_add_fetch(&frees, 1, __ATOMIC_SEQ_CST);
}

static int fail(char *err, size_t n, const char *why) { snprintf(err, n, "%s", why); return -1; }

int32_t sts2_aoti_run(Handle *h, const Desc *in, int32_t ni, Desc *out, int32_t no, char *err, size_t n) {
    static const int32_t types[6] = {0, 1, 1, 1, 1, 0}, ranks[6] = {2, 1, 2, 1, 1, 2};
    if (__atomic_exchange_n(&running, 1, __ATOMIC_SEQ_CST)) return fail(err, n, "two calls at once");
    if (ni != 6 || no != 2) return fail(err, n, "tensor count");
    for (int i = 0; i < 6; i++)
        if (in[i].dtype != types[i] || in[i].ndim != ranks[i] || !in[i].data) return fail(err, n, "input description");
    const int64_t S = in[1].shape[0], R = out[0].shape[0], M = out[0].shape[1], C = in[2].shape[0], W = in[0].shape[1];
    if (in[0].shape[0] != S + 1 || C != (R - 1) * M || out[1].shape[0] != R) return fail(err, n, "shapes");
    const float *tf = in[0].data, *dc = in[5].data;
    const int64_t *glob = in[1].data, *ci = in[2].data, *step = in[3].data, *slot = in[4].data;
    float *logits = (float *)out[0].data, *value = (float *)out[1].data;
    for (int64_t i = 0; i < R * M; i++) logits[i] = -INFINITY;
    memset(value, 0, R * sizeof *value);
    for (int64_t g = 0; g < S && glob[g] < S; g++) {
        for (int64_t c = 0; c < W; c++) value[g] += tf[glob[g] * W + c] * (float)(c + 1) / 64;
        for (int64_t c = 0; c < in[5].shape[1]; c++) value[g] += dc[g * in[5].shape[1] + c] / 8;
    }
    for (int64_t i = 0; i < C; i++) {
        if (step[i] == R - 1) continue; /* padding */
        const int64_t *c = ci + 5 * i;
        int64_t k = (c[0] * 31 + c[1] * 17 + c[2] * 7 + c[3] * 3 + c[4]) % 97;
        logits[step[i] * M + slot[i]] = value[step[i]] + (float)k / 16;
    }
    /* For a run by hand: run_eval must stop with code 75. */
    if (getenv("MOCK_AOTI_FAIL")) { running = 0; return fail(err, n, "asked to fail"); }
    struct timespec t = {0, 200000};
    nanosleep(&t, NULL); /* a GPU's batch: calls gather meanwhile */
    h->scratch[0]++;
    __atomic_add_fetch(&runs, 1, __ATOMIC_SEQ_CST);
    __atomic_store_n(&running, 0, __ATOMIC_SEQ_CST);
    return 0;
}
