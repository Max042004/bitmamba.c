/*
 * pack_bmpk.c — offline packer: .bin (0x42495432 "BIT2") -> .bmpk
 *
 * Loads a BitMamba packed binary model (the format produced by
 * scripts/export-bin.py) and engine-stripes each ternary projection
 * (in_proj, out_proj, lm_head) into the exact byte image the DE10-Nano
 * T-MAC accelerator expects in DDR3. All float32 tensors are copied
 * verbatim. The result is a standalone .bmpk file that the FPGA-enabled
 * runtime (build with `make BM_FPGA=1`) mmap's and consumes via a flat
 * memcpy per weight blob — no nibble/sign shuffling on the ARM hot path.
 *
 * Usage: pack_bmpk <model.bin> <out.bmpk>
 */

#include <errno.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include "bmpk_format.h"
#include "bmpk_stripe.h"

#define BITMAMBA_BIN_MAGIC 0x42495432u /* "BIT2" */
#define PACK_MAX_DIM (1 << 20)

typedef struct {
    int         type;           /* 0 = f32, 2 = ternary (bitnet) */
    int         rows;           /* for ternary */
    int         cols;           /* for ternary */
    int         ndim;           /* for f32 */
    int         shape[4];       /* for f32 */
    float       scale;          /* ternary only */
    size_t      n_elements;
    const uint8_t *data;        /* points into mmap'd .bin */
    size_t      byte_size;      /* number of bytes at `data` */
} mini_tensor_t;

typedef struct {
    mini_tensor_t embed;
    mini_tensor_t norm_f;
    mini_tensor_t lm_head_norm;
    mini_tensor_t lm_head;
    int32_t       vocab_size;
    int32_t       d_model;
    int32_t       n_layers;
    int32_t       n_heads;
    /* Per-layer: in_proj_norm, in_proj, conv1d_w, conv1d_b, dt_bias,
     *            A_log, D, out_proj_norm, out_proj */
    mini_tensor_t *in_proj_norm;
    mini_tensor_t *in_proj;
    mini_tensor_t *conv1d_w;
    mini_tensor_t *conv1d_b;
    mini_tensor_t *dt_bias;
    mini_tensor_t *A_log;
    mini_tensor_t *D;
    mini_tensor_t *out_proj_norm;
    mini_tensor_t *out_proj;
} parsed_bin_t;

static void die(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fprintf(stderr, "\n");
    exit(1);
}

static int32_t read_i32(const uint8_t *ptr)
{
    int32_t v;
    memcpy(&v, ptr, sizeof(v));
    return v;
}

static float read_f32(const uint8_t *ptr)
{
    float v;
    memcpy(&v, ptr, sizeof(v));
    return v;
}

static uint64_t align_up(uint64_t off, uint64_t a)
{
    return (off + a - 1) & ~(a - 1);
}

/*
 * Parse one tensor from the .bin mmap stream. Returns the number of
 * bytes consumed, or 0 on error. The tensor struct is populated with
 * pointers INTO the mmap region.
 */
static size_t parse_tensor(const uint8_t *ptr,
                           const uint8_t *end,
                           mini_tensor_t *t)
{
    const uint8_t *start = ptr;

    memset(t, 0, sizeof(*t));
    t->scale = 1.0f;

    if (ptr + sizeof(int32_t) > end)
        return 0;

    t->type = read_i32(ptr);
    ptr += sizeof(int32_t);

    if (t->type == 2) {
        if (ptr + 3 * sizeof(int32_t) > end)
            return 0;

        t->rows = read_i32(ptr); ptr += sizeof(int32_t);
        t->cols = read_i32(ptr); ptr += sizeof(int32_t);
        t->scale = read_f32(ptr); ptr += sizeof(float);

        if (t->rows <= 0 || t->rows > PACK_MAX_DIM ||
            t->cols <= 0 || t->cols > PACK_MAX_DIM)
            return 0;

        int packed_cols = (t->cols + 3) / 4;
        size_t total = (size_t) t->rows * (size_t) packed_cols;
        if (total > (size_t) (end - ptr))
            return 0;

        t->data = ptr;
        t->byte_size = total;
        t->n_elements = (size_t) t->rows * (size_t) t->cols;
        ptr += total;
    } else if (t->type == 0) {
        if (ptr + sizeof(int32_t) > end)
            return 0;
        t->ndim = read_i32(ptr);
        ptr += sizeof(int32_t);
        if (t->ndim <= 0 || t->ndim > 4)
            return 0;
        if (ptr + (size_t) t->ndim * sizeof(int32_t) > end)
            return 0;

        size_t n = 1;
        for (int i = 0; i < t->ndim; i++) {
            int32_t d = read_i32(ptr);
            ptr += sizeof(int32_t);
            if (d <= 0 || d > PACK_MAX_DIM)
                return 0;
            if (n > SIZE_MAX / (size_t) d)
                return 0;
            n *= (size_t) d;
            t->shape[i] = d;
            if (i == 0) t->rows = d;
            if (i == 1) t->cols = d;
        }
        if (n > SIZE_MAX / sizeof(float))
            return 0;
        size_t total = n * sizeof(float);
        if (total > (size_t) (end - ptr))
            return 0;

        t->data = ptr;
        t->byte_size = total;
        t->n_elements = n;
        ptr += total;
    } else {
        return 0;
    }

    return (size_t) (ptr - start);
}

static mini_tensor_t *xalloc_tensors(int n_layers)
{
    mini_tensor_t *p = calloc((size_t) n_layers, sizeof(mini_tensor_t));
    if (!p)
        die("OOM: cannot allocate %d tensors", n_layers);
    return p;
}

static void parse_bin(const uint8_t *base, size_t size, parsed_bin_t *out)
{
    const uint8_t *ptr = base;
    const uint8_t *end = base + size;

    if (size < 5 * sizeof(int32_t))
        die("input .bin too small (%zu bytes)", size);

    uint32_t magic = (uint32_t) read_i32(ptr);
    ptr += sizeof(int32_t);
    if (magic != BITMAMBA_BIN_MAGIC)
        die("input is not a BitMamba .bin (magic=0x%08X, expected 0x%08X)",
            magic, BITMAMBA_BIN_MAGIC);

    out->vocab_size = read_i32(ptr); ptr += sizeof(int32_t);
    out->d_model    = read_i32(ptr); ptr += sizeof(int32_t);
    out->n_layers   = read_i32(ptr); ptr += sizeof(int32_t);
    out->n_heads    = read_i32(ptr); ptr += sizeof(int32_t);

    if (out->vocab_size <= 0 || out->d_model <= 0 ||
        out->n_layers <= 0 || out->n_layers > 256 ||
        out->n_heads <= 0)
        die("invalid config vocab=%d d_model=%d n_layers=%d n_heads=%d",
            out->vocab_size, out->d_model, out->n_layers, out->n_heads);

    out->in_proj_norm  = xalloc_tensors(out->n_layers);
    out->in_proj       = xalloc_tensors(out->n_layers);
    out->conv1d_w      = xalloc_tensors(out->n_layers);
    out->conv1d_b      = xalloc_tensors(out->n_layers);
    out->dt_bias       = xalloc_tensors(out->n_layers);
    out->A_log         = xalloc_tensors(out->n_layers);
    out->D             = xalloc_tensors(out->n_layers);
    out->out_proj_norm = xalloc_tensors(out->n_layers);
    out->out_proj      = xalloc_tensors(out->n_layers);

#define READ_TENSOR(tptr, what)                                        \
    do {                                                               \
        size_t consumed = parse_tensor(ptr, end, (tptr));              \
        if (consumed == 0)                                             \
            die("failed to parse tensor: %s", (what));                 \
        ptr += consumed;                                               \
    } while (0)

    READ_TENSOR(&out->embed, "embed");

    for (int l = 0; l < out->n_layers; l++) {
        char buf[64];
        snprintf(buf, sizeof(buf), "layer[%d].in_proj_norm", l);
        READ_TENSOR(&out->in_proj_norm[l], buf);
        snprintf(buf, sizeof(buf), "layer[%d].in_proj", l);
        READ_TENSOR(&out->in_proj[l], buf);
        snprintf(buf, sizeof(buf), "layer[%d].conv1d_w", l);
        READ_TENSOR(&out->conv1d_w[l], buf);
        snprintf(buf, sizeof(buf), "layer[%d].conv1d_b", l);
        READ_TENSOR(&out->conv1d_b[l], buf);
        snprintf(buf, sizeof(buf), "layer[%d].dt_bias", l);
        READ_TENSOR(&out->dt_bias[l], buf);
        snprintf(buf, sizeof(buf), "layer[%d].A_log", l);
        READ_TENSOR(&out->A_log[l], buf);
        snprintf(buf, sizeof(buf), "layer[%d].D", l);
        READ_TENSOR(&out->D[l], buf);
        snprintf(buf, sizeof(buf), "layer[%d].out_proj_norm", l);
        READ_TENSOR(&out->out_proj_norm[l], buf);
        snprintf(buf, sizeof(buf), "layer[%d].out_proj", l);
        READ_TENSOR(&out->out_proj[l], buf);
    }

    READ_TENSOR(&out->norm_f, "norm_f");
    READ_TENSOR(&out->lm_head_norm, "lm_head_norm");
    READ_TENSOR(&out->lm_head, "lm_head");

#undef READ_TENSOR

    if (out->embed.type != 0 || out->norm_f.type != 0 ||
        out->lm_head_norm.type != 0)
        die("embed/norm_f/lm_head_norm must be float32, not bitnet");
    if (out->lm_head.type != 2)
        die("lm_head must be bitnet-packed ternary");
    for (int l = 0; l < out->n_layers; l++) {
        if (out->in_proj[l].type != 2 || out->out_proj[l].type != 2)
            die("layer %d in_proj/out_proj must be ternary", l);
        if (out->in_proj_norm[l].type != 0 ||
            out->conv1d_w[l].type != 0 ||
            out->conv1d_b[l].type != 0 ||
            out->dt_bias[l].type != 0 ||
            out->A_log[l].type != 0 ||
            out->D[l].type != 0 ||
            out->out_proj_norm[l].type != 0)
            die("layer %d float tensors must be float32", l);
    }
}

/* ---------------- File output helpers ---------------- */

static void fwrite_at(FILE *f, uint64_t off, const void *data, size_t n)
{
    if (fseek(f, (long) off, SEEK_SET) != 0)
        die("fseek(%llu) failed: %s", (unsigned long long) off,
            strerror(errno));
    if (fwrite(data, 1, n, f) != n)
        die("fwrite(%zu) failed: %s", n, strerror(errno));
}

static void fpad_to(FILE *f, uint64_t off)
{
    long cur = ftell(f);
    if (cur < 0)
        die("ftell failed");
    if ((uint64_t) cur > off)
        die("internal: cursor %ld past target %llu",
            cur, (unsigned long long) off);
    static const uint8_t zeros[4096] = {0};
    uint64_t need = off - (uint64_t) cur;
    while (need > 0) {
        size_t chunk = need > sizeof(zeros) ? sizeof(zeros) : (size_t) need;
        if (fwrite(zeros, 1, chunk, f) != chunk)
            die("fwrite(zeros) failed: %s", strerror(errno));
        need -= chunk;
    }
}

/* Populate a bmpk_f32_dir_t and stream the tensor bytes into `out`. */
static void emit_f32(const mini_tensor_t *t,
                     bmpk_f32_dir_t *dir,
                     FILE *out,
                     uint64_t *cursor)
{
    uint64_t off = align_up(*cursor, BMPK_BLOB_ALIGN);
    fpad_to(out, off);
    fwrite_at(out, off, t->data, t->byte_size);
    *cursor = off + t->byte_size;

    memset(dir, 0, sizeof(*dir));
    dir->off = off;
    dir->n_elements = (uint64_t) t->n_elements;
    dir->ndim = (uint32_t) t->ndim;
    for (int i = 0; i < t->ndim && i < 3; i++)
        dir->shape[i] = (uint32_t) t->shape[i];
}

/* Stripe a ternary tensor into FPGA byte image, write nib + sign blobs,
 * fill in the directory entry. */
static void emit_weight(const mini_tensor_t *t,
                        bmpk_weight_dir_t *dir,
                        FILE *out,
                        uint64_t *cursor)
{
    int k_padded, n3, nib_stride, sign_stride;
    size_t nib_size, sign_size;

    bmpk_weight_sizes(t->rows, t->cols, &k_padded, &n3,
                      &nib_stride, &sign_stride, &nib_size, &sign_size);

    uint8_t *nib = calloc(1, nib_size);
    uint8_t *sgn = calloc(1, sign_size);
    if (!nib || !sgn)
        die("OOM striping weight %dx%d", t->rows, t->cols);

    bmpk_stripe_packed(t->data, t->rows, t->cols,
                       nib, nib_stride, sgn, sign_stride);

    uint64_t nib_off = align_up(*cursor, BMPK_BLOB_ALIGN);
    fpad_to(out, nib_off);
    fwrite_at(out, nib_off, nib, nib_size);
    *cursor = nib_off + nib_size;

    uint64_t sign_off = align_up(*cursor, BMPK_BLOB_ALIGN);
    fpad_to(out, sign_off);
    fwrite_at(out, sign_off, sgn, sign_size);
    *cursor = sign_off + sign_size;

    free(nib);
    free(sgn);

    memset(dir, 0, sizeof(*dir));
    dir->rows = (uint32_t) t->rows;
    dir->cols = (uint32_t) t->cols;
    dir->n3 = n3;
    dir->k_padded = k_padded;
    dir->nib_stride = nib_stride;
    dir->sign_stride = sign_stride;
    dir->nib_off = nib_off;
    dir->nib_size = nib_size;
    dir->sign_off = sign_off;
    dir->sign_size = sign_size;
    dir->scale = t->scale;
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <model.bin> <out.bmpk>\n", argv[0]);
        return 1;
    }
    const char *in_path = argv[1];
    const char *out_path = argv[2];

    /* Slurp the input .bin into memory. stdio keeps us portable to
     * Windows hosts (pack_bmpk is an offline tool; the engine itself
     * still mmap's the model on the target). */
    FILE *in = fopen(in_path, "rb");
    if (!in)
        die("cannot open '%s': %s", in_path, strerror(errno));
    if (fseek(in, 0, SEEK_END) != 0)
        die("fseek END failed: %s", strerror(errno));
    long sz = ftell(in);
    if (sz < 0)
        die("ftell failed");
    size_t in_size = (size_t) sz;
    if (fseek(in, 0, SEEK_SET) != 0)
        die("fseek SET failed: %s", strerror(errno));

    uint8_t *buf = malloc(in_size);
    if (!buf)
        die("OOM reading %zu bytes", in_size);
    if (fread(buf, 1, in_size, in) != in_size)
        die("short read of '%s'", in_path);
    fclose(in);

    parsed_bin_t bin = {0};
    parse_bin(buf, in_size, &bin);
    fprintf(stderr,
            "[pack] loaded '%s': vocab=%d d_model=%d n_layers=%d n_heads=%d\n",
            in_path, bin.vocab_size, bin.d_model, bin.n_layers, bin.n_heads);

    FILE *out = fopen(out_path, "wb+");
    if (!out)
        die("cannot open '%s' for write: %s", out_path, strerror(errno));

    bmpk_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic[0] = BMPK_MAGIC0; hdr.magic[1] = BMPK_MAGIC1;
    hdr.magic[2] = BMPK_MAGIC2; hdr.magic[3] = BMPK_MAGIC3;
    hdr.magic[4] = BMPK_MAGIC4; hdr.magic[5] = BMPK_MAGIC5;
    hdr.magic[6] = BMPK_MAGIC6; hdr.magic[7] = BMPK_MAGIC7;
    hdr.version = BMPK_VERSION;
    hdr.format = BMPK_FMT_TMAC_TL2;
    hdr.num_engines = BMPK_NUM_ENGINES;
    hdr.beat_bytes = BMPK_BEAT_BYTES;
    hdr.vocab_size = bin.vocab_size;
    hdr.d_model = bin.d_model;
    hdr.n_layers = bin.n_layers;
    hdr.n_heads = bin.n_heads;

    bmpk_layer_dir_t *layers = calloc((size_t) bin.n_layers,
                                      sizeof(bmpk_layer_dir_t));
    if (!layers)
        die("OOM allocating layer dirs");

    /* Reserve header + layer-dir area before everything else. */
    uint64_t cursor = sizeof(bmpk_header_t);
    uint64_t layers_off = align_up(cursor, BMPK_BLOB_ALIGN);
    cursor = layers_off +
             (uint64_t) bin.n_layers * sizeof(bmpk_layer_dir_t);
    hdr.layers_off = layers_off;

    /* Model-wide float32 tensors */
    emit_f32(&bin.embed,        &hdr.embed,        out, &cursor);
    emit_f32(&bin.norm_f,       &hdr.norm_f,       out, &cursor);
    emit_f32(&bin.lm_head_norm, &hdr.lm_head_norm, out, &cursor);
    fprintf(stderr, "[pack] emitted embed + norm_f + lm_head_norm\n");

    /* Per-layer (interleaved: norms + conv/SSM floats + ternary weights) */
    for (int l = 0; l < bin.n_layers; l++) {
        bmpk_layer_dir_t *ld = &layers[l];
        emit_f32(&bin.in_proj_norm[l],  &ld->in_proj_norm,  out, &cursor);
        emit_f32(&bin.conv1d_w[l],      &ld->conv1d_w,      out, &cursor);
        emit_f32(&bin.conv1d_b[l],      &ld->conv1d_b,      out, &cursor);
        emit_f32(&bin.dt_bias[l],       &ld->dt_bias,       out, &cursor);
        emit_f32(&bin.A_log[l],         &ld->A_log,         out, &cursor);
        emit_f32(&bin.D[l],             &ld->D,             out, &cursor);
        emit_f32(&bin.out_proj_norm[l], &ld->out_proj_norm, out, &cursor);
        emit_weight(&bin.in_proj[l],    &ld->in_proj,       out, &cursor);
        emit_weight(&bin.out_proj[l],   &ld->out_proj,      out, &cursor);

        if ((l & 0x3) == 0 || l == bin.n_layers - 1)
            fprintf(stderr, "[pack] layer %d/%d done\n",
                    l + 1, bin.n_layers);
    }

    /* LM head bitlinear — last to maximize locality for the final step. */
    emit_weight(&bin.lm_head, &hdr.lm_head, out, &cursor);
    fprintf(stderr, "[pack] emitted lm_head\n");

    hdr.total_file_size = cursor;

    /* Backfill header + layer dirs */
    fwrite_at(out, 0, &hdr, sizeof(hdr));
    fwrite_at(out, layers_off, layers,
              (size_t) bin.n_layers * sizeof(bmpk_layer_dir_t));

    /* Trim/extend to exactly total_file_size */
    if (fseek(out, 0, SEEK_END) != 0)
        die("fseek END failed: %s", strerror(errno));
    long end_off = ftell(out);
    if (end_off < 0)
        die("ftell failed");
    if ((uint64_t) end_off != hdr.total_file_size) {
        if (ftruncate(fileno(out), (off_t) hdr.total_file_size) != 0)
            die("ftruncate to %llu failed: %s",
                (unsigned long long) hdr.total_file_size, strerror(errno));
    }

    fclose(out);
    free(buf);

    free(bin.in_proj_norm);
    free(bin.in_proj);
    free(bin.conv1d_w);
    free(bin.conv1d_b);
    free(bin.dt_bias);
    free(bin.A_log);
    free(bin.D);
    free(bin.out_proj_norm);
    free(bin.out_proj);
    free(layers);

    fprintf(stderr, "[pack] wrote %s (%.1f MB)\n", out_path,
            (double) hdr.total_file_size / (1024.0 * 1024.0));
    return 0;
}
