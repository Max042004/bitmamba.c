#include "bm_fpga.h"

#ifdef BM_FPGA

#include <fcntl.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

enum {
    BM_FPGA_LW_BRIDGE_BASE = 0xFF200000,
    BM_FPGA_LW_BRIDGE_SPAN = 0x00200000,

    BM_REG_CTRL = 0x00,
    BM_REG_STATUS = 0x04,
    BM_REG_NIB_BASE = 0x08,
    BM_REG_DIM_M = 0x0C,
    BM_REG_DIM_K = 0x10,
    BM_REG_SIGN_BASE = 0x14,
    BM_REG_PERF_CYCLES = 0x18,
    BM_REG_DIM_N3 = 0x1C,
    BM_REG_ACT_DDR3_BASE = 0x28,
    BM_REG_RES_DDR3_BASE = 0x2C,

    BM_CTRL_START = 0x01,
    BM_CTRL_DDR3_MODE = 0x02,

    BM_FPGA_MAX_DIM_M = 8192,
    BM_FPGA_NUM_ENGINES = 32,
    BM_FPGA_BEAT_BYTES = 16,
    BM_FPGA_LAYER_WEIGHTS = 2,
    BM_FPGA_TIMEOUT_US = 2000000,
};

typedef enum {
    BM_FPGA_LAYOUT_NONE = 0,
    BM_FPGA_LAYOUT_STREAMING = 1,
    BM_FPGA_LAYOUT_PERSISTENT = 2,
} bm_fpga_layout_t;

typedef struct {
    size_t size;
    uint32_t dma_addr;
    volatile uint8_t *cpu;
} bm_fpga_dma_buf_t;

typedef struct {
    bm_fpga_dma_buf_t nib;
    bm_fpga_dma_buf_t sign;
    int nib_stride;
    int sign_stride;
} bm_fpga_wt_loc_t;

typedef struct {
    bm_fpga_wt_loc_t in_proj;
    bm_fpga_wt_loc_t out_proj;
} bm_fpga_layer_loc_t;

static int bm_fpga_mem_fd = -1;
static volatile uint32_t *bm_fpga_regs = NULL;
static volatile uint8_t *bm_fpga_ddr3 = NULL;
static uint32_t bm_fpga_ddr3_cpu_phys = 0;
static uint32_t bm_fpga_ddr3_avm_base = 0;
static uint32_t bm_fpga_ddr3_span = 0;
static bm_fpga_layout_t bm_fpga_layout = BM_FPGA_LAYOUT_NONE;
static int bm_fpga_cached_layer = -1;
static int bm_fpga_lm_head_enabled = 0;
static int32_t *bm_fpga_raw_buf = NULL;
static bm_fpga_dma_buf_t bm_fpga_act_buf;
static bm_fpga_dma_buf_t bm_fpga_res_buf;
static bm_fpga_layer_loc_t *bm_fpga_layer_locs = NULL;
static bm_fpga_wt_loc_t bm_fpga_lm_head_loc;
static int bm_fpga_n_layers = 0;

static const uint8_t BM_TMAC3_ENC[3][3][3] = {
    {
        {(10u << 1) | 1u, (6u << 1) | 1u, (11u << 1) | 1u},
        {(5u << 1) | 1u, (3u << 1) | 1u, (8u << 1) | 1u},
        {(12u << 1) | 1u, (9u << 1) | 1u, (13u << 1) | 1u},
    },
    {
        {(4u << 1) | 1u, (2u << 1) | 1u, (7u << 1) | 1u},
        {(1u << 1) | 1u, (0u << 1) | 0u, (1u << 1) | 0u},
        {(7u << 1) | 0u, (2u << 1) | 0u, (4u << 1) | 0u},
    },
    {
        {(13u << 1) | 0u, (9u << 1) | 0u, (12u << 1) | 0u},
        {(8u << 1) | 0u, (3u << 1) | 0u, (5u << 1) | 0u},
        {(11u << 1) | 0u, (6u << 1) | 0u, (10u << 1) | 0u},
    },
};

static inline void bm_fpga_reg_write(uint32_t offset, uint32_t value)
{
    bm_fpga_regs[offset / 4] = value;
}

static inline uint32_t bm_fpga_reg_read(uint32_t offset)
{
    return bm_fpga_regs[offset / 4];
}

static inline size_t bm_fpga_align_up_size(size_t value, size_t align)
{
    return (value + align - 1) & ~(align - 1);
}

static inline const char *bm_fpga_layout_name(bm_fpga_layout_t layout)
{
    switch (layout) {
    case BM_FPGA_LAYOUT_STREAMING:
        return "streaming";
    case BM_FPGA_LAYOUT_PERSISTENT:
        return "persistent";
    default:
        return "none";
    }
}

static inline const char *bm_fpga_env2(const char *primary, const char *compat)
{
    const char *s = getenv(primary);
    if (!s || !*s)
        s = getenv(compat);
    return s;
}

static inline uint32_t bm_fpga_env_u32(const char *primary,
                                       const char *compat,
                                       uint32_t fallback)
{
    const char *s = bm_fpga_env2(primary, compat);
    if (!s || !*s)
        return fallback;
    return (uint32_t) strtoul(s, NULL, 0);
}

static inline int8_t bm_fpga_decode_weight_bits(int bits)
{
    int val = bits - 1;
    return (int8_t) (val > 1 ? 1 : val);
}

static inline int8_t bm_fpga_tensor_decode(const tensor_t *w, int row, int col)
{
    int packed_stride = (w->cols + 3) / 4;
    uint8_t byte = w->packed_data[(size_t) row * packed_stride + col / 4];
    return bm_fpga_decode_weight_bits((byte >> ((col & 3) * 2)) & 0x03);
}

static float bm_fpga_prepare_quant(const float *x,
                                   int n,
                                   const tensor_t *norm_w,
                                   float *x_norm_buf,
                                   int8_t *x_quant_buf)
{
    if (g_kernels.bitlinear_prepare)
        return g_kernels.bitlinear_prepare(x, n, norm_w, x_norm_buf,
                                           x_quant_buf);

    float max_abs = scalar_rms_norm(x, n, norm_w->data, x_norm_buf);
    float scale_x = 127.0f / (max_abs + 1e-5f);

    for (int i = 0; i < n; i++) {
        float val = x_norm_buf[i] * scale_x;
        int ival = (int) (val + (val >= 0 ? 0.5f : -0.5f));
        if (ival > 127)
            ival = 127;
        else if (ival < -128)
            ival = -128;
        x_quant_buf[i] = (int8_t) ival;
    }

    return scale_x;
}

static void bm_fpga_zero_layout_state(void)
{
    free(bm_fpga_layer_locs);
    bm_fpga_layer_locs = NULL;
    bm_fpga_n_layers = 0;
    bm_fpga_cached_layer = -1;
    bm_fpga_lm_head_enabled = 0;
    memset(&bm_fpga_lm_head_loc, 0, sizeof(bm_fpga_lm_head_loc));
}

static void bm_fpga_reset_runtime_state(void)
{
    bm_fpga_zero_layout_state();
    free(bm_fpga_raw_buf);
    bm_fpga_raw_buf = NULL;
    memset(&bm_fpga_act_buf, 0, sizeof(bm_fpga_act_buf));
    memset(&bm_fpga_res_buf, 0, sizeof(bm_fpga_res_buf));
    bm_fpga_layout = BM_FPGA_LAYOUT_NONE;
}

static void bm_fpga_assign_devmem_buf(bm_fpga_dma_buf_t *buf,
                                      uint32_t offset,
                                      size_t size)
{
    buf->size = size;
    buf->dma_addr = bm_fpga_ddr3_avm_base + offset;
    buf->cpu = bm_fpga_ddr3 + offset;
}

static void bm_fpga_assign_weight_loc(bm_fpga_wt_loc_t *loc,
                                      uint32_t *cursor,
                                      size_t nib_size,
                                      size_t sign_size,
                                      int nib_stride,
                                      int sign_stride)
{
    uint32_t off = *cursor;

    memset(loc, 0, sizeof(*loc));
    loc->nib_stride = nib_stride;
    loc->sign_stride = sign_stride;

    off = (uint32_t) bm_fpga_align_up_size(off, BM_FPGA_BEAT_BYTES);
    bm_fpga_assign_devmem_buf(&loc->nib, off, nib_size);
    off += (uint32_t) nib_size;

    off = (uint32_t) bm_fpga_align_up_size(off, BM_FPGA_BEAT_BYTES);
    bm_fpga_assign_devmem_buf(&loc->sign, off, sign_size);
    off += (uint32_t) sign_size;

    *cursor = off;
}

static uint32_t bm_fpga_advance_weight_cursor(uint32_t cursor,
                                              size_t nib_size,
                                              size_t sign_size)
{
    cursor = (uint32_t) bm_fpga_align_up_size(cursor, BM_FPGA_BEAT_BYTES);
    cursor += (uint32_t) nib_size;
    cursor = (uint32_t) bm_fpga_align_up_size(cursor, BM_FPGA_BEAT_BYTES);
    cursor += (uint32_t) sign_size;
    return cursor;
}

static void bm_fpga_tensor_sizes(const tensor_t *w,
                                 size_t *nib_size,
                                 size_t *sign_size,
                                 int *nib_stride,
                                 int *sign_stride)
{
    int n3_total = (w->cols + 2) / 3;
    int tiles_per_row = (n3_total + BM_FPGA_NUM_ENGINES - 1) /
                        BM_FPGA_NUM_ENGINES;
    int sign_beats_per_row = (n3_total + 127) / 128;

    *nib_stride = tiles_per_row * BM_FPGA_BEAT_BYTES;
    *sign_stride = sign_beats_per_row * BM_FPGA_BEAT_BYTES;
    *nib_size = (size_t) w->rows * (size_t) (*nib_stride);
    *sign_size = (size_t) w->rows * (size_t) (*sign_stride);
}

static void bm_fpga_repack_tensor_to_loc(const tensor_t *w,
                                         const bm_fpga_wt_loc_t *loc)
{
    int rows = w->rows;
    int cols = w->cols;
    int n3_total = (cols + 2) / 3;
    uint8_t *nib_base = (uint8_t *) loc->nib.cpu;
    uint8_t *sign_base = (uint8_t *) loc->sign.cpu;

    memset(nib_base, 0, loc->nib.size);
    memset(sign_base, 0, loc->sign.size);

    for (int r = 0; r < rows; r++) {
        uint8_t *nib_out = nib_base + (size_t) r * (size_t) loc->nib_stride;
        uint8_t *sign_out = sign_base + (size_t) r * (size_t) loc->sign_stride;
        int tiles_per_row = loc->nib_stride / BM_FPGA_BEAT_BYTES;

        for (int t = 0; t < tiles_per_row; t++) {
            uint8_t *beat = nib_out + (size_t) t * BM_FPGA_BEAT_BYTES;

            for (int e = 0; e < BM_FPGA_NUM_ENGINES; e++) {
                int g = t * BM_FPGA_NUM_ENGINES + e;
                int nibble = 0;
                int sign_bit = 0;

                if (g >= n3_total)
                    break;

                int col_base = g * 3;
                int8_t t0 = bm_fpga_tensor_decode(w, r, col_base);
                int8_t t1 = (col_base + 1 < cols)
                                ? bm_fpga_tensor_decode(w, r, col_base + 1)
                                : 0;
                int8_t t2 = (col_base + 2 < cols)
                                ? bm_fpga_tensor_decode(w, r, col_base + 2)
                                : 0;
                uint8_t enc = BM_TMAC3_ENC[t0 + 1][t1 + 1][t2 + 1];
                nibble = enc >> 1;
                sign_bit = enc & 1;

                if (e & 1)
                    beat[e / 2] |= (uint8_t) (nibble << 4);
                else
                    beat[e / 2] |= (uint8_t) (nibble & 0x0F);

                if (sign_bit) {
                    int tile = g / BM_FPGA_NUM_ENGINES;
                    int eng = g % BM_FPGA_NUM_ENGINES;
                    int sign_beat = tile / 4;
                    int chunk = tile % 4;
                    int byte_off = sign_beat * BM_FPGA_BEAT_BYTES + chunk * 4 +
                                   eng / 8;
                    sign_out[byte_off] |= (uint8_t) (1 << (eng & 7));
                }
            }
        }
    }
}

static int bm_fpga_wait_done(void)
{
    struct timespec start, now;

    clock_gettime(CLOCK_MONOTONIC, &start);
    for (;;) {
        uint32_t st = bm_fpga_reg_read(BM_REG_STATUS);
        if (st & 0x2)
            return 0;

        clock_gettime(CLOCK_MONOTONIC, &now);
        if (((long) (now.tv_sec - start.tv_sec) * 1000000L) +
                ((long) (now.tv_nsec - start.tv_nsec) / 1000L) >=
            BM_FPGA_TIMEOUT_US) {
            fprintf(stderr, "[FPGA] timeout: STATUS=0x%08X PERF=%u\n", st,
                    bm_fpga_reg_read(BM_REG_PERF_CYCLES));
            return -1;
        }
    }
}

static int bm_fpga_map_regs(void)
{
    void *mapped;

    bm_fpga_mem_fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (bm_fpga_mem_fd < 0) {
        perror("[FPGA] open /dev/mem");
        return -1;
    }

    mapped = mmap(NULL, BM_FPGA_LW_BRIDGE_SPAN, PROT_READ | PROT_WRITE,
                  MAP_SHARED, bm_fpga_mem_fd, BM_FPGA_LW_BRIDGE_BASE);
    if (mapped == MAP_FAILED) {
        perror("[FPGA] mmap lw bridge");
        close(bm_fpga_mem_fd);
        bm_fpga_mem_fd = -1;
        return -1;
    }
    bm_fpga_regs = (volatile uint32_t *) mapped;

    mapped = mmap(NULL, bm_fpga_ddr3_span, PROT_READ | PROT_WRITE, MAP_SHARED,
                  bm_fpga_mem_fd, bm_fpga_ddr3_cpu_phys);
    if (mapped == MAP_FAILED) {
        perror("[FPGA] mmap ddr3");
        munmap((void *) bm_fpga_regs, BM_FPGA_LW_BRIDGE_SPAN);
        bm_fpga_regs = NULL;
        close(bm_fpga_mem_fd);
        bm_fpga_mem_fd = -1;
        return -1;
    }
    bm_fpga_ddr3 = (volatile uint8_t *) mapped;

    return 0;
}

static void bm_fpga_disable_runtime(void)
{
    bm_fpga_cleanup();
}

static int bm_fpga_prepare_layout(const bitmamba_model_t *m)
{
    size_t max_layer_size = 0;
    uint32_t layer_total_cursor = 0;
    uint32_t lm_head_cursor = 0;
    size_t layer_weight_bytes;
    size_t lm_head_weight_bytes;
    size_t weight_region_bytes = 0;
    int max_k_padded = 0;
    int layer_max_m = 0;
    int full_max_m = 0;
    int max_m_accel = 0;
    uint32_t total_needed;
    const char *pref = bm_fpga_env2("BM_FPGA_DDR_LAYOUT", "BT_FPGA_DDR_LAYOUT");

    bm_fpga_zero_layout_state();
    bm_fpga_n_layers = m->config.n_layers;
    bm_fpga_layer_locs = xcalloc((size_t) bm_fpga_n_layers,
                                 sizeof(*bm_fpga_layer_locs));

    for (int l = 0; l < m->config.n_layers; l++) {
        const tensor_t *wts[] = {&m->layers[l].in_proj, &m->layers[l].out_proj};
        uint32_t layer_cursor = 0;

        for (int i = 0; i < BM_FPGA_LAYER_WEIGHTS; i++) {
            size_t nib_size, sign_size;
            int nib_stride, sign_stride;
            int k_padded = ((wts[i]->cols + 2) / 3) * 3;

            bm_fpga_tensor_sizes(wts[i], &nib_size, &sign_size, &nib_stride,
                                 &sign_stride);
            layer_cursor = bm_fpga_advance_weight_cursor(layer_cursor, nib_size,
                                                         sign_size);
            layer_total_cursor = bm_fpga_advance_weight_cursor(layer_total_cursor,
                                                               nib_size,
                                                               sign_size);
            if (k_padded > max_k_padded)
                max_k_padded = k_padded;
            if (wts[i]->rows > layer_max_m)
                layer_max_m = wts[i]->rows;
        }

        if ((size_t) layer_cursor > max_layer_size)
            max_layer_size = (size_t) layer_cursor;
    }

    {
        size_t nib_size, sign_size;
        int nib_stride, sign_stride;

        bm_fpga_tensor_sizes(&m->lm_head, &nib_size, &sign_size, &nib_stride,
                             &sign_stride);
        lm_head_cursor = bm_fpga_advance_weight_cursor(0, nib_size, sign_size);
        if (((m->lm_head.cols + 2) / 3) * 3 > max_k_padded)
            max_k_padded = ((m->lm_head.cols + 2) / 3) * 3;
    }

    layer_weight_bytes = (size_t) layer_total_cursor;
    lm_head_weight_bytes = (size_t) lm_head_cursor;
    full_max_m = (m->lm_head.rows > layer_max_m) ? m->lm_head.rows : layer_max_m;

    if (pref && !strcmp(pref, "streaming")) {
        bm_fpga_layout = BM_FPGA_LAYOUT_STREAMING;
        bm_fpga_lm_head_enabled = 0;
        weight_region_bytes = max_layer_size;
        max_m_accel = layer_max_m;
    } else {
        uint32_t layers_needed =
            (uint32_t) bm_fpga_align_up_size(layer_weight_bytes, 4096) +
            (uint32_t) bm_fpga_align_up_size((size_t) max_k_padded, 4096) +
            (uint32_t) bm_fpga_align_up_size((size_t) layer_max_m * sizeof(int32_t),
                                             4096);
        uint32_t full_needed =
            (uint32_t) bm_fpga_align_up_size(layer_weight_bytes +
                                                 lm_head_weight_bytes,
                                             4096) +
            (uint32_t) bm_fpga_align_up_size((size_t) max_k_padded, 4096) +
            (uint32_t) bm_fpga_align_up_size((size_t) full_max_m * sizeof(int32_t),
                                             4096);

        if ((!pref || !strcmp(pref, "persistent") || !strcmp(pref, "auto")) &&
            full_needed <= bm_fpga_ddr3_span) {
            bm_fpga_layout = BM_FPGA_LAYOUT_PERSISTENT;
            bm_fpga_lm_head_enabled = 1;
            weight_region_bytes = layer_weight_bytes + lm_head_weight_bytes;
            max_m_accel = full_max_m;
        } else if ((!pref || !strcmp(pref, "persistent") ||
                    !strcmp(pref, "auto")) &&
                   layers_needed <= bm_fpga_ddr3_span) {
            bm_fpga_layout = BM_FPGA_LAYOUT_PERSISTENT;
            bm_fpga_lm_head_enabled = 0;
            weight_region_bytes = layer_weight_bytes;
            max_m_accel = layer_max_m;
        } else {
            bm_fpga_layout = BM_FPGA_LAYOUT_STREAMING;
            bm_fpga_lm_head_enabled = 0;
            weight_region_bytes = max_layer_size;
            max_m_accel = layer_max_m;
        }
    }

    total_needed =
        (uint32_t) bm_fpga_align_up_size(weight_region_bytes, 4096) +
        (uint32_t) bm_fpga_align_up_size((size_t) max_k_padded, 4096) +
        (uint32_t) bm_fpga_align_up_size((size_t) max_m_accel * sizeof(int32_t),
                                         4096);
    if (total_needed > bm_fpga_ddr3_span) {
        fprintf(stderr,
                "[FPGA] need %u bytes but DDR3 span is %u bytes\n",
                total_needed, bm_fpga_ddr3_span);
        return -1;
    }

    {
        uint32_t persistent_cursor = 0;

        for (int l = 0; l < m->config.n_layers; l++) {
            const tensor_t *wts[] = {&m->layers[l].in_proj, &m->layers[l].out_proj};
            bm_fpga_wt_loc_t *locs[] = {&bm_fpga_layer_locs[l].in_proj,
                                        &bm_fpga_layer_locs[l].out_proj};
            uint32_t cursor = 0;

            for (int i = 0; i < BM_FPGA_LAYER_WEIGHTS; i++) {
                size_t nib_size, sign_size;
                int nib_stride, sign_stride;

                bm_fpga_tensor_sizes(wts[i], &nib_size, &sign_size, &nib_stride,
                                     &sign_stride);
                if (bm_fpga_layout == BM_FPGA_LAYOUT_PERSISTENT) {
                    bm_fpga_assign_weight_loc(locs[i], &persistent_cursor,
                                              nib_size, sign_size, nib_stride,
                                              sign_stride);
                    bm_fpga_repack_tensor_to_loc(wts[i], locs[i]);
                } else {
                    bm_fpga_assign_weight_loc(locs[i], &cursor, nib_size,
                                              sign_size, nib_stride,
                                              sign_stride);
                }
            }
        }

        if (bm_fpga_layout == BM_FPGA_LAYOUT_PERSISTENT &&
            bm_fpga_lm_head_enabled) {
            size_t nib_size, sign_size;
            int nib_stride, sign_stride;

            bm_fpga_tensor_sizes(&m->lm_head, &nib_size, &sign_size,
                                 &nib_stride, &sign_stride);
            bm_fpga_assign_weight_loc(&bm_fpga_lm_head_loc, &persistent_cursor,
                                      nib_size, sign_size, nib_stride,
                                      sign_stride);
            bm_fpga_repack_tensor_to_loc(&m->lm_head, &bm_fpga_lm_head_loc);
        }
    }

    {
        uint32_t act_off =
            (uint32_t) bm_fpga_align_up_size(weight_region_bytes, 4096);
        uint32_t res_off =
            act_off +
            (uint32_t) bm_fpga_align_up_size((size_t) max_k_padded, 4096);

        bm_fpga_assign_devmem_buf(&bm_fpga_act_buf, act_off,
                                  (size_t) max_k_padded);
        bm_fpga_assign_devmem_buf(&bm_fpga_res_buf, res_off,
                                  (size_t) max_m_accel * sizeof(int32_t));
    }

    bm_fpga_raw_buf = xmalloc((size_t) max_m_accel * sizeof(int32_t));
    return 0;
}

int bm_fpga_model_init(const bitmamba_model_t *m)
{
    const char *disable = bm_fpga_env2("BM_FPGA_DISABLE", "BT_FPGA_DISABLE");

    if (disable && disable[0] != '\0' && strcmp(disable, "0") != 0)
        return 1;

    bm_fpga_ddr3_cpu_phys = bm_fpga_env_u32("BM_FPGA_DDR3_BASE",
                                            "BT_FPGA_DDR3_BASE",
                                            0x24000000);
    bm_fpga_ddr3_avm_base = bm_fpga_env_u32("BM_FPGA_DDR3_AVM_BASE",
                                            "BT_FPGA_DDR3_AVM_BASE",
                                            0x24000000);
    bm_fpga_ddr3_span = bm_fpga_env_u32("BM_FPGA_DDR3_SPAN",
                                        "BT_FPGA_DDR3_SPAN",
                                        0x1C000000);

    if (bm_fpga_map_regs() != 0)
        return -1;

    if (bm_fpga_prepare_layout(m) != 0) {
        bm_fpga_cleanup();
        return -1;
    }

    fprintf(stderr,
            "[FPGA] BitMamba accelerator ready (backend=devmem, layout=%s, lm_head=%s)\n",
            bm_fpga_layout_name(bm_fpga_layout),
            bm_fpga_lm_head_enabled ? "fpga" : "cpu");
    return 0;
}

bool bm_fpga_active(void)
{
    return bm_fpga_regs != NULL;
}

void bm_fpga_cleanup(void)
{
    bm_fpga_reset_runtime_state();

    if (bm_fpga_ddr3)
        munmap((void *) bm_fpga_ddr3, bm_fpga_ddr3_span);
    if (bm_fpga_regs)
        munmap((void *) bm_fpga_regs, BM_FPGA_LW_BRIDGE_SPAN);
    if (bm_fpga_mem_fd >= 0)
        close(bm_fpga_mem_fd);

    bm_fpga_mem_fd = -1;
    bm_fpga_regs = NULL;
    bm_fpga_ddr3 = NULL;
    bm_fpga_ddr3_span = 0;
}

static int bm_fpga_load_streaming_layer(int layer, const bitmamba_block_t *b)
{
    if (bm_fpga_layout == BM_FPGA_LAYOUT_PERSISTENT ||
        bm_fpga_cached_layer == layer) {
        return 0;
    }

    bm_fpga_repack_tensor_to_loc(&b->in_proj, &bm_fpga_layer_locs[layer].in_proj);
    bm_fpga_repack_tensor_to_loc(&b->out_proj,
                                 &bm_fpga_layer_locs[layer].out_proj);
    bm_fpga_cached_layer = layer;
    return 0;
}

static void bm_fpga_upload_activations(const int8_t *q8_buf, int k)
{
    int k_padded = ((k + 2) / 3) * 3;
    uint8_t *dst = (uint8_t *) bm_fpga_act_buf.cpu;

    memcpy(dst, q8_buf, (size_t) k);
    memset(dst + k, 0, (size_t) (k_padded - k));
}

static int bm_fpga_gemv(const tensor_t *w,
                        const bm_fpga_wt_loc_t *loc,
                        int32_t *results)
{
    int m = w->rows;
    int k = ((w->cols + 2) / 3) * 3;
    uint32_t act_phys = bm_fpga_act_buf.dma_addr;
    uint32_t res_phys = bm_fpga_res_buf.dma_addr;
    int rows_done = 0;

    while (rows_done < m) {
        int tile_m = m - rows_done;
        uint32_t tile_nib;
        uint32_t tile_sign;

        if (tile_m > BM_FPGA_MAX_DIM_M)
            tile_m = BM_FPGA_MAX_DIM_M;

        tile_nib = loc->nib.dma_addr +
                   (uint32_t) rows_done * (uint32_t) loc->nib_stride;
        tile_sign = loc->sign.dma_addr +
                    (uint32_t) rows_done * (uint32_t) loc->sign_stride;

        bm_fpga_reg_write(BM_REG_NIB_BASE, tile_nib);
        bm_fpga_reg_write(BM_REG_SIGN_BASE, tile_sign);
        bm_fpga_reg_write(BM_REG_DIM_M, (uint32_t) tile_m);
        bm_fpga_reg_write(BM_REG_DIM_K, (uint32_t) k);
        bm_fpga_reg_write(BM_REG_DIM_N3, (uint32_t) (k / 3));
        bm_fpga_reg_write(BM_REG_ACT_DDR3_BASE, act_phys);
        bm_fpga_reg_write(BM_REG_RES_DDR3_BASE, res_phys);
        bm_fpga_reg_write(BM_REG_CTRL, BM_CTRL_START | BM_CTRL_DDR3_MODE);

        if (bm_fpga_wait_done() < 0)
            return -1;

        memcpy(&results[rows_done], (const void *) bm_fpga_res_buf.cpu,
               (size_t) tile_m * sizeof(int32_t));
        rows_done += tile_m;
    }

    return 0;
}

static int bm_fpga_gemv_dequant(float *out,
                                const tensor_t *w,
                                const bm_fpga_wt_loc_t *loc,
                                float inv_scale)
{
    if (bm_fpga_gemv(w, loc, bm_fpga_raw_buf) != 0)
        return -1;

    {
        float dequant = inv_scale * w->scale;
        for (int r = 0; r < w->rows; r++)
            out[r] = (float) bm_fpga_raw_buf[r] * dequant;
    }
    return 0;
}

void bm_fpga_block_step(int layer,
                        bitmamba_block_t *b,
                        const float *u,
                        float *out_buffer,
                        float *proj_out,
                        float *y,
                        float *bl_x_norm,
                        int8_t *bl_x_quant)
{
    float scale_x;
    float inv_scale;

    if (!bm_fpga_active()) {
        block_step(b, u, out_buffer, proj_out, y, bl_x_norm, bl_x_quant);
        return;
    }

    if (bm_fpga_load_streaming_layer(layer, b) != 0) {
        bm_fpga_disable_runtime();
        block_step(b, u, out_buffer, proj_out, y, bl_x_norm, bl_x_quant);
        return;
    }

    scale_x = bm_fpga_prepare_quant(u, b->d_model, &b->in_proj_norm, bl_x_norm,
                                    bl_x_quant);
    inv_scale = 1.0f / (scale_x * b->in_proj.scale);
    bm_fpga_upload_activations(bl_x_quant, b->in_proj.cols);
    if (bm_fpga_gemv_dequant(proj_out, &b->in_proj,
                             &bm_fpga_layer_locs[layer].in_proj,
                             inv_scale) != 0) {
        bm_fpga_disable_runtime();
        block_step(b, u, out_buffer, proj_out, y, bl_x_norm, bl_x_quant);
        return;
    }

    block_ssm_scan(b, proj_out, y);

    scale_x = bm_fpga_prepare_quant(y, b->d_inner, &b->out_proj_norm,
                                    bl_x_norm, bl_x_quant);
    inv_scale = 1.0f / (scale_x * b->out_proj.scale);
    bm_fpga_upload_activations(bl_x_quant, b->out_proj.cols);
    if (bm_fpga_gemv_dequant(out_buffer, &b->out_proj,
                             &bm_fpga_layer_locs[layer].out_proj,
                             inv_scale) != 0) {
        bm_fpga_disable_runtime();
        g_kernels.bitlinear_forward(y, b->d_inner, &b->out_proj,
                                    &b->out_proj_norm, out_buffer, bl_x_norm,
                                    bl_x_quant);
    }
}

void bm_fpga_lm_head_forward(const bitmamba_model_t *m,
                             const float *x,
                             float *logits,
                             float *x_norm_buf,
                             int8_t *x_quant_buf)
{
    float scale_x;
    float inv_scale;

    if (!bm_fpga_active() || !bm_fpga_lm_head_enabled) {
        g_kernels.bitlinear_forward(x, m->config.d_model, &m->lm_head,
                                    &m->lm_head_norm, logits, x_norm_buf,
                                    x_quant_buf);
        return;
    }

    scale_x = bm_fpga_prepare_quant(x, m->config.d_model, &m->lm_head_norm,
                                    x_norm_buf, x_quant_buf);
    inv_scale = 1.0f / (scale_x * m->lm_head.scale);
    bm_fpga_upload_activations(x_quant_buf, m->lm_head.cols);
    if (bm_fpga_gemv_dequant(logits, &m->lm_head, &bm_fpga_lm_head_loc,
                             inv_scale) != 0) {
        bm_fpga_disable_runtime();
        g_kernels.bitlinear_forward(x, m->config.d_model, &m->lm_head,
                                    &m->lm_head_norm, logits, x_norm_buf,
                                    x_quant_buf);
    }
}

#endif /* BM_FPGA */
