/*
 * fpga.c -- FPGA BitNet offload integration for BitMamba inference.
 *
 * Compiled only when USE_FPGA is defined. Includes bitnet_fpga.h in exactly
 * one translation unit so its static globals are instantiated once.
 */

#ifdef USE_FPGA

#include "../../software/bitmamba_fpga/bitnet_fpga.h"
#include "bitmamba.h"

/* Return packed byte size of one tensor as laid out in .fpga.bin.
 * This must be independent of runtime offload eligibility; otherwise tensor
 * base addresses drift when some tensors fall back to CPU. */
static int fpga_tensor_packed_size(const tensor_t *t)
{
    int padded = ((t->cols + FPGA_NUM_PES - 1) / FPGA_NUM_PES) * FPGA_NUM_PES;
    return t->rows * (padded / FPGA_NUM_PES) * FPGA_BYTES_PER_BEAT;
}

/* Assign DDR3 base address and row stride for one tensor.
 * If cols > FPGA_MAX_DIM_K the tensor is left with ddr3_base=0 (CPU path). */
static int setup_fpga_tensor(tensor_t *t, uint32_t addr)
{
    t->ddr3_base = 0;
    t->fpga_stride = 0;
    if (t->cols > FPGA_MAX_DIM_K)
        return 0;

    int padded = ((t->cols + FPGA_NUM_PES - 1) / FPGA_NUM_PES) * FPGA_NUM_PES;
    t->ddr3_base = addr;
    t->fpga_stride = (padded / FPGA_NUM_PES) * FPGA_BYTES_PER_BEAT;
    return 1;
}

int model_fpga_init(bitmamba_model_t *m, const char *fpga_bin_path,
                    uint32_t ddr3_base, uint32_t ddr3_span)
{
    if (fpga_init(ddr3_base, ddr3_span) < 0)
        return -1;
    if (fpga_load_weights(fpga_bin_path) < 0) {
        fpga_cleanup();
        return -1;
    }

    uint32_t off = 0;
    int enabled = 0;
    int fallback = 0;

    for (int i = 0; i < m->config.n_layers; i++) {
        tensor_t *in = &m->layers[i].in_proj;
        tensor_t *out = &m->layers[i].out_proj;

        if (setup_fpga_tensor(in, ddr3_base + off)) {
            enabled++;
            fprintf(stderr,
                    "[FPGA] Layer %d in_proj enabled (M=%d K=%d stride=%d base=0x%08X)\n",
                    i, in->rows, in->cols, in->fpga_stride, in->ddr3_base);
        } else {
            fallback++;
            fprintf(stderr,
                    "[FPGA] Layer %d in_proj CPU fallback (K=%d > maxK=%d)\n",
                    i, in->cols, FPGA_MAX_DIM_K);
        }
        off += (uint32_t)fpga_tensor_packed_size(in);

        if (setup_fpga_tensor(out, ddr3_base + off)) {
            enabled++;
            fprintf(stderr,
                    "[FPGA] Layer %d out_proj enabled (M=%d K=%d stride=%d base=0x%08X)\n",
                    i, out->rows, out->cols, out->fpga_stride, out->ddr3_base);
        } else {
            fallback++;
            fprintf(stderr,
                    "[FPGA] Layer %d out_proj CPU fallback (K=%d > maxK=%d)\n",
                    i, out->cols, FPGA_MAX_DIM_K);
        }
        off += (uint32_t)fpga_tensor_packed_size(out);
    }

    if (setup_fpga_tensor(&m->lm_head, ddr3_base + off)) {
        enabled++;
        fprintf(stderr,
                "[FPGA] lm_head enabled (M=%d K=%d stride=%d base=0x%08X)\n",
                m->lm_head.rows,
                m->lm_head.cols,
                m->lm_head.fpga_stride,
                m->lm_head.ddr3_base);
    } else {
        fallback++;
        fprintf(stderr,
                "[FPGA] lm_head CPU fallback (K=%d > maxK=%d)\n",
                m->lm_head.cols, FPGA_MAX_DIM_K);
    }
    off += (uint32_t)fpga_tensor_packed_size(&m->lm_head);

    if (off > ddr3_span) {
        fprintf(stderr,
                "[FPGA] Tensor map exceeds DDR span: used=%u span=%u\n",
                off, ddr3_span);
        fpga_cleanup();
        return -1;
    }

    fprintf(stderr,
            "[FPGA] Init OK: %d layers, tensors enabled=%d fallback=%d, mapped=%u bytes\n",
            m->config.n_layers, enabled, fallback, off);
    m->fpga_enabled = true;
    return 0;
}

void model_fpga_cleanup(void)
{
    fpga_cleanup();
}

void fpga_bitlinear_layer(const float *x, int K, int M,
                          const float *norm_weight, uint32_t weight_base,
                          float weight_scale, int stride, float *out)
{
    bitlinear_forward_fpga(x, K, M, norm_weight, weight_base, weight_scale,
                           stride, out);
}

#endif /* USE_FPGA */
