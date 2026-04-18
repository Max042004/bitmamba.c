#pragma once

#include "bitmamba.h"

int bm_fpga_model_init(const bitmamba_model_t *m);
void bm_fpga_cleanup(void);
bool bm_fpga_active(void);

void bm_fpga_block_step(int layer,
                        bitmamba_block_t *b,
                        const float *u,
                        float *out_buffer,
                        float *proj_out,
                        float *y,
                        float *bl_x_norm,
                        int8_t *bl_x_quant);

void bm_fpga_lm_head_forward(const bitmamba_model_t *m,
                             const float *x,
                             float *logits,
                             float *x_norm_buf,
                             int8_t *x_quant_buf);
