/*
 * bmpk_format.h — on-disk layout for pre-packed BitMamba models (.bmpk)
 *
 * A .bmpk file is a standalone BitMamba model whose ternary weights
 * (in_proj, out_proj, lm_head) are already engine-striped for the
 * DE10-Nano T-MAC FPGA accelerator. At inference time each layer
 * switch becomes a flat memcpy into DDR3 — no nibble/sign shuffling
 * on the ARM hot path.
 *
 * The format stamps num_engines / beat_bytes so a file produced for
 * one RTL version is rejected by another. Float32 tensors
 * (embeddings, norms, conv1d, SSM recurrence variables) are copied
 * verbatim from the source .bin.
 *
 * File layout:
 *   [bmpk_header_t]
 *   [bmpk_layer_dir_t[n_layers]]   (blob-aligned)
 *   (per-layer interleaved data: norms + conv/SSM floats + in_proj + out_proj)
 *   (lm_head nib/sign blobs)
 *   (embed, norm_f, lm_head_norm f32 blobs)
 *
 * All weight nib/sign blobs are BMPK_BLOB_ALIGN-aligned from the start
 * of the file so DMA into 128-bit DDR3 beats is beat-aligned.
 */

#ifndef BMPK_FORMAT_H
#define BMPK_FORMAT_H

#include <stdint.h>

#define BMPK_MAGIC0 'B'
#define BMPK_MAGIC1 'M'
#define BMPK_MAGIC2 'P'
#define BMPK_MAGIC3 'K'
#define BMPK_MAGIC4 'M'
#define BMPK_MAGIC5 'D'
#define BMPK_MAGIC6 'L'
#define BMPK_MAGIC7 '\0'

#define BMPK_VERSION      1
#define BMPK_FMT_TMAC_TL2 1   /* engine-striped T-MAC TL2 */
#define BMPK_BLOB_ALIGN   64  /* 4x beat size; matches btpk alignment */
#define BMPK_NUM_ENGINES  32
#define BMPK_BEAT_BYTES   16

/*
 * One ternary weight directory entry. nib/sign blobs are stored at
 * file offsets nib_off / sign_off and are exactly nib_size / sign_size
 * bytes long. Strides are in bytes per output row.
 *
 * When cols % 3 != 0, the tail 1-2 ternary weights form one extra
 * padded 3-weight group (w0, w1, 0) — same as the FPGA's K-padding.
 */
typedef struct {
    uint32_t rows;
    uint32_t cols;
    int32_t  n3;            /* ((cols + 2) / 3)                */
    int32_t  k_padded;      /* = n3 * 3                        */
    int32_t  nib_stride;    /* bytes per row of striped nib    */
    int32_t  sign_stride;   /* bytes per row of striped sign   */
    uint64_t nib_off;
    uint64_t nib_size;      /* = rows * nib_stride             */
    uint64_t sign_off;
    uint64_t sign_size;     /* = rows * sign_stride            */
    float    scale;         /* per-tensor ternary scale        */
    uint32_t _pad;
} bmpk_weight_dir_t;

/*
 * One float32 tensor directory entry. Shape is carried explicitly so
 * the loader can restore tensor_t metadata without parsing per-blob
 * headers. ndim is 1..3; unused shape[] slots are zero.
 */
typedef struct {
    uint64_t off;
    uint64_t n_elements;
    uint32_t ndim;
    uint32_t shape[3];
} bmpk_f32_dir_t;

/* Per-layer directory. Mirrors bitmamba_block_t's tensor members. */
typedef struct {
    bmpk_f32_dir_t    in_proj_norm;
    bmpk_f32_dir_t    conv1d_w;
    bmpk_f32_dir_t    conv1d_b;
    bmpk_f32_dir_t    dt_bias;
    bmpk_f32_dir_t    A_log;
    bmpk_f32_dir_t    D;
    bmpk_f32_dir_t    out_proj_norm;
    bmpk_weight_dir_t in_proj;
    bmpk_weight_dir_t out_proj;
} bmpk_layer_dir_t;

/* File header. All offsets are absolute bytes into the .bmpk file. */
typedef struct {
    char     magic[8];       /* "BMPKMDL\0"                   */
    uint32_t version;        /* BMPK_VERSION                  */
    uint32_t format;         /* BMPK_FMT_TMAC_TL2             */
    uint32_t num_engines;    /* FPGA parallel lanes           */
    uint32_t beat_bytes;     /* DDR3 beat width               */

    /* Mirrors bitmamba config_t */
    int32_t  vocab_size;
    int32_t  d_model;
    int32_t  n_layers;
    int32_t  n_heads;

    /* Model-wide float32 tensors (copied from .bin) */
    bmpk_f32_dir_t embed;
    bmpk_f32_dir_t norm_f;
    bmpk_f32_dir_t lm_head_norm;

    /* LM head bitlinear projection — engine-striped */
    bmpk_weight_dir_t lm_head;

    /* bmpk_layer_dir_t[n_layers] starts here (blob-aligned) */
    uint64_t layers_off;

    uint64_t total_file_size;
} bmpk_header_t;

#endif /* BMPK_FORMAT_H */
