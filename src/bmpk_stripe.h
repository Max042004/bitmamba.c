/*
 * bmpk_stripe.h — shared T-MAC engine-striping primitives.
 *
 * Header-only so the offline packer (pack_bmpk, no BM_FPGA define) and
 * the FPGA runtime (bm_fpga.c, with BM_FPGA) can both emit byte-identical
 * striped blobs. If the FPGA encoding ever changes, bump BMPK_VERSION.
 */

#ifndef BMPK_STRIPE_H
#define BMPK_STRIPE_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#include "bmpk_format.h"

/*
 * T-MAC 3-group encoding table. Indexed by (t0+1, t1+1, t2+1) where each
 * ternary weight is in {-1, 0, 1}. The low bit is the group sign, the
 * high 4 bits are the LUT nibble addressing the precomputed partial sum.
 * Must stay byte-identical to BM_TMAC3_ENC in bm_fpga.c.
 */
static const uint8_t BMPK_TMAC3_ENC[3][3][3] = {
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

/*
 * Decode one ternary weight from a 2-bit packed byte (4 weights per byte).
 *   bits = 0 -> -1,  1 -> 0,  2 -> +1, 3 -> saturate to +1 (matches bm_fpga)
 */
static inline int8_t bmpk_decode_bits(uint8_t byte, int pos)
{
    int bits = (byte >> ((pos & 3) * 2)) & 0x03;
    int val = bits - 1;
    return (int8_t) (val > 1 ? 1 : val);
}

/* Compute engine-striped sizes for an [rows x cols] ternary weight. */
static inline void bmpk_weight_sizes(int rows, int cols,
                                     int *k_padded, int *n3,
                                     int *nib_stride, int *sign_stride,
                                     size_t *nib_size, size_t *sign_size)
{
    int kp = ((cols + 2) / 3) * 3;
    int n3_val = kp / 3;
    int tiles_per_row = (n3_val + BMPK_NUM_ENGINES - 1) / BMPK_NUM_ENGINES;
    int sign_beats_per_row = (n3_val + 127) / 128;

    *k_padded = kp;
    *n3 = n3_val;
    *nib_stride = tiles_per_row * BMPK_BEAT_BYTES;
    *sign_stride = sign_beats_per_row * BMPK_BEAT_BYTES;
    *nib_size = (size_t) rows * (size_t) *nib_stride;
    *sign_size = (size_t) rows * (size_t) *sign_stride;
}

/*
 * Engine-stripe a 2-bit packed ternary weight into the DDR3 byte image
 * the T-MAC FPGA expects. Output buffers must be sized per
 * bmpk_weight_sizes(); they are zeroed before writing, so tail groups
 * with cols % 3 != 0 remain zero-padded (matches FPGA K-padding).
 *
 * `packed` is in .bin format: 4 weights/byte, row-major,
 * with per-row stride = (cols + 3) / 4 bytes.
 */
static inline void bmpk_stripe_packed(const uint8_t *packed,
                                      int rows, int cols,
                                      uint8_t *nib_out, int nib_stride,
                                      uint8_t *sign_out, int sign_stride)
{
    int n3_total = (cols + 2) / 3;
    int packed_stride = (cols + 3) / 4;
    int tiles_per_row = nib_stride / BMPK_BEAT_BYTES;

    memset(nib_out, 0, (size_t) rows * (size_t) nib_stride);
    memset(sign_out, 0, (size_t) rows * (size_t) sign_stride);

    for (int r = 0; r < rows; r++) {
        const uint8_t *prow = packed + (size_t) r * (size_t) packed_stride;
        uint8_t *nib_row = nib_out + (size_t) r * (size_t) nib_stride;
        uint8_t *sign_row = sign_out + (size_t) r * (size_t) sign_stride;

        for (int t = 0; t < tiles_per_row; t++) {
            uint8_t *beat = nib_row + (size_t) t * BMPK_BEAT_BYTES;

            for (int e = 0; e < BMPK_NUM_ENGINES; e++) {
                int g = t * BMPK_NUM_ENGINES + e;
                if (g >= n3_total)
                    break;

                int col_base = g * 3;
                int8_t t0 = bmpk_decode_bits(prow[col_base / 4], col_base);
                int8_t t1 = (col_base + 1 < cols)
                                ? bmpk_decode_bits(prow[(col_base + 1) / 4],
                                                   col_base + 1)
                                : 0;
                int8_t t2 = (col_base + 2 < cols)
                                ? bmpk_decode_bits(prow[(col_base + 2) / 4],
                                                   col_base + 2)
                                : 0;
                uint8_t enc = BMPK_TMAC3_ENC[t0 + 1][t1 + 1][t2 + 1];
                int nibble = enc >> 1;
                int sign_bit = enc & 1;

                if (e & 1)
                    beat[e / 2] |= (uint8_t) (nibble << 4);
                else
                    beat[e / 2] |= (uint8_t) (nibble & 0x0F);

                if (sign_bit) {
                    int tile = g / BMPK_NUM_ENGINES;
                    int eng = g % BMPK_NUM_ENGINES;
                    int sign_beat = tile / 4;
                    int chunk = tile % 4;
                    int byte_off = sign_beat * BMPK_BEAT_BYTES +
                                   chunk * 4 + eng / 8;
                    sign_row[byte_off] |= (uint8_t) (1 << (eng & 7));
                }
            }
        }
    }
}

#endif /* BMPK_STRIPE_H */
