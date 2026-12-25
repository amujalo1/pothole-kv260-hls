// INT8 convolution engine for the YOLO26s pothole detector on the Kria KV260 -- version 2.
//
// Changes against v1 (which reached ~1 % of its peak):
//   1. 128-bit AXI ports: 16 bytes per bus beat instead of 1.
//   2. Row blocking with on-chip input and output buffers (URAM): a block of input rows is read
//      once and reused for all output-channel tiles; weights are re-read once per block only
//      (deep layers fit in a single block, so their weights are read exactly once).
//   3. The pixel loop and the MAC loop are flattened into one pipeline with II=1, and the
//      requantization of all 16 outputs happens in parallel, so a 1x1 layer with 16 input
//      channels no longer spends ~30 cycles of overhead per 1 cycle of MACs.
// Arithmetic is unchanged and bit-exact with quantize.py.

#include "conv_engine.h"

static inline int8_t lane(const v16_t &v, int i) {
#pragma HLS INLINE
    return (int8_t)(ap_int<8>)v.range(8 * i + 7, 8 * i);
}

static inline int8_t sat8(ap_int<64> v) {
#pragma HLS INLINE
    return v > 127 ? (int8_t)127 : (v < -128 ? (int8_t)-128 : (int8_t)v);
}

void conv_engine(const v16_t *ifm, const v16_t *wgt,
                 const int32_t *bias, const int32_t *m0, const int32_t *shift,
                 const int8_t *lut, v16_t *ofm,
                 int cinp, int coutp, int h, int w, int k, int stride, int pad) {
#pragma HLS INTERFACE m_axi port=ifm   offset=slave bundle=gmem0 depth=409600 max_read_burst_length=64  num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=wgt   offset=slave bundle=gmem1 depth=73728  max_read_burst_length=64  num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=bias  offset=slave bundle=gmem2 depth=512
#pragma HLS INTERFACE m_axi port=m0    offset=slave bundle=gmem2 depth=512
#pragma HLS INTERFACE m_axi port=shift offset=slave bundle=gmem2 depth=512
#pragma HLS INTERFACE m_axi port=lut   offset=slave bundle=gmem2 depth=256
#pragma HLS INTERFACE m_axi port=ofm   offset=slave bundle=gmem3 depth=204800 max_write_burst_length=64 num_write_outstanding=8
#pragma HLS INTERFACE s_axilite port=cinp
#pragma HLS INTERFACE s_axilite port=coutp
#pragma HLS INTERFACE s_axilite port=h
#pragma HLS INTERFACE s_axilite port=w
#pragma HLS INTERFACE s_axilite port=k
#pragma HLS INTERFACE s_axilite port=stride
#pragma HLS INTERFACE s_axilite port=pad
#pragma HLS INTERFACE s_axilite port=return

    static v16_t ibuf[IB_WORDS];
#pragma HLS BIND_STORAGE variable=ibuf type=ram_2p impl=uram
    static v16_t obuf[OB_WORDS];
#pragma HLS BIND_STORAGE variable=obuf type=ram_2p impl=uram
    static v16_t wbuf[WB_DEPTH][T];
#pragma HLS ARRAY_PARTITION variable=wbuf dim=2 complete
    int8_t lutb[256];
#pragma HLS ARRAY_PARTITION variable=lutb complete
    int32_t bq[T], mq[T], sq[T];
#pragma HLS ARRAY_PARTITION variable=bq complete
#pragma HLS ARRAY_PARTITION variable=mq complete
#pragma HLS ARRAY_PARTITION variable=sq complete

    const int ho = (h + 2 * pad - k) / stride + 1;
    const int wo = (w + 2 * pad - k) / stride + 1;
    const int ct = cinp / T;           // input-channel words per pixel
    const int cot = coutp / T;         // output-channel tiles
    const int nt = k * k * ct;         // MAC steps per output pixel
    const int row_words = w * ct;      // bus words per input row

    // rows per block: limited by the input and the output buffer
    const int rin_max = IB_WORDS / row_words;
    const int r_in = (rin_max - k) / stride + 1;
    const int r_out = OB_WORDS / (wo * cot);
    const int r_max = r_in < r_out ? r_in : r_out;

LOAD_LUT:
    for (int i = 0; i < 256; i++) {
#pragma HLS PIPELINE II=1
        lutb[i] = lut[i];
    }

BLOCKS:
    for (int oy0 = 0; oy0 < ho; oy0 += r_max) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=13
        const int R = (ho - oy0) < r_max ? (ho - oy0) : r_max;
        const int rows_in = (R - 1) * stride + k;
        const int iy0 = oy0 * stride - pad;

    LOAD_IN:
        for (int rr = 0; rr < rows_in; rr++) {
#pragma HLS LOOP_TRIPCOUNT min=3 max=51
            const int iy = iy0 + rr;
            const bool ok = (iy >= 0) && (iy < h);
            for (int wd = 0; wd < row_words; wd++) {
#pragma HLS LOOP_TRIPCOUNT min=20 max=3840
#pragma HLS PIPELINE II=1
                ibuf[rr * row_words + wd] = ok ? ifm[(long)iy * row_words + wd] : (v16_t)0;
            }
        }

    OUT_TILES:
        for (int ot = 0; ot < cot; ot++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=32
        LOAD_W:
            for (int t = 0; t < nt; t++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=288
                for (int o = 0; o < T; o++) {
#pragma HLS PIPELINE II=1
                    wbuf[t][o] = wgt[((long)ot * nt + t) * T + o];
                }
            }
        LOAD_P:
            for (int o = 0; o < T; o++) {
#pragma HLS PIPELINE II=1
                bq[o] = bias[ot * T + o];
            }
            for (int o = 0; o < T; o++) {
#pragma HLS PIPELINE II=1
                mq[o] = m0[ot * T + o];
            }
            for (int o = 0; o < T; o++) {
#pragma HLS PIPELINE II=1
                sq[o] = shift[ot * T + o];
            }

        ROWS:
            for (int r = 0; r < R; r++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=25
                int32_t acc[T];
#pragma HLS ARRAY_PARTITION variable=acc complete
                int ox = 0, t = 0, ky = 0, kx = 0, it = 0;
                const int total = wo * nt;
            PIX_MAC:
                for (int idx = 0; idx < total; idx++) {
#pragma HLS LOOP_TRIPCOUNT min=20 max=5760
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=obuf inter false
                    const int ix = ox * stride - pad + kx;
                    const bool col_ok = (ix >= 0) && (ix < w);
                    const int addr = (r * stride + ky) * row_words + ix * ct + it;
                    const v16_t xw = col_ok ? ibuf[addr] : (v16_t)0;

                    int32_t nacc[T];
#pragma HLS ARRAY_PARTITION variable=nacc complete
                    for (int o = 0; o < T; o++) {
#pragma HLS UNROLL
                        const v16_t ww = wbuf[t][o];
                        int32_t s = 0;
                        for (int i = 0; i < T; i++) {
#pragma HLS UNROLL
                            s += (int32_t)lane(ww, i) * (int32_t)lane(xw, i);
                        }
                        nacc[o] = (t == 0 ? bq[o] : acc[o]) + s;
                        acc[o] = nacc[o];
                    }

                    if (t == nt - 1) {
                        v16_t ov = 0;
                        for (int o = 0; o < T; o++) {
#pragma HLS UNROLL
                            const ap_int<64> prod = (ap_int<64>)nacc[o] * (ap_int<64>)mq[o];
                            const ap_int<64> rnd = (ap_int<64>)1 << (sq[o] - 1);
                            const int8_t mid = sat8((prod + rnd) >> sq[o]);
                            ov.range(8 * o + 7, 8 * o) = (ap_uint<8>)(uint8_t)lutb[(int)mid + 128];
                        }
                        obuf[(r * wo + ox) * cot + ot] = ov;
                    }

                    // advance (it, kx, ky) inside a pixel, then the pixel
                    if (t == nt - 1) {
                        t = 0; it = 0; kx = 0; ky = 0; ox++;
                    } else {
                        t++;
                        if (++it == ct) { it = 0; if (++kx == k) { kx = 0; ky++; } }
                    }
                }
            }
        }

    STORE:
        for (int i = 0; i < R * wo * cot; i++) {
#pragma HLS LOOP_TRIPCOUNT min=20 max=32768
#pragma HLS PIPELINE II=1
            ofm[(long)oy0 * wo * cot + i] = obuf[i];
        }
    }
}
