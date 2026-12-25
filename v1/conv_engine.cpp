// INT8 convolution engine for the YOLO26s pothole detector on the Kria KV260.
//
// Version 1: correct and synthesizable baseline.
//   * 16 x 16 = 256 INT8 MACs per clock (one T-wide input vector times a T x T weight block)
//   * weights of the current 16 output channels held on chip (wbuf)
//   * the k input rows needed for one output row held on chip (line buffer lb)
//   * requantization (int32 -> int8 with fixed-point multiplier m0 and shift) + 256-entry LUT
//     for the activation (SiLU or identity), bit-exact with quantize.py
//
// Known v1 limitations (next steps): input rows are re-read for every group of 16 output
// channels and for every output row; ports are 8/32-bit (no 128/512-bit packing yet);
// loading and computing are not overlapped (no DATAFLOW yet).

#include "conv_engine.h"

static inline int8_t sat8(int64_t v) {
    return v > 127 ? (int8_t)127 : (v < -128 ? (int8_t)-128 : (int8_t)v);
}

void conv_engine(const int8_t *ifm, const int8_t *wgt,
                 const int32_t *bias, const int32_t *m0, const int32_t *shift,
                 const int8_t *lut, int8_t *ofm,
                 int cinp, int coutp, int h, int w, int k, int stride, int pad) {
#pragma HLS INTERFACE m_axi port=ifm    offset=slave bundle=gmem0 depth=6553600 max_read_burst_length=256
#pragma HLS INTERFACE m_axi port=wgt    offset=slave bundle=gmem1 depth=1179648 max_read_burst_length=256
#pragma HLS INTERFACE m_axi port=bias   offset=slave bundle=gmem2 depth=512
#pragma HLS INTERFACE m_axi port=m0     offset=slave bundle=gmem2 depth=512
#pragma HLS INTERFACE m_axi port=shift  offset=slave bundle=gmem2 depth=512
#pragma HLS INTERFACE m_axi port=lut    offset=slave bundle=gmem2 depth=256
#pragma HLS INTERFACE m_axi port=ofm    offset=slave bundle=gmem3 depth=3276800 max_write_burst_length=256
#pragma HLS INTERFACE s_axilite port=cinp
#pragma HLS INTERFACE s_axilite port=coutp
#pragma HLS INTERFACE s_axilite port=h
#pragma HLS INTERFACE s_axilite port=w
#pragma HLS INTERFACE s_axilite port=k
#pragma HLS INTERFACE s_axilite port=stride
#pragma HLS INTERFACE s_axilite port=pad
#pragma HLS INTERFACE s_axilite port=return

    static int8_t wbuf[WB_DEPTH][T][T];
#pragma HLS ARRAY_RESHAPE variable=wbuf dim=3 complete
#pragma HLS ARRAY_PARTITION variable=wbuf dim=2 complete
    static int8_t lb[LB_WORDS][T];
#pragma HLS ARRAY_RESHAPE variable=lb dim=2 complete
    int8_t lutb[256];
    int32_t bq[T], mq[T], sq[T];
#pragma HLS ARRAY_PARTITION variable=bq complete
#pragma HLS ARRAY_PARTITION variable=mq complete
#pragma HLS ARRAY_PARTITION variable=sq complete

    const int ho = (h + 2 * pad - k) / stride + 1;
    const int wo = (w + 2 * pad - k) / stride + 1;
    const int ct = cinp / T;            // input-channel tiles
    const int nt = k * k * ct;          // weight words per output tile
    const int row_words = w * ct;       // T-wide words in one input row

LOAD_LUT:
    for (int i = 0; i < 256; i++) {
#pragma HLS PIPELINE II=1
        lutb[i] = lut[i];
    }

OUT_TILES:
    for (int ot = 0; ot < coutp / T; ot++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=32
    LOAD_W:
        for (int t = 0; t < nt; t++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=288
            for (int o = 0; o < T; o++) {
                for (int i = 0; i < T; i++) {
#pragma HLS PIPELINE II=1
                    wbuf[t][o][i] = wgt[((ot * nt + t) * T + o) * T + i];
                }
            }
        }
    LOAD_P:
        for (int o = 0; o < T; o++) {
#pragma HLS PIPELINE II=1
            bq[o] = bias[ot * T + o];
            mq[o] = m0[ot * T + o];
            sq[o] = shift[ot * T + o];
        }

    ROWS:
        for (int oy = 0; oy < ho; oy++) {
#pragma HLS LOOP_TRIPCOUNT min=20 max=320
        LOAD_ROWS:
            for (int ky = 0; ky < k; ky++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=3
                const int iy = oy * stride - pad + ky;
                const bool row_ok = (iy >= 0) && (iy < h);
                for (int wd = 0; wd < row_words; wd++) {
#pragma HLS LOOP_TRIPCOUNT min=20 max=3840
                    for (int i = 0; i < T; i++) {
#pragma HLS PIPELINE II=1
                        lb[ky * row_words + wd][i] = row_ok ? ifm[((long)iy * row_words + wd) * T + i] : (int8_t)0;
                    }
                }
            }

        COLS:
            for (int ox = 0; ox < wo; ox++) {
#pragma HLS LOOP_TRIPCOUNT min=20 max=320
                int32_t acc[T];
#pragma HLS ARRAY_PARTITION variable=acc complete
                for (int o = 0; o < T; o++) {
#pragma HLS UNROLL
                    acc[o] = bq[o];
                }

                // walk (ky, kx, it) with counters instead of divisions
                int ky = 0, kx = 0, it = 0;
            MAC:
                for (int t = 0; t < nt; t++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=288
#pragma HLS PIPELINE II=1
                    const int ix = ox * stride - pad + kx;
                    const bool col_ok = (ix >= 0) && (ix < w);
                    const int addr = ky * row_words + ix * ct + it;
                    int8_t xv[T];
#pragma HLS ARRAY_PARTITION variable=xv complete
                    for (int i = 0; i < T; i++) {
#pragma HLS UNROLL
                        xv[i] = col_ok ? lb[addr][i] : (int8_t)0;
                    }
                    for (int o = 0; o < T; o++) {
#pragma HLS UNROLL
                        int32_t s = 0;
                        for (int i = 0; i < T; i++) {
#pragma HLS UNROLL
                            s += (int32_t)wbuf[t][o][i] * (int32_t)xv[i];
                        }
                        acc[o] += s;
                    }
                    if (++it == ct) { it = 0; if (++kx == k) { kx = 0; ++ky; } }
                }

            REQUANT:
                for (int o = 0; o < T; o++) {
#pragma HLS PIPELINE II=1
                    const int64_t prod = (int64_t)acc[o] * (int64_t)mq[o];
                    const int64_t rnd = (int64_t)1 << (sq[o] - 1);
                    const int8_t mid = sat8((prod + rnd) >> sq[o]);
                    ofm[(((long)oy * wo + ox) * (coutp / T) + ot) * T + o] = lutb[(int)mid + 128];
                }
            }
        }
    }
}
