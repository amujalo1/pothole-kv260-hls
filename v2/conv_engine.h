#ifndef CONV_ENGINE_H
#define CONV_ENGINE_H

#include <stdint.h>
#include <ap_int.h>

// One 128-bit bus word = 16 int8 lanes (lane i in bits [8i+7 : 8i], i.e. byte i in memory).
typedef ap_uint<128> v16_t;

#define T 16                 // 16 input x 16 output channels per clock
#define WB_DEPTH 288         // max k*k*cinp/16 (3x3 conv with 512 input channels)
#define IB_WORDS 32768       // input row block: 512 KB (URAM)
#define OB_WORDS 32768       // output row block: 512 KB (URAM)

// One INT8 convolution layer (1x1 or 3x3, stride 1 or 2) on HWC tensors.
// Same memory layout and register names as v1:
//   ifm   : [h][w][cinp]                      cinp multiple of 16, 16 channels per bus word
//   wgt   : [coutp/16][k][k][cinp/16][16 o][16 i] -> one bus word per (t, o)
//   bias, m0, shift : [coutp] int32     lut : [256] int8
//   ofm   : [ho][wo][coutp]
void conv_engine(const v16_t *ifm, const v16_t *wgt,
                 const int32_t *bias, const int32_t *m0, const int32_t *shift,
                 const int8_t *lut, v16_t *ofm,
                 int cinp, int coutp, int h, int w, int k, int stride, int pad);

#endif
