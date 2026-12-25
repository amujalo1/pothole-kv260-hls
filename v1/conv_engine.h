#ifndef CONV_ENGINE_H
#define CONV_ENGINE_H

#include <stdint.h>

// Tile size: the engine computes T output channels x T input channels per clock.
#define T 16

// Buffer limits derived from the YOLO26s pothole model at 640x640 (see layers.json):
//   largest k * W * cinp           = 61440 bytes  -> LB_WORDS * T
//   largest k * k * cinp (per out) = 4608         -> WB_DEPTH * T
#define LB_WORDS 3840
#define WB_DEPTH 288

// One INT8 convolution layer (1x1 or 3x3, stride 1 or 2) on HWC tensors.
//   ifm   : [h][w][cinp]                      int8, cinp multiple of T
//   wgt   : [coutp/T][k][k][cinp/T][T o][T i] int8
//   bias  : [coutp] int32   m0: [coutp] int32   shift: [coutp] int32
//   lut   : [256] int8 activation table (SiLU or identity)
//   ofm   : [ho][wo][coutp]                   int8
void conv_engine(const int8_t *ifm, const int8_t *wgt,
                 const int32_t *bias, const int32_t *m0, const int32_t *shift,
                 const int8_t *lut, int8_t *ofm,
                 int cinp, int coutp, int h, int w, int k, int stride, int pad);

#endif
