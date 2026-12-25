# INT8 convolution accelerator for YOLO26s pothole detection on the Kria KV260

An INT8 convolution engine written in C++ for Vitis HLS 2022.1. It runs the standard convolutions of a
YOLO26s road-pothole detector on the FPGA of an AMD/Xilinx Kria KV260; the rest of the network runs on
the ARM CPU.

| | v1 | v2 + software optimization |
|---|---|---|
| Full model, per image | 37.3 s | **0.94 s** (~40x faster) |

Detections are identical to the CPU INT8 reference.

## Example detections

Output of the detector running on the KV260, with the convolutions executed by the FPGA engine. Each box
shows the class and the confidence score.

![Road photo with five detections](results/photo_10_2026-12-18_13-41-02_fpga.jpg)

![Road photo with three detections](results/photo_12_2026-12-18_13-41-02_fpga.jpg)

| `pothole_1001` | `pothole_10` |
|---|---|
| ![Pothole next to a storm drain, one detection](results/pothole_1001_fpga.jpg) | ![Road with several potholes and overlapping detections](results/pothole_10_fpga.jpg) |

## Repository layout

| Path | Contents |
|---|---|
| `v1/` | First version: `int8_t*` AXI ports, BRAM buffers |
| `v2/` | Fast version: 128-bit AXI ports, URAM row-block buffers |
| `board/` | Python scripts that quantize the model and run it on the KV260 with PYNQ |
| `results/` | Example images annotated by the detector on the board |

`v1/` and `v2/` each contain the engine (`conv_engine.cpp`, `conv_engine.h`), the testbench (`tb_conv.cpp`), the
build script (`run_hls.tcl`) and the reference data for 6 layers (`testvectors/`).

## Overview

| Item | Details |
|---|---|
| Board | Kria KV260: Zynq UltraScale+ MPSoC XCK26, 4x Cortex-A53, 4 GB DDR4 |
| Software | Ubuntu 22.04 + Kria-PYNQ |
| Model | YOLO26s (Ultralytics), 1 class (pothole), 640x640 input |
| Model size | 9.47 M parameters, 20.8 GFLOPs |
| Training | By our team, on a Kaggle pothole dataset |

### FPGA / CPU split

| Runs on | Operations |
|---|---|
| FPGA | Standard 3x3 and 1x1 convolutions: 94 layers, ~98 % of the compute |
| ARM CPU (PyTorch) | Depthwise convolutions, attention, upsample, concat, decoding, NMS |

### Quantization

The arithmetic is bit-exact between Python and the hardware.

| Item | Format |
|---|---|
| Activations | INT8, per tensor |
| Weights | INT8, per output channel |
| Bias and accumulator | int32 |
| Requantization | `mid = clamp((acc*m0 + 2^(sh-1)) >> sh)` |
| Activation function | 256-entry lookup table (LUT) for SiLU |
| Data layout | HWC, channels padded to multiples of 16 |

### Accuracy

Kaggle validation set, 395 images:

| Model | mAP50 | mAP50-95 |
|---|---|---|
| Float32 | 0.804 | 0.534 |
| INT8 (engine arithmetic) | 0.804 | 0.515 |

## v1: first version

- Generic INT8 convolution engine: kernel 1 or 3, stride 1 or 2.
- Tile of 16 input x 16 output channels.
- `int8_t*` AXI ports, which means narrow memory accesses.
- Line and weight buffers in BRAM. The first synthesis needed 289 BRAM18, more than the 288 available;
  `ARRAY_RESHAPE` / `ARRAY_PARTITION` pragmas reduced this to 95.
- On the board: 6/6 test layers bit-exact, at 0.12–0.43 GMAC/s (memory-bound).
- Full model: 37.3 s per image, of which 33.9 s in the FPGA engine.

## v2: what changed

- **Wide memory access:** 128-bit AXI ports for input, weights and output (16 int8 values per beat),
  with bursts of 64 and 8 outstanding transactions. Input, weights, parameters and output each have
  their own AXI bundle, as in v1.
- **Row-block tiling:** 512 KB input and 512 KB output buffers in URAM. The output of each block is
  written in one contiguous burst sequence.
- **Weight reuse:** within a row block, the weight buffer is loaded once per 16-output-channel tile.
- **Compute:** one flattened pixel/MAC loop pipelined at II=1, giving 256 INT8 MACs per clock, with 16
  parallel requantization + LUT units.

### Synthesis (target clock 5 ns)

| BRAM | DSP | FF | LUT | URAM | Estimated Fmax |
|---|---|---|---|---|---|
| 64 | 254 | ~29.9 K | ~64.9 K | 32 | 274 MHz |

The design runs at 100 MHz on the board.

### Test layers on the board

All 6 layers pass bit-exact, at 2.5–16.4 GMAC/s per layer.

| Layer (kernel, stride, channels, input size) | v1 | v2 |
|---|---|---|
| k3 s2, 16->32, 40x40 | 8.54 ms | 0.25 ms |
| k3 s2, 32->64, 40x40 | 32.73 ms | 0.59 ms |
| k1 s1, 64->64, 40x40 | 47.38 ms | 0.83 ms |
| k3 s1, 32->16, 40x40 | 17.14 ms | 0.58 ms |
| k1 s1, 512->256, 20x20 | 342.50 ms | 3.20 ms |
| k1 s1, 32->16, 40x40 | 6.62 ms | 0.32 ms |

## System and software optimization

**Vivado design:** Zynq MPSoC + `conv_engine` IP at 100 MHz. All 4 `m_axi` ports go through SmartConnect
to `S_AXI_HP1_FPD` (128-bit), and the control registers are at `0xA000_0000`. The engine is driven from
Python with PYNQ.

**Python side, with the same bitstream:**

- Results passed from one convolution to the next stay INT8 in DDR: 43 of 94 inputs are reused this
  way, and 30 outputs are never dequantized.
- Each layer has one DMA buffer of exactly the right size.
- Tensors use `channels_last`, so quantizing and dequantizing is a linear copy.

**Lessons learned:**

- Leaving `gmem1`–`gmem3` unconnected hung the engine.
- Vivado kept using an old IP with the same name. Check for a 128-bit RDATA in the `.hwh` file.
- Run `sudo xmutil unloadapp` before using PYNQ.
- Use the CPU-only PyTorch wheel on the A53.
- Downscale 12 MP photos to 1280 px to avoid running out of RAM.

## Results

Full model on the KV260, time per image:

| Version | FPGA engine | Copy/quantize | CPU | Total |
|---|---|---|---|---|
| v1 | 33.9 s | 1.2 s | 2.2 s | 37.3 s |
| v2 | 0.47 s | 0.75 s | 1.19 s | 2.41 s |
| v2 + software optimization | 0.46 s | 0.24 s | 0.24 s | **0.94 s** |

- ~40x faster end to end; the engine alone is 72x faster (v1 to v2).
- Detections are identical to the CPU INT8 reference.
- Batch test: 147 Sarajevo road photos in 287 s, with 0.5–1.0 s of detection per image
  (~0.85 s average).

## How to build

Open the Vitis HLS 2022.1 Command Prompt, go into `v1/` or `v2/`, and run:

```
vitis_hls -f run_hls.tcl
```

The script runs the C simulation with the testbench, then synthesis, then the IP export. The testbench
compares the engine output byte for byte with the reference outputs in `testvectors/` (6 layers,
bit-exact) and ends with `6/6 test vectors passed`.

## Running on the KV260

| File in `board/` | Purpose |
|---|---|
| `run_model_fast.py` | Full model with the software optimizations above (INT8 chaining, exact DMA buffers) |
| `run_model_on_board.py` | First, simple full-model runner |
| `test_conv_on_board.py` | Runs the 6 test layers on the FPGA and checks PASS/FAIL |
| `quantize.py` | INT8 quantization, bit-exact emulation and export |
| `calib_stats.json` | Cached calibration ranges for each layer |
| `chain_cache.json` | Layers whose output the CPU reads; all other outputs stay INT8 in DDR |

### 1. Copy the files to `~/conv` on the board

- `conv.bit` and `conv.hwh` from Vivado
- `xconv_engine_hw.h` from the HLS export
- the files from `board/`
- the `testvectors/` folder from `v2/` (needed for the layer test)
- the trained model, named `best_model_armin.pt`, and your images

The bitstream, the model and the input images are not included in this repository.

PyTorch on the board must be the CPU wheel:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### 2. Unload the default FPGA app

```bash
sudo xmutil unloadapp
```

### 3. Run

Run these commands in `~/conv`.

Layer test:

```bash
sudo bash -c "source /etc/profile.d/pynq_venv.sh && python3 test_conv_on_board.py"
```

One image, with timing and a check against the CPU INT8 reference:

```bash
sudo bash -c "source /etc/profile.d/pynq_venv.sh && python3 run_model_fast.py imgs/pothole_1001.jpg --compare --profile"
```

A whole folder, producing annotated images and `results.csv`:

```bash
sudo bash -c "source /etc/profile.d/pynq_venv.sh && python3 run_model_fast.py sarajevo --out sarajevo"
```

This writes the annotated `*_det.jpg` images next to the originals, so a second run would process them as
new photos. To avoid that, use a separate output folder, for example `--out sarajevo_results`.

`quantize.py --eval` and `quantize.py --export` are meant for a PC. They expect the model at
`../best_model_armin.pt` and the Kaggle dataset at `../data/kaggle`, relative to the script.

## Next steps

- 200 MHz clock (engine time ~0.23 s)
- 32x32 MAC array
- Depthwise convolutions and attention on the FPGA
