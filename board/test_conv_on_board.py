"""
Run the INT8 conv engine on the KV260 (PYNQ) for every test vector and compare with the
bit-exact Python reference. Also prints the time per layer.

Files needed on the board, in one folder:
  conv.bit, conv.hwh            bitstream + hardware handoff from Vivado (same base name)
  xconv_engine_hw.h             register map from Vitis HLS:
                                conv_engine_prj/solution1/impl/misc/drivers/conv_engine_v1_0/src/
  testvectors/                  folder exported by quantize.py

Usage (on the board):  sudo python3 test_conv_on_board.py
                   or  run the same code in a Jupyter cell.
"""
import os, re, time
import numpy as np
from pynq import Overlay, allocate

HERE = os.path.dirname(os.path.abspath(__file__))
TV = os.path.join(HERE, "testvectors")


def read_offsets(header):
    """Parse '#define XCONV_ENGINE_CONTROL_ADDR_<NAME>_DATA 0x..' lines from the HLS driver header."""
    regs = {}
    for line in open(header):
        m = re.match(r"#define\s+XCONV_ENGINE_\w*?ADDR_(\w+?)_DATA\s+0x([0-9a-fA-F]+)", line)
        if m:
            regs[m.group(1).lower()] = int(m.group(2), 16)
    need = ["ifm", "wgt", "bias", "m0", "shift", "lut", "ofm", "cinp", "coutp", "h", "w", "k", "stride", "pad"]
    missing = [n for n in need if n not in regs]
    if missing:
        raise RuntimeError(f"registers not found in {header}: {missing}")
    return regs


def buf_from_file(path, dtype):
    data = np.fromfile(path, dtype=dtype)
    b = allocate(shape=data.shape, dtype=dtype)
    b[:] = data
    b.flush()
    return b


def run_vector(ip, regs, d):
    cinp, coutp, h, w, k, s, pad, ho, wo = map(int, open(os.path.join(d, "meta.txt")).readline().split())
    bufs = {
        "ifm": buf_from_file(os.path.join(d, "in.bin"), np.int8),
        "wgt": buf_from_file(os.path.join(d, "weights.bin"), np.int8),
        "bias": buf_from_file(os.path.join(d, "bias.bin"), np.int32),
        "m0": buf_from_file(os.path.join(d, "m0.bin"), np.int32),
        "shift": buf_from_file(os.path.join(d, "shift.bin"), np.int32),
        "lut": buf_from_file(os.path.join(d, "lut.bin"), np.int8),
    }
    ofm = allocate(shape=(ho * wo * coutp,), dtype=np.int8)
    bufs["ofm"] = ofm
    for name, b in bufs.items():                      # 64-bit addresses: low word, then high word
        addr = b.device_address
        ip.write(regs[name], addr & 0xFFFFFFFF)
        ip.write(regs[name] + 4, (addr >> 32) & 0xFFFFFFFF)
    for name, v in dict(cinp=cinp, coutp=coutp, h=h, w=w, k=k, stride=s, pad=pad).items():
        ip.write(regs[name], v)

    t0 = time.perf_counter()
    ip.write(0x00, 1)                                 # ap_start
    while (ip.read(0x00) & 0x2) == 0:                 # wait for ap_done
        pass
    dt = time.perf_counter() - t0

    ofm.invalidate()
    ref = np.fromfile(os.path.join(d, "out_ref.bin"), dtype=np.int8)
    bad = int(np.count_nonzero(np.asarray(ofm) != ref))
    macs = ho * wo * coutp * cinp * k * k
    for b in bufs.values():
        b.freebuffer()
    return bad, ref.size, dt, macs, (k, s, cinp, coutp, h, w)


if __name__ == "__main__":
    ol = Overlay(os.path.join(HERE, "conv.bit"))
    ip = ol.conv_engine_0
    regs = read_offsets(os.path.join(HERE, "xconv_engine_hw.h"))
    names = open(os.path.join(TV, "list.txt")).read().split()
    ok = 0
    for n in names:
        bad, total, dt, macs, (k, s, ci, co, h, w) = run_vector(ip, regs, os.path.join(TV, n))
        status = "PASS" if bad == 0 else f"FAIL ({bad}/{total} bytes differ)"
        print(f"{n}: k={k} s={s} cin={ci} cout={co} in={h}x{w}  {dt*1e3:7.2f} ms  "
              f"{macs/dt/1e9:6.2f} GMAC/s  {status}")
        ok += bad == 0
    print(f"{ok}/{len(names)} test vectors passed on the FPGA")
