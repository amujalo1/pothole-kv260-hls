"""
Run the full YOLO26s pothole detector on the KV260, with every standard convolution
(94 layers, ~98 % of the compute) executed by the INT8 conv engine in the FPGA.
Everything else (depthwise convs, attention, upsample, concat, add, max-pool, box decoding,
NMS) runs on the ARM CPU in PyTorch / Ultralytics.

Files needed in this folder on the board:
  conv.bit, conv.hwh, xconv_engine_hw.h     from Vivado / Vitis HLS (same as the layer test)
  best_model_armin.pt                       the trained model
  quantize.py, calib_stats.json             quantization code + cached calibration scales
  some images (.jpg)

Usage (on the board):
  sudo bash -c "source /etc/profile.d/pynq_venv.sh && python3 run_model_on_board.py slika.jpg"
  ... --mode cpu-int8    same integer arithmetic on the CPU (reference, no FPGA)
  ... --mode float       original float model on the CPU
  ... --compare          FPGA run + CPU INT8 reference, checks both give identical boxes
"""
import argparse, ctypes, os, re, sys, time
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import quantize as q                                   # noqa: E402

q.CKPT = os.path.join(HERE, "best_model_armin.pt")


# ----------------------------------------------------------------------------- engines
class FpgaEngine:
    """The conv engine in the FPGA, driven through PYNQ."""

    def __init__(self, bit, header):
        from pynq import Overlay, allocate
        self._allocate = allocate
        self.ol = Overlay(bit)
        self.ip = self.ol.conv_engine_0
        self.regs = {}
        for line in open(header):
            m = re.match(r"#define\s+XCONV_ENGINE_\w*?ADDR_(\w+?)_DATA\s+0x([0-9a-fA-F]+)", line)
            if m:
                self.regs[m.group(1).lower()] = int(m.group(2), 16)

    def alloc(self, n, dtype):
        return self._allocate(shape=(n,), dtype=dtype)

    @staticmethod
    def flush(b):
        b.flush()

    @staticmethod
    def invalidate(b):
        b.invalidate()

    def run(self, bufs, scalars):
        for name, b in bufs.items():
            a = b.device_address
            self.ip.write(self.regs[name], a & 0xFFFFFFFF)
            self.ip.write(self.regs[name] + 4, (a >> 32) & 0xFFFFFFFF)
        for name, v in scalars.items():
            self.ip.write(self.regs[name], int(v))
        self.ip.write(0x00, 1)
        t0 = time.perf_counter()
        while (self.ip.read(0x00) & 0x2) == 0:
            if time.perf_counter() - t0 > 30:
                raise RuntimeError("conv engine did not finish within 30 s")


class MockEngine:
    """The same HLS C++ kernel compiled for the host CPU (for testing without a board)."""

    def __init__(self, lib):
        self.lib = ctypes.CDLL(lib)
        P = ctypes.c_void_p
        self.lib.conv_engine_c.argtypes = [P] * 7 + [ctypes.c_int] * 7

    @staticmethod
    def alloc(n, dtype):
        return np.zeros(n, dtype=dtype)

    @staticmethod
    def flush(b):
        pass

    invalidate = flush

    def run(self, bufs, s):
        p = lambda k: bufs[k].ctypes.data_as(ctypes.c_void_p)
        self.lib.conv_engine_c(p("ifm"), p("wgt"), p("bias"), p("m0"), p("shift"), p("lut"), p("ofm"),
                               s["cinp"], s["coutp"], s["h"], s["w"], s["k"], s["stride"], s["pad"])


# ----------------------------------------------------------------------------- model
def install_engine(layers, qparams, eng, imgsz=640):
    """Replace the forward of every engine conv with a call to the FPGA engine."""
    stats = {"calls": 0, "engine_s": 0.0, "copy_s": 0.0}
    per_layer = {}
    for name, mod, conv, act in layers:
        qp = qparams[name]
        cout, cin, k, _ = conv.weight.shape
        cinp, coutp = q.pad16(cin), q.pad16(cout)
        w = q.pack_weights(qp["wq"], cinp, coutp).reshape(-1)
        b, m0, sh, lut = q.pack_params(qp, coutp)
        bufs = {}
        for key, arr in (("wgt", w), ("bias", b), ("m0", m0), ("shift", sh), ("lut", lut)):
            bufs[key] = eng.alloc(arr.size, arr.dtype)
            bufs[key][:] = arr
            eng.flush(bufs[key])
        per_layer[name] = dict(cin=cin, cout=cout, cinp=cinp, coutp=coutp, k=k,
                               s=conv.stride[0], p=conv.padding[0], bufs=bufs, qp=qp)
    # activation buffers: largest layer at 640x640 is 640*640*16 = 6.5 MB in, 3.3 MB out
    ifm = eng.alloc(8 * 1024 * 1024, np.int8)
    ofm = eng.alloc(8 * 1024 * 1024, np.int8)

    for name, mod, conv, act in layers:
        L = per_layer[name]

        def fwd(x, L=L):
            qp = L["qp"]
            _, C, H, W = x.shape
            Ho = (H + 2 * L["p"] - L["k"]) // L["s"] + 1
            Wo = (W + 2 * L["p"] - L["k"]) // L["s"] + 1
            assert H * W * L["cinp"] <= ifm.size and Ho * Wo * L["coutp"] <= ofm.size
            t0 = time.perf_counter()
            xq = (x[0] / qp["s_in"]).round().clamp(-128, 127).to(torch.int8)       # C H W
            v = np.asarray(ifm)[: H * W * L["cinp"]].reshape(H, W, L["cinp"])
            v[:, :, :C] = xq.permute(1, 2, 0).numpy()
            if C < L["cinp"]:
                v[:, :, C:] = 0
            eng.flush(ifm)
            t1 = time.perf_counter()
            bufs = dict(L["bufs"], ifm=ifm, ofm=ofm)
            eng.run(bufs, dict(cinp=L["cinp"], coutp=L["coutp"], h=H, w=W, k=L["k"], stride=L["s"], pad=L["p"]))
            t2 = time.perf_counter()
            eng.invalidate(ofm)
            y = np.asarray(ofm)[: Ho * Wo * L["coutp"]].reshape(Ho, Wo, L["coutp"])[:, :, : L["cout"]]
            out = torch.from_numpy(y.astype(np.float32)).permute(2, 0, 1)[None] * qp["s_out"]
            stats["calls"] += 1
            stats["engine_s"] += t2 - t1
            stats["copy_s"] += (t1 - t0) + (time.perf_counter() - t2)
            return out.contiguous()

        mod.forward = fwd
    return stats


def install_cpu_int8(layers, qparams):
    for name, mod, conv, act in layers:
        qp = qparams[name]

        def fwd(x, qp=qp, conv=conv):
            xq = (x.double() / qp["s_in"]).round().clamp(-128, 127).to(torch.int64)
            return (q.int_conv(xq, qp, conv).double() * qp["s_out"]).float()

        mod.forward = fwd


def detect(yolo, img, conf):
    r = yolo.predict(source=img, imgsz=640, conf=conf, device="cpu", verbose=False)[0]
    boxes = r.boxes.xyxy.numpy().round(1)
    scores = r.boxes.conf.numpy().round(3)
    return r, boxes, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--mode", choices=["fpga", "cpu-int8", "float", "mock"], default="fpga")
    ap.add_argument("--compare", action="store_true", help="also run the CPU INT8 reference and compare boxes")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--lib", default=os.path.join(HERE, "libconv_engine.so"), help="for --mode mock")
    a = ap.parse_args()

    t = time.perf_counter()
    yolo, net, layers, qparams = q.build(cache=os.path.join(HERE, "calib_stats.json"))
    print(f"model loaded, {len(layers)} engine layers ({time.perf_counter() - t:.1f} s)")

    ref = None
    if a.compare:
        yolo_ref, net_ref, layers_ref, qp_ref = q.build(cache=os.path.join(HERE, "calib_stats.json"))
        install_cpu_int8(layers_ref, qp_ref)

    stats = None
    if a.mode in ("fpga", "mock"):
        eng = FpgaEngine(os.path.join(HERE, "conv.bit"), os.path.join(HERE, "xconv_engine_hw.h")) \
            if a.mode == "fpga" else MockEngine(a.lib)
        stats = install_engine(layers, qparams, eng)
    elif a.mode == "cpu-int8":
        install_cpu_int8(layers, qparams)

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    for img in a.images:
        if stats:
            stats.update(calls=0, engine_s=0.0, copy_s=0.0)
        t = time.perf_counter()
        r, boxes, scores = detect(yolo, img, a.conf)
        dt = time.perf_counter() - t
        out = os.path.join(HERE, "results", os.path.splitext(os.path.basename(img))[0] + f"_{a.mode}.jpg")
        import cv2
        cv2.imwrite(out, r.plot())
        print(f"\n{os.path.basename(img)}: {len(boxes)} pothole(s) in {dt:.2f} s  -> {out}")
        for bx, sc in zip(boxes, scores):
            print(f"   box {[round(float(v), 1) for v in bx]}  conf {float(sc):.3f}")
        if stats:
            print(f"   engine calls: {stats['calls']}, time in FPGA engine: {stats['engine_s']:.2f} s, "
                  f"data copy/quantize: {stats['copy_s']:.2f} s, rest (CPU ops, NMS): "
                  f"{dt - stats['engine_s'] - stats['copy_s']:.2f} s")
        if a.compare:
            _, rb, rs = detect(yolo_ref, img, a.conf)
            same = rb.shape == boxes.shape and np.allclose(rb, boxes) and np.allclose(rs, scores)
            print("   CPU INT8 reference:", "IDENTICAL boxes" if same else f"DIFFERENT ({len(rb)} boxes)")


if __name__ == "__main__":
    main()
