"""
Faster runner for the YOLO26s pothole detector on the KV260 (same FPGA bitstream as before,
no RTL/HLS change). Compared with run_model_on_board.py:

  1. INT8 chaining: when a conv's output goes straight into another engine conv, the int8 HWC
     result stays in FPGA memory and is used directly as the next layer's input (no dequantize,
     no quantize, no copy, no cache flush). Producer s_out == consumer s_in by construction
     (same calibration tensor), so results stay bit-exact.
  2. One buffer pair per layer, sized exactly -> cache flush/invalidate only touch the bytes used.
  3. (De)quantization in a single multi-threaded torch pass straight into/out of the DMA buffer.
  4. One untimed warm-up run (also used to discover which conv outputs the CPU never reads).
  5. --profile: time per network block type, plus Ultralytics pre/postprocess times.

Usage (on the board, in ~/conv):
  sudo bash -c "source /etc/profile.d/pynq_venv.sh && python3 run_model_fast.py imgs/pothole_1001.jpg --profile"
  ... --compare    also run the CPU INT8 reference and check the boxes are identical
  ... --repeat 5   run each image 5 times and report the average
"""
import argparse, ctypes, os, re, sys, time
from collections import defaultdict
import numpy as np, torch
from torch.overrides import TorchFunctionMode

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import quantize as q                                   # noqa: E402

q.CKPT = os.path.join(HERE, "best_model_armin.pt")
torch.set_num_threads(os.cpu_count() or 4)


# ----------------------------------------------------------------------------- engines
class FpgaEngine:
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
        self._last = {}

    def alloc(self, n, dtype):
        try:
            return self._allocate(shape=(n,), dtype=dtype, cacheable=True)
        except TypeError:
            return self._allocate(shape=(n,), dtype=dtype)

    @staticmethod
    def flush(b):
        b.flush()

    @staticmethod
    def invalidate(b):
        b.invalidate()

    def run(self, bufs, scalars):
        w = self.ip.write
        for name, b in bufs.items():
            a = b.device_address
            if self._last.get(name) != a:              # skip unchanged registers
                w(self.regs[name], a & 0xFFFFFFFF)
                w(self.regs[name] + 4, (a >> 32) & 0xFFFFFFFF)
                self._last[name] = a
        for name, v in scalars.items():
            if self._last.get(name) != v:
                w(self.regs[name], int(v))
                self._last[name] = v
        w(0x00, 1)
        rd = self.ip.read
        t0 = time.perf_counter()
        while (rd(0x00) & 0x2) == 0:
            if time.perf_counter() - t0 > 30:
                raise RuntimeError("conv engine did not finish within 30 s")


class MockEngine:
    """HLS C++ kernel compiled for the host (libconv_engine.so, conv_engine_c with int8 arrays)."""

    def __init__(self, lib):
        self.lib = ctypes.CDLL(lib)
        self.lib.conv_engine_c.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 7

    alloc = staticmethod(lambda n, dtype: np.zeros(n, dtype=dtype))
    flush = invalidate = staticmethod(lambda b: None)

    def run(self, bufs, s):
        p = lambda k: bufs[k].ctypes.data_as(ctypes.c_void_p)
        self.lib.conv_engine_c(p("ifm"), p("wgt"), p("bias"), p("m0"), p("shift"), p("lut"), p("ofm"),
                               s["cinp"], s["coutp"], s["h"], s["w"], s["k"], s["stride"], s["pad"])


class PyEngine(MockEngine):
    """Bit-exact torch emulation of the engine (fast host test of the buffer logic)."""

    def __init__(self):
        self.layers = {}

    def register(self, bufs, qp, conv):
        self.layers[id(bufs["wgt"])] = (qp, conv)

    def run(self, bufs, s):
        qp, conv = self.layers[id(bufs["wgt"])]
        cin = conv.weight.shape[1]
        x = bufs["ifm"][: s["h"] * s["w"] * s["cinp"]].reshape(s["h"], s["w"], s["cinp"])[:, :, :cin]
        xq = torch.from_numpy(x.astype(np.int64)).permute(2, 0, 1)[None]
        y = q.int_conv(xq, qp, conv)[0].permute(1, 2, 0).numpy().astype(np.int8)
        Ho, Wo, cout = y.shape
        o = bufs["ofm"][: Ho * Wo * s["coutp"]].reshape(Ho, Wo, s["coutp"])
        o[:, :, :cout] = y
        o[:, :, cout:] = 0


# ----------------------------------------------------------------------------- tracing
class ReadTracker(TorchFunctionMode):
    """During the warm-up run: which engine outputs are read by anything other than an engine conv."""

    def __init__(self):
        super().__init__()
        self.produced = {}      # id(tensor) -> layer dict (tensors kept alive in self.keep)
        self.keep = []
        self.cpu_read = set()
        self.inside = False

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if not self.inside and getattr(func, "__name__", "") not in ("__get__", "size", "dim"):
            stack = list(args) + list(kwargs.values())
            while stack:
                a = stack.pop()
                if isinstance(a, (list, tuple)):
                    stack.extend(a)
                elif isinstance(a, torch.Tensor) and id(a) in self.produced:
                    self.cpu_read.add(self.produced[id(a)]["name"])
        return func(*args, **kwargs)


# ----------------------------------------------------------------------------- model
def install_engine(layers, qparams, eng):
    stats = {"calls": 0, "chained": 0, "skipped_dequant": 0, "engine_s": 0.0, "copy_s": 0.0,
             "quant_s": 0.0, "flush_s": 0.0, "inval_s": 0.0, "deq_s": 0.0}
    per_layer = defaultdict(float)
    stats["per_layer"] = per_layer
    st = {"tracker": None}
    all_L = []

    def grow(L, key, n):
        if L[key] is None or L[key].size < n:
            L[key] = eng.alloc(n, np.int8)
            if key == "ifm":
                L["ifm_t"] = None
        return L[key]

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
        if isinstance(eng, PyEngine):
            eng.register(bufs, qp, conv)
        L = dict(name=name, cin=cin, cout=cout, cinp=cinp, coutp=coutp, k=k, s=conv.stride[0],
                 p=conv.padding[0], bufs=bufs, s_in=float(qp["s_in"]), s_out=float(qp["s_out"]),
                 ifm=None, ofm=None, ifm_t=None, cpu_reads=True)
        all_L.append(L)

        def fwd(x, L=L):
            _, C, H, W = x.shape
            Ho = (H + 2 * L["p"] - L["k"]) // L["s"] + 1
            Wo = (W + 2 * L["p"] - L["k"]) // L["s"] + 1
            nin, nout = H * W * L["cinp"], Ho * Wo * L["coutp"]
            tr = st["tracker"]
            if tr:
                tr.inside = True
            t0 = time.perf_counter()
            P = getattr(x, "_eng", None)
            if P is not None and P["s_out"] == L["s_in"] and P["coutp"] == L["cinp"] and P["hw"] == (H, W):
                ifm = P["L"]["ofm"]                     # int8 result of the previous conv, already in DDR
                stats["chained"] += 1
            else:
                ifm = grow(L, "ifm", nin)
                if L["ifm_t"] is None or L["ifm_t"].numel() < nin:
                    L["ifm_t"] = torch.from_numpy(np.asarray(ifm))
                v = L["ifm_t"][:nin].view(H, W, L["cinp"])
                xh = x[0].permute(1, 2, 0)              # H W C view; contiguous when x is channels_last
                xq = torch.div(xh, L["s_in"]).round_().clamp_(-128, 127)
                v[:, :, :C].copy_(xq)
                if C < L["cinp"]:
                    v[:, :, C:].zero_()
                tf = time.perf_counter()
                stats["quant_s"] += tf - t0
                eng.flush(ifm)
                stats["flush_s"] += time.perf_counter() - tf
            ofm = grow(L, "ofm", nout)
            t1 = time.perf_counter()
            eng.run(dict(L["bufs"], ifm=ifm, ofm=ofm),
                    dict(cinp=L["cinp"], coutp=L["coutp"], h=H, w=W, k=L["k"], stride=L["s"], pad=L["p"]))
            t2 = time.perf_counter()
            if L["cpu_reads"]:
                eng.invalidate(ofm)
                ti = time.perf_counter()
                stats["inval_s"] += ti - t2
                y = torch.from_numpy(np.asarray(ofm)[:nout]).view(Ho, Wo, L["coutp"])[:, :, : L["cout"]]
                # channels_last output: memory is H W C like the engine, so this is a linear pass
                out_hwc = torch.empty((1, Ho, Wo, L["cout"]), dtype=torch.float32)
                torch.mul(y, L["s_out"], out=out_hwc[0])
                out = out_hwc.permute(0, 3, 1, 2)
                stats["deq_s"] += time.perf_counter() - ti
            else:                                       # nobody on the CPU reads it: shape-only placeholder
                out = torch.empty((1, Ho, Wo, L["cout"]), dtype=torch.float32).permute(0, 3, 1, 2)
                stats["skipped_dequant"] += 1
            out._eng = dict(L=L, s_out=L["s_out"], coutp=L["coutp"], hw=(Ho, Wo))
            stats["calls"] += 1
            stats["engine_s"] += t2 - t1
            dc = (t1 - t0) + (time.perf_counter() - t2)
            stats["copy_s"] += dc
            per_layer[f'{L["name"]} {C}x{H}x{W}->{L["cout"]}x{Ho}x{Wo}'] += dc
            if tr:
                tr.produced[id(out)] = L
                tr.keep.append(out)
                tr.inside = False
            return out

        mod.forward = fwd

    def warmup(run_fn, cache=None):
        """First run: every output is dequantized; record which ones the CPU actually reads.
        If `cache` (JSON list of layer names the CPU reads) exists, no tracing is done."""
        import json
        if cache and os.path.exists(cache):
            reads = set(json.load(open(cache)))
            for L in all_L:
                L["cpu_reads"] = L["name"] in reads
            return run_fn(), sum(not L["cpu_reads"] for L in all_L)
        for L in all_L:
            L["cpu_reads"] = True
        tr = ReadTracker()
        st["tracker"] = tr
        with tr:
            res = run_fn()
        st["tracker"] = None
        for L in all_L:
            L["cpu_reads"] = L["name"] in tr.cpu_read
        if cache:
            json.dump(sorted(tr.cpu_read), open(cache, "w"), indent=0)
        return res, sum(not L["cpu_reads"] for L in all_L)

    return stats, warmup, all_L


def install_cpu_int8(layers, qparams):
    for name, mod, conv, act in layers:
        qp = qparams[name]

        def fwd(x, qp=qp, conv=conv):
            xq = (x.double() / qp["s_in"]).round().clamp(-128, 127).to(torch.int64)
            return (q.int_conv(xq, qp, conv).double() * qp["s_out"]).float()

        mod.forward = fwd


class Profiler:
    """Wall time per top-level network block (net.model[i]), minus the engine/copy time inside it."""

    def __init__(self, net, stats):
        self.t = defaultdict(float)
        self.stats = stats
        self.hooks = []
        for i, m in enumerate(net.model):
            self.hooks.append(m.register_forward_pre_hook(self._pre))
            self.hooks.append(m.register_forward_hook(self._post))
        self.cur = None

    def _eng(self):
        return self.stats["engine_s"] + self.stats["copy_s"] if self.stats else 0.0

    def _pre(self, m, inp):
        self.cur = (time.perf_counter(), self._eng())

    def _post(self, m, inp, out):
        t0, e0 = self.cur
        self.t[type(m).__name__] += (time.perf_counter() - t0) - (self._eng() - e0)

    def reset(self):
        self.t.clear()


def load(path, max_side):
    """Read an image and shrink big photos right away (the model works at 640 anyway)."""
    import cv2
    im = cv2.imread(path)
    if im is None:
        raise RuntimeError(f"cannot read {path}")
    h, w = im.shape[:2]
    f = max_side / max(h, w)
    if f < 1:
        im = cv2.resize(im, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
    return im


def detect(yolo, img, conf):
    r = yolo.predict(source=img, imgsz=640, conf=conf, device="cpu", verbose=False)[0]
    return r, r.boxes.xyxy.numpy().round(1), r.boxes.conf.numpy().round(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--mode", choices=["fpga", "mock", "py"], default="fpga")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--lib", default=os.path.join(HERE, "libconv_engine.so"))
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--max-side", type=int, default=1280, help="shrink bigger photos to this size first")
    ap.add_argument("--out", default=os.path.join(HERE, "results"), help="folder for annotated images + results.csv")
    a = ap.parse_args()

    t = time.perf_counter()
    yolo, net, layers, qparams = q.build(cache=os.path.join(HERE, "calib_stats.json"))
    if a.compare:
        yolo_ref, _, layers_ref, qp_ref = q.build(cache=os.path.join(HERE, "calib_stats.json"))
        install_cpu_int8(layers_ref, qp_ref)
    eng = {"fpga": lambda: FpgaEngine(os.path.join(HERE, "conv.bit"), os.path.join(HERE, "xconv_engine_hw.h")),
           "mock": lambda: MockEngine(a.lib), "py": PyEngine}[a.mode]()
    stats, warmup, all_L = install_engine(layers, qparams, eng)
    print(f"model loaded, {len(layers)} engine layers, torch threads {torch.get_num_threads()} "
          f"({time.perf_counter() - t:.1f} s)")

    import glob
    imgs = []
    for p in a.images:                                  # accept files and folders
        if os.path.isdir(p):
            imgs += sorted(f for f in glob.glob(os.path.join(p, "*"))
                           if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")))
        else:
            imgs.append(p)
    a.images = imgs
    t = time.perf_counter()
    print("warm-up run (one untimed image)...", flush=True)
    im0 = load(a.images[0], a.max_side)
    _, n_skip = warmup(lambda: detect(yolo, im0, a.conf), os.path.join(HERE, "chain_cache.json"))
    del im0
    print(f"warm-up run {time.perf_counter() - t:.2f} s; {n_skip} of {len(all_L)} conv outputs stay int8 in "
          f"FPGA memory (never read by the CPU)")

    pnet = getattr(getattr(yolo, "predictor", None), "model", None)
    pnet = getattr(pnet, "model", net)                 # the model Ultralytics actually runs
    prof = Profiler(pnet, stats) if a.profile else None
    os.makedirs(a.out, exist_ok=True)
    csv = open(os.path.join(a.out, "results.csv"), "w")
    csv.write("image,potholes,seconds,boxes_xyxy_conf\n")
    t_all = time.perf_counter()
    import gc
    for idx, img in enumerate(a.images):
        im = load(img, a.max_side)
        tot = defaultdict(float)
        for rep in range(a.repeat):
            for k in list(stats):
                if k == "per_layer":
                    stats[k].clear()
                else:
                    stats[k] = 0 if isinstance(stats[k], int) else 0.0
            if prof:
                prof.reset()
            t = time.perf_counter()
            r, boxes, scores = detect(yolo, im, a.conf)
            dt = time.perf_counter() - t
            tot["dt"] += dt; tot["eng"] += stats["engine_s"]; tot["copy"] += stats["copy_s"]
            for k, v in r.speed.items():
                tot["speed_" + k] += v / 1000
        n = a.repeat
        dt, e, c = tot["dt"] / n, tot["eng"] / n, tot["copy"] / n
        csv.write(f"{os.path.basename(img)},{len(boxes)},{dt:.3f},\"" + "; ".join(
            f"{b[0]:.0f} {b[1]:.0f} {b[2]:.0f} {b[3]:.0f} {c:.2f}" for b, c in zip(boxes, scores)) + "\"\n")
        csv.flush()
        print(f"\n[{idx + 1}/{len(a.images)}] {os.path.basename(img)}: {len(boxes)} pothole(s), {dt:.3f} s per image "
              f"({1 / dt:.2f} img/s, average of {n})")
        for bx, sc in zip(boxes, scores):
            print(f"   box {[round(float(v), 1) for v in bx]}  conf {float(sc):.3f}")
        print(f"   FPGA engine {e:.3f} s | copy/quantize {c:.3f} s | rest (CPU) {dt - e - c:.3f} s   "
              f"[{stats['calls']} calls, {stats['chained']} chained inputs, "
              f"{stats['skipped_dequant']} outputs not dequantized]")
        if prof:
            sp = {k[6:]: v / n for k, v in tot.items() if k.startswith("speed_")}
            print(f"   Ultralytics: preprocess {sp.get('preprocess', 0):.3f} s, "
                  f"inference {sp.get('inference', 0):.3f} s, postprocess {sp.get('postprocess', 0):.3f} s")
            print(f"   copy breakdown (last run): quantize {stats['quant_s']*1000:.1f} ms, flush {stats['flush_s']*1000:.1f} ms, "
                  f"invalidate {stats['inval_s']*1000:.1f} ms, dequantize {stats['deq_s']*1000:.1f} ms")
            print("   slowest layers for copy (last run):")
            for kname, v in sorted(stats["per_layer"].items(), key=lambda kv: -kv[1])[:8]:
                print(f"      {kname:45s} {v*1000:7.1f} ms")
            if hasattr(eng, "ol"):
                b = all_L[0]["ofm"]
                print(f"   buffer cacheable: {getattr(b, 'cacheable', '?')}")
            print("   CPU time inside the network by block type (last run, without engine/copy):")
            for kname, v in sorted(prof.t.items(), key=lambda kv: -kv[1]):
                if v > 0.0005:
                    print(f"      {kname:12s} {v * 1000:8.1f} ms")
        if not a.no_save:
            import cv2
            out = os.path.join(a.out, os.path.splitext(os.path.basename(img))[0] + "_det.jpg")
            cv2.imwrite(out, r.plot())
            print(f"   saved {out}")
        if a.compare:
            _, rb, rs = detect(yolo_ref, im, a.conf)
            same = rb.shape == boxes.shape and np.allclose(rb, boxes) and np.allclose(rs, scores)
            print("   CPU INT8 reference:", "IDENTICAL boxes" if same else f"DIFFERENT ({len(rb)} boxes: {rb} {rs})")
        del r, im
        gc.collect()
    csv.close()
    n = len(a.images)
    print(f"\nDone: {n} images in {time.perf_counter() - t_all:.1f} s -> {a.out} (annotated images + results.csv)")


if __name__ == "__main__":
    main()
