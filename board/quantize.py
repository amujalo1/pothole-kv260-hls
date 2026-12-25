"""
INT8 quantization of the YOLO26s pothole detector for the KV260 conv engine.

Integer scheme (bit-exact with the HLS kernel):
  x_q   = clamp(round(x / s_in), -128, 127)                 per-tensor, symmetric
  w_q   = clamp(round(w / s_w[o]), -127, 127)               per-output-channel, symmetric
  acc   = sum(w_q * x_q) + b_q[o],  b_q = round(b / (s_in * s_w[o]))   int32
  mid   = clamp((acc * m0[o] + 2^(sh[o]-1)) >> sh[o], -128, 127)       int8, scale s_mid
  y_q   = LUT[mid + 128]                                     int8, scale s_out
  LUT   = clamp(round(act(q * s_mid) / s_out))               act = SiLU or identity

Only standard convolutions (groups == 1) go to the engine. Depthwise convs, the
attention matmuls, upsample, concat, add and max-pool stay on the CPU in float.

Usage:
  python quantize.py --eval      # bit-exact INT8 emulation of the whole model + mAP
  python quantize.py --export    # weights.bin, params.bin, layers.json, test vectors
"""
import argparse, glob, json, math, os, random
import numpy as np, torch, torch.nn.functional as F, cv2
from ultralytics import YOLO
from ultralytics.nn.modules.conv import Conv

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "..", "best_model_armin.pt")
KAGGLE = os.path.join(HERE, "..", "data", "kaggle")
T = 16                      # engine tile: 16 input x 16 output channels
PCT = 0.9999                # calibration percentile
pad16 = lambda c: (c + T - 1) // T * T


def letterbox(path, s=640):
    im = cv2.imread(path); h, w = im.shape[:2]; r = s / max(h, w)
    im = cv2.resize(im, (round(w * r), round(h * r)), interpolation=cv2.INTER_LINEAR)
    c = np.full((s, s, 3), 114, np.uint8); c[:im.shape[0], :im.shape[1]] = im
    return torch.from_numpy(c[:, :, ::-1].copy()).permute(2, 0, 1).float()[None] / 255


def engine_layers(net):
    """(name, conv2d, act) for every conv the engine runs, in module order."""
    out, wrapped = [], set()
    for name, m in net.named_modules():
        if isinstance(m, Conv):
            wrapped.add(id(m.conv))
            if m.conv.groups == 1:
                act = "silu" if isinstance(m.act, torch.nn.SiLU) else "identity"
                out.append((name, m, m.conv, act))
    for name, m in net.named_modules():
        if isinstance(m, torch.nn.Conv2d) and id(m) not in wrapped and m.groups == 1:
            out.append((name, m, m, "identity"))
    return out


def pct_abs(t):
    x = t.detach().abs().flatten().double()
    k = max(1, int(PCT * x.numel()))
    return x.kthvalue(k).values.item()


def calibrate(net, layers, n_img=128):
    stats = {name: {"in": [], "mid": [], "out": []} for name, *_ in layers}
    hooks = []
    for name, mod, conv, act in layers:
        def hk(m, inp, out, name=name, conv=conv, act=act, mod=mod):
            x = inp[0]
            pre = F.conv2d(x, conv.weight, conv.bias, conv.stride, conv.padding)
            stats[name]["in"].append(pct_abs(x))
            stats[name]["mid"].append(pct_abs(pre))
            stats[name]["out"].append(pct_abs(out))
        hooks.append(mod.register_forward_hook(hk))
    random.seed(0)
    imgs = random.sample(sorted(glob.glob(os.path.join(KAGGLE, "train/images/*.jpg"))), n_img)
    with torch.no_grad():
        for p in imgs:
            net(letterbox(p))
    for h in hooks:
        h.remove()
    return {k: {kk: float(np.mean(v)) for kk, v in d.items()} for k, d in stats.items()}


def quantize_layer(conv, act, st):
    s_in = max(st["in"], 1e-8) / 127
    s_mid = max(st["mid"], 1e-8) / 127
    s_out = max(st["out"], 1e-8) / 127 if act == "silu" else s_mid
    w = conv.weight.detach().double()
    b = conv.bias.detach().double() if conv.bias is not None else torch.zeros(w.shape[0], dtype=torch.float64)
    s_w = (w.abs().amax(dim=(1, 2, 3)).clamp(min=1e-12) / 127)
    wq = (w / s_w[:, None, None, None]).round().clamp(-127, 127).to(torch.int8)
    bq = (b / (s_in * s_w)).round().to(torch.int64)
    assert bq.abs().max() < 2**31
    m0, sh = [], []
    for o in range(w.shape[0]):
        M = s_in * s_w[o].item() / s_mid
        f, e = math.frexp(M)                  # M = f * 2^e, 0.5 <= f < 1
        mm, s = int(round(f * 2**31)), 31 - e
        if mm == 2**31:
            mm //= 2; s -= 1
        assert 1 <= s <= 62, (M, s)
        m0.append(mm); sh.append(s)
    q = np.arange(-128, 128, dtype=np.float64) * s_mid
    y = q / (1 + np.exp(-q)) if act == "silu" else q
    lut = np.clip(np.round(y / s_out), -128, 127).astype(np.int8)
    return dict(s_in=s_in, s_mid=s_mid, s_out=s_out, wq=wq, bq=bq,
                m0=torch.tensor(m0, dtype=torch.int64), sh=torch.tensor(sh, dtype=torch.int64),
                lut=torch.from_numpy(lut.astype(np.int64)))


def int_conv(xq, qp, conv):
    """Bit-exact integer conv + requant + LUT. xq: int64 NCHW. Returns int8 values as int64."""
    acc = F.conv2d(xq.double(), qp["wq"].double(), None, conv.stride, conv.padding)
    acc = acc.round().to(torch.int64) + qp["bq"][None, :, None, None]
    m0 = qp["m0"][None, :, None, None]; sh = qp["sh"][None, :, None, None]
    mid = (acc * m0 + (torch.ones_like(sh) << (sh - 1))) >> sh
    mid = mid.clamp(-128, 127)
    return qp["lut"][mid + 128]


def install_emulation(layers, qparams):
    for name, mod, conv, act in layers:
        qp = qparams[name]
        def hk(m, inp, out, qp=qp, conv=conv):
            xq = (inp[0].double() / qp["s_in"]).round().clamp(-128, 127).to(torch.int64)
            return (int_conv(xq, qp, conv).double() * qp["s_out"]).to(out.dtype)
        mod.register_forward_hook(hk)


def build(n_calib=128, cache=os.path.join(HERE, "calib_stats.json")):
    yolo = YOLO(CKPT)
    net = yolo.model.eval().float(); net.fuse()
    layers = engine_layers(net)
    if cache and os.path.exists(cache):
        st = json.load(open(cache))
    else:
        st = calibrate(net, layers, n_calib)
        if cache:
            json.dump(st, open(cache, "w"), indent=1)
    qparams = {name: quantize_layer(conv, act, st[name]) for name, mod, conv, act in layers}
    return yolo, net, layers, qparams


# ----------------------------------------------------------------- export
def to_hwc_padded(xq_nchw, cinp):
    x = xq_nchw[0].permute(1, 2, 0).numpy().astype(np.int8)           # H W C
    if x.shape[2] < cinp:
        x = np.concatenate([x, np.zeros((*x.shape[:2], cinp - x.shape[2]), np.int8)], 2)
    return np.ascontiguousarray(x)


def pack_weights(wq, cinp, coutp):
    """[cout][cin][k][k] -> [coutp/16][k][k][cinp/16][16 o][16 i] int8."""
    cout, cin, k, _ = wq.shape
    w = np.zeros((coutp, cinp, k, k), np.int8); w[:cout, :cin] = wq.numpy()
    w = w.reshape(coutp // T, T, cinp // T, T, k, k)                   # ot o it i ky kx
    return np.ascontiguousarray(w.transpose(0, 4, 5, 2, 1, 3))          # ot ky kx it o i


def pack_params(qp, coutp):
    cout = qp["bq"].numel()
    pad = lambda t, v: np.concatenate([t.numpy(), np.full(coutp - cout, v, np.int64)])
    return (pad(qp["bq"], 0).astype(np.int32), pad(qp["m0"], 2**30).astype(np.int32),
            pad(qp["sh"], 31).astype(np.int32), qp["lut"].numpy().astype(np.int8))


def export(net, layers, qparams, outdir):
    os.makedirs(outdir, exist_ok=True)
    # record each engine layer's real input on one validation image
    captured = {}
    for name, mod, conv, act in layers:
        def hk(m, inp, out, name=name):
            captured.setdefault(name, inp[0].detach().clone())
        mod.register_forward_hook(hk)
    img = sorted(glob.glob(os.path.join(KAGGLE, "valid/images/*.jpg")))[0]
    with torch.no_grad():
        net(letterbox(img))

    table, wfile, pfile = [], open(os.path.join(outdir, "weights.bin"), "wb"), open(os.path.join(outdir, "params.bin"), "wb")
    for idx, (name, mod, conv, act) in enumerate(layers):
        qp = qparams[name]; x = captured[name]
        cout, cin, k, _ = conv.weight.shape
        cinp, coutp = pad16(cin), pad16(cout)
        H, W = x.shape[2:]; s, p = conv.stride[0], conv.padding[0]
        Ho, Wo = (H + 2 * p - k) // s + 1, (W + 2 * p - k) // s + 1
        wb = pack_weights(qp["wq"], cinp, coutp).tobytes()
        b, m0, sh, lut = pack_params(qp, coutp)
        pb = b.tobytes() + m0.tobytes() + sh.tobytes() + lut.tobytes()
        table.append(dict(idx=idx, name=name, cin=cin, cinp=cinp, cout=cout, coutp=coutp, k=k, stride=s, pad=p,
                          act=act, H=H, W=W, Ho=Ho, Wo=Wo, s_in=qp["s_in"], s_mid=qp["s_mid"], s_out=qp["s_out"],
                          w_offset=wfile.tell(), w_bytes=len(wb), p_offset=pfile.tell(), p_bytes=len(pb)))
        wfile.write(wb); pfile.write(pb)
    wfile.close(); pfile.close()
    json.dump(dict(tile=T, imgsz=640, layers=table), open(os.path.join(outdir, "layers.json"), "w"), indent=1)

    # test vectors: real weights, real activations (spatial crop to keep files small)
    picks = {}
    for L in table:
        key = (L["k"], L["stride"], L["act"], L["cin"] % T != 0, L["cout"] % T != 0)
        picks.setdefault(key, L)
    tvdir = os.path.join(outdir, "testvectors"); os.makedirs(tvdir, exist_ok=True)
    names = []
    for L in picks.values():
        name, mod, conv, act = layers[L["idx"]]; qp = qparams[name]
        x = captured[name]; crop = 40
        if x.shape[2] > crop:
            y0 = (x.shape[2] - crop) // 2; x0 = (x.shape[3] - crop) // 2
            x = x[:, :, y0:y0 + crop, x0:x0 + crop]
        xq = (x.double() / qp["s_in"]).round().clamp(-128, 127).to(torch.int64)
        yq = int_conv(xq, qp, conv)
        H, W = xq.shape[2:]; Ho, Wo = yq.shape[2:]
        d = os.path.join(tvdir, f"L{L['idx']:03d}"); os.makedirs(d, exist_ok=True)
        to_hwc_padded(xq, L["cinp"]).tofile(os.path.join(d, "in.bin"))
        to_hwc_padded(yq, L["coutp"]).tofile(os.path.join(d, "out_ref.bin"))
        pack_weights(qp["wq"], L["cinp"], L["coutp"]).tofile(os.path.join(d, "weights.bin"))
        b, m0, sh, lut = pack_params(qp, L["coutp"])
        b.tofile(os.path.join(d, "bias.bin")); m0.tofile(os.path.join(d, "m0.bin"))
        sh.tofile(os.path.join(d, "shift.bin")); lut.tofile(os.path.join(d, "lut.bin"))
        with open(os.path.join(d, "meta.txt"), "w") as f:
            f.write(f"{L['cinp']} {L['coutp']} {H} {W} {L['k']} {L['stride']} {L['pad']} {Ho} {Wo}\n")
            f.write(f"# {name} cin={L['cin']} cout={L['cout']} act={L['act']}\n")
        names.append(os.path.basename(d))
        print(f"  test vector {os.path.basename(d)}: {name} k={L['k']} s={L['stride']} act={L['act']} "
              f"cin={L['cin']}->{L['cinp']} cout={L['cout']}->{L['coutp']} in={H}x{W} out={Ho}x{Wo}")
    open(os.path.join(tvdir, "list.txt"), "w").write("\n".join(names) + "\n")
    print(f"exported {len(table)} engine layers, weights {sum(L['w_bytes'] for L in table)/1e6:.2f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "export"))
    a = ap.parse_args()
    yolo, net, layers, qparams = build()
    print(f"engine layers: {len(layers)}")
    if a.export:
        export(net, layers, qparams, a.out)
    if a.eval:
        install_emulation(layers, qparams)
        yolo.model = net
        data = os.path.join(HERE, "kaggle_val.yaml")
        open(data, "w").write(f"path: {os.path.abspath(KAGGLE)}\ntrain: train/images\nval: valid/images\nnc: 1\nnames: ['pothole']\n")
        r = yolo.val(data=data, imgsz=640, batch=8, device="cpu", workers=2, plots=False, verbose=False)
        print(f"BIT-EXACT INT8 on Kaggle valid: P={r.box.mp:.3f} R={r.box.mr:.3f} "
              f"mAP50={r.box.map50:.3f} mAP50-95={r.box.map:.3f}")
