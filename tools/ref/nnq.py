"""Reader for the .nnq v3 files `nomnom convert` writes (layout in src/format/nnq.h).

  f = Nnq("model.nnq")
  f.quant, f.config                  # header "quant" and "config"
  f.tensor("layers.0.attn.uq_fused") # torch tensor: bf16 and f32 as stored, nvfp4 and mxfp8 dequantized
  f.tensor("embed.weight", 5, 6)     # rows [5, 6) only
  f.expert(20, "w13", 7)             # expert 7 of layer 20, dequantized, [2I, D]

Dequantization follows docs/inkling2.md §5 in the order the reference uses (codes * scale, then * factor),
in float32 unless a dtype is given. NnqCheckpoint serves a .nnq to inkling_ref.InklingRef under the
checkpoint's original names, with dense quantized weights rounded to bf16 as HF would hold them unless
round_bf16 is off (the reference's --exact-dequant).
"""

import json

import numpy as np
import torch

E2M1 = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0))
P = "model.llm."


class Nnq:
    def __init__(self, path):
        self.map = np.memmap(path, np.uint8, "r")
        if bytes(self.map[:4]) != b"NNQ3":
            raise ValueError(f"{path}: not an .nnq v3 file")
        version = int(self.map[4:8].view("<u4")[0])
        hlen = int(self.map[8:16].view("<u8")[0])
        if version != 3:
            raise ValueError(f"{path}: version {version}, expected 3")
        self.header = json.loads(bytes(self.map[16:16 + hlen]))
        self.quant = self.header["quant"]
        self.config = self.header["config"]
        self.tensors = {t["name"]: t for t in self.header["tensors"]}
        self.experts = {x["layer"]: x for x in self.header["experts"]["layers"]}

    def _bytes(self, span, start=0, n=None):
        off, nbytes = span
        n = nbytes - start if n is None else n
        return torch.from_numpy(np.array(self.map[off + start:off + start + n]))

    def tensor(self, name, r0=None, r1=None, dtype=torch.float32):
        t = self.tensors[name]
        shape, fmt = list(t["shape"]), t["format"]
        r0 = 0 if r0 is None else r0
        r1 = shape[0] if r1 is None else r1
        row = int(np.prod(shape[1:]))
        shape[0] = r1 - r0
        data = t["parts"]["data"]
        if fmt in ("bf16", "f32"):
            es = 2 if fmt == "bf16" else 4
            b = self._bytes(data, r0 * row * es, (r1 - r0) * row * es)
            return b.view(torch.bfloat16 if fmt == "bf16" else torch.float32).reshape(shape)
        K = shape[1]
        if fmt == "nvfp4":
            codes = self._bytes(data, r0 * K // 2, (r1 - r0) * K // 2).reshape(r1 - r0, K // 2)
            scales = self._bytes(t["parts"]["scales"], r0 * K // 16, (r1 - r0) * K // 16).reshape(r1 - r0, K // 16)
            return nvfp4_dequant(codes, scales, torch.tensor(t["factor"], dtype=torch.float32), dtype)
        if fmt == "u2h":
            codes = self._bytes(data, r0 * K // 4, (r1 - r0) * K // 4).reshape(r1 - r0, K // 32, 2, 4)
            scales = self._bytes(t["parts"]["scales"], r0 * K // 16, (r1 - r0) * K // 16).reshape(r1 - r0, K // 16)
            return u2h_dequant(codes, scales, dtype)
        vals = self._bytes(data, r0 * K, (r1 - r0) * K).reshape(r1 - r0, K)
        scales = self._bytes(t["parts"]["scales"], r0 * K // 32, (r1 - r0) * K // 32).reshape(r1 - r0, K // 32)
        return mxfp8_dequant(vals, scales, dtype)

    def expert(self, layer, which, e, dtype=torch.float32):
        x = self.experts[layer]
        c = self.config
        D, I = c["hidden_size"], c["intermediate_size"]
        rows, K = (2 * I, D) if which == "w13" else (D, I)
        base = x["offset"] + e * x["stride"]
        codes_span, scales_span = x[f"{which}_codes"], x[f"{which}_scales"]
        codes = self._bytes((base + codes_span[0], codes_span[1])).reshape(rows, -1)
        scales = self._bytes((base + scales_span[0], scales_span[1])).reshape(rows, -1)
        if x["format"] == "mxfp8":
            return mxfp8_dequant(codes, scales, dtype)
        f = self.tensor(x["factors"])[0 if which == "w13" else 1, e]
        return nvfp4_dequant(codes, scales, f, dtype)


def nvfp4_dequant(codes, scales, f, dtype):
    c = codes.to(torch.int64)
    # docs §5.2: even element in the low nibble
    vals = E2M1[torch.stack([c & 15, c >> 4], -1)].reshape(c.shape[0], -1).to(dtype)
    vals = vals.view(*scales.shape, 16) * scales.view(torch.float8_e4m3fn).to(dtype)[..., None]
    return (vals * f.to(dtype)).reshape(c.shape[0], -1)


def u2h_dequant(codes, scales, dtype):
    """u2h rows [N, K]: chunk c is two little-endian u32 words. In word k, bits 2j and
    16+2j are elements 16k+2j and 16k+2j+1; codes are +-1.5, +-0.5 as 0..3, scaled by
    one e4m3 byte per 16 elements."""
    w = codes.view(torch.uint32).to(torch.int64)  # [N, K/32, 2]
    bits = torch.arange(16, dtype=torch.int64)
    pos = 2 * (bits // 2) + 16 * (bits % 2)
    level = torch.tensor((-1.5, -0.5, 0.5, 1.5))
    vals = []
    for k in range(2):
        c = (w[:, :, k, None] >> pos) & 3
        vals.append(level[c])
    v = torch.stack(vals, dim=2).reshape(codes.shape[0], -1, 16)
    return (v.to(dtype) * scales.view(torch.float8_e4m3fn).to(dtype)[:, :, None]).reshape(codes.shape[0], -1)


def mxfp8_dequant(vals, scales, dtype):
    v = vals.view(torch.float8_e4m3fn).to(dtype).view(*scales.shape, 32)
    return (v * torch.exp2(scales.to(dtype) - 127)[..., None]).reshape(vals.shape[0], -1)


class NnqCheckpoint:
    """The tensors inkling_ref reads, under their checkpoint names, from a converted .nnq."""

    UQ = ("wq_du", "gate_attn", "wr_du", "attn_sink_proj")

    def __init__(self, path, round_bf16=True):
        self.f = Nnq(path)
        self.round = round_bf16
        self.cache = {}
        c = self.f.config
        H, d, R = c["num_attention_heads"], c["head_dim"], c["d_rel"]
        self.uq_rows = dict(zip(self.UQ, np.cumsum([0, H * d, H * d, H * R, H]).tolist()))
        self.uq_end = dict(zip(self.UQ, np.cumsum([H * d, H * d, H * R, H]).tolist()))

    def config(self):
        c = dict(self.f.config)
        c["loop_config"] = {"core_start": c["loop_core_start"], "core_end": c["loop_core_end"],
                            "num_passes": c["loop_num_passes"], "gate_rank": c["loop_gate_rank"]}
        return c

    def _where(self, name):
        """(nnq tensor, first row, end row) holding checkpoint tensor `name`."""
        n = name[len(P):]
        if n in self.f.tensors:
            return n, None, None
        parts = n.split(".")
        if len(parts) == 5 and parts[2] == "attn" and parts[3] in self.UQ:
            return f"layers.{parts[1]}.attn.uq_fused", self.uq_rows[parts[3]], self.uq_end[parts[3]]
        raise KeyError(name)

    def __contains__(self, name):
        try:
            self._where(name)
            return True
        except KeyError:
            return False

    def _load(self, n, r0, r1):
        t = self.f.tensor(n, r0, r1)
        # HF would hold a dequantized weight in the bf16 model dtype (docs §5.1)
        quantized = self.f.tensors[n]["format"] in ("nvfp4", "mxfp8")
        return t.to(torch.bfloat16) if quantized and self.round else t

    def get(self, name):
        t = self.cache.get(name)
        if t is None:
            t = self.cache[name] = self._load(*self._where(name))
        return t

    def slice(self, name, idx):
        n, r0, _ = self._where(name)
        r0 = r0 or 0
        if isinstance(idx, slice):
            return self._load(n, r0 + idx.start, r0 + idx.stop)
        return self._load(n, r0 + idx, r0 + idx + 1)[0]

    def experts(self, l, which, ids, dtype):
        return torch.stack([self.f.expert(l, which, e, dtype) for e in ids])
