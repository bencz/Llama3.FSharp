#!/usr/bin/env python3
"""Independent NumPy reference forward pass for Qwen3 GGUF checkpoints (F32, F16 or Q8_0 weights).

Written from the Hugging Face Qwen3 definition (rotate_half RoPE, per-head q/k RMSNorm, GQA,
SwiGLU), in float64, with a self-contained GGUF reader (F16 values; Q8_0 blocks: an f16 scale and
32 int8 values, dequantized exactly). It shares no code with the F# runtime and is used to produce the
golden logits and embeddings consumed by tests/NumericalParityTests.

usage: qwen3_reference.py MODEL.gguf OUTPUT.json TOKEN [TOKEN ...]
       qwen3_reference.py --embed MODEL.gguf OUTPUT.json INPUT.json

With --embed, INPUT.json holds {"entries": [{"text": ..., "tokens": [...]}, ...]} (an earlier
output serves) and OUTPUT.json gets each entry's embedding: the last token's final normalized
hidden state scaled to unit length (the last-token pooling of an embedding model such as
Qwen3-Embedding).
"""
import json
import struct
import sys

import numpy as np

GGUF_TYPES = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def read_gguf(path):
    with open(path, "rb") as f:
        data = f.read(64 << 20)  # header + metadata fit comfortably in 64 MiB
    pos = 0

    def take(fmt):
        nonlocal pos
        size = struct.calcsize(fmt)
        (value,) = struct.unpack_from(fmt, data, pos)
        pos += size
        return value

    def string():
        nonlocal pos
        n = take("<Q")
        s = data[pos:pos + n].decode("utf-8", errors="replace")
        pos += n
        return s

    def value(t):
        if t == 8:
            return string()
        if t == 9:
            et = take("<I")
            n = take("<Q")
            return [value(et) for _ in range(n)]
        return take(GGUF_TYPES[t])

    assert data[:4] == b"GGUF", "not a GGUF file"
    pos = 4
    take("<I")  # version
    n_tensors = take("<Q")
    n_kv = take("<Q")
    meta = {}
    for _ in range(n_kv):
        key = string()
        meta[key] = value(take("<I"))
    tensors = {}
    for _ in range(n_tensors):
        name = string()
        dims = [take("<Q") for _ in range(take("<I"))]
        dtype = take("<I")
        offset = take("<Q")
        tensors[name] = (dims, dtype, offset)
    align = meta.get("general.alignment", 32)
    base = (pos + align - 1) // align * align
    mm = np.memmap(path, dtype=np.uint8, mode="r")

    def tensor(name, index=None):
        """The tensor in float64 (shape: ggml dims reversed); with index, only that slice of the
        last dimension (one expert of a stacked expert tensor)."""
        dims, dtype, offset = tensors[name]
        if index is not None:
            per = int(np.prod(dims[:-1]))
            size = {0: 4 * per, 1: 2 * per, 8: 34 * (per // 32)}[dtype]
            dims, offset = dims[:-1], offset + index * size
        count = int(np.prod(dims))
        if dtype == 0:
            flat = np.asarray(mm[base + offset: base + offset + 4 * count].view(np.float32), dtype=np.float64)
        elif dtype == 1:
            flat = np.asarray(mm[base + offset: base + offset + 2 * count].view("<f2"), dtype=np.float64)
        elif dtype == 8:
            # Q8_0: blocks of 34 bytes, an f16 scale then 32 int8 values.
            blocks = count // 32
            raw = mm[base + offset: base + offset + 34 * blocks].reshape(blocks, 34)
            scales = raw[:, :2].copy().view("<f2").astype(np.float64)
            values = raw[:, 2:].copy().view(np.int8).astype(np.float64)
            flat = (values * scales).reshape(count)
        else:
            raise AssertionError(f"{name}: type {dtype} is not supported by the reference (F32, F16, Q8_0)")
        # ggml dims are fastest-first: a weight W(out, in) has dims [in, out].
        return flat.reshape(list(reversed(dims)))

    return meta, tensor


def rms_norm(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def rotate_half(x):
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def main():
    args = sys.argv[1:]
    embed = args[0] == "--embed"
    if embed:
        args = args[1:]
    model_path, out_path = args[0], args[1]
    meta, tensor = read_gguf(model_path)
    if embed:
        with open(args[2]) as f:
            entries = json.load(f)["entries"]
        out = []
        for e in entries:
            vector = forward(meta, tensor, [int(t) for t in e["tokens"]], embed=True)
            out.append({"text": e["text"], "tokens": e["tokens"], "embedding": [float(v) for v in vector]})
        with open(out_path, "w") as f:
            json.dump({"model": model_path.split("/")[-1], "generator": "tools/reference/qwen3_reference.py --embed", "entries": out}, f)
        print(f"wrote {out_path}: {len(out)} embeddings")
        return
    tokens = [int(t) for t in args[2:]]
    logits = forward(meta, tensor, tokens, embed=False)
    T = len(tokens)
    positions_out = []
    for t in range(T):
        top = np.argsort(-logits[t])[:10]
        positions_out.append({"top_ids": [int(i) for i in top], "top_logits": [float(logits[t, i]) for i in top]})
    with open(out_path, "w") as f:
        json.dump({"model": model_path.split("/")[-1], "tokens": tokens, "positions": positions_out}, f, indent=1)
    print(f"wrote {out_path}: {T} positions, argmax {[p['top_ids'][0] for p in positions_out]}")


def forward(meta, tensor, tokens, embed):
    """The logits per position, or with embed the last token's normalized hidden state at unit
    length."""
    arch = meta["general.architecture"]
    assert arch == "qwen3", arch
    n_layers = meta[f"{arch}.block_count"]
    n_heads = meta[f"{arch}.attention.head_count"]
    n_kv = meta[f"{arch}.attention.head_count_kv"]
    head_dim = meta[f"{arch}.attention.key_length"]
    eps = meta[f"{arch}.attention.layer_norm_rms_epsilon"]
    theta = meta[f"{arch}.rope.freq_base"]

    T = len(tokens)
    embedding = tensor("token_embd.weight")
    x = embedding[tokens]  # (T, dim)
    positions = np.arange(T, dtype=np.float64)
    inv_freq = 1.0 / theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
    angles = np.outer(positions, inv_freq)  # (T, hd/2)
    cos = np.concatenate([np.cos(angles), np.cos(angles)], axis=-1)[:, None, :]
    sin = np.concatenate([np.sin(angles), np.sin(angles)], axis=-1)[:, None, :]
    causal = np.triu(np.full((T, T), -np.inf), k=1)

    for layer in range(n_layers):
        p = f"blk.{layer}."
        h = rms_norm(x, tensor(p + "attn_norm.weight"), eps)
        q = (h @ tensor(p + "attn_q.weight").T).reshape(T, n_heads, head_dim)
        k = (h @ tensor(p + "attn_k.weight").T).reshape(T, n_kv, head_dim)
        v = (h @ tensor(p + "attn_v.weight").T).reshape(T, n_kv, head_dim)
        q = rms_norm(q, tensor(p + "attn_q_norm.weight"), eps)
        k = rms_norm(k, tensor(p + "attn_k_norm.weight"), eps)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        group = n_heads // n_kv
        out = np.empty((T, n_heads, head_dim))
        for hh in range(n_heads):
            kv = hh // group
            scores = q[:, hh, :] @ k[:, kv, :].T / np.sqrt(head_dim) + causal
            scores -= scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=-1, keepdims=True)
            out[:, hh, :] = probs @ v[:, kv, :]
        x = x + out.reshape(T, n_heads * head_dim) @ tensor(p + "attn_output.weight").T
        h = rms_norm(x, tensor(p + "ffn_norm.weight"), eps)
        gate = h @ tensor(p + "ffn_gate.weight").T
        up = h @ tensor(p + "ffn_up.weight").T
        x = x + ((gate / (1.0 + np.exp(-gate))) * up) @ tensor(p + "ffn_down.weight").T

    x = rms_norm(x, tensor("output_norm.weight"), eps)
    if embed:
        return x[-1] / np.linalg.norm(x[-1])
    try:
        classifier = tensor("output.weight")
    except KeyError:
        classifier = embedding
    return x @ classifier.T  # (T, vocab)


if __name__ == "__main__":
    main()
