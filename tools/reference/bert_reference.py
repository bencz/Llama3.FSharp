#!/usr/bin/env python3
"""Independent NumPy reference forward pass for bidirectional encoders in GGUF (architecture
"bert": BERT and XLM-RoBERTa conversions such as bge-m3).

Written from the Hugging Face BERT definition, in float64: token, absolute position and first
token-type embeddings, LayerNorm; per layer attention over every token (no mask), LayerNorm of the
attention output plus the layer input, an exact-erf GELU feed-forward, LayerNorm of its output
plus its input; CLS pooling (the first token) scaled to unit length. The GGUF reader is
qwen3_reference's. It shares no code with the F# runtime.

usage: bert_reference.py MODEL.gguf OUTPUT.json INPUT.json

INPUT.json holds {"entries": [{"text": ..., "tokens": [...]}, ...]} with the tokens to embed (CLS
and SEP included); OUTPUT.json gets each entry's embedding.
"""
import json
import math
import sys

import numpy as np

from qwen3_reference import read_gguf


def layer_norm(x, w, b, eps):
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


_erf = np.vectorize(math.erf)


def gelu(x):
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def forward(meta, tensor, tokens):
    n_layers = meta["bert.block_count"]
    n_heads = meta["bert.attention.head_count"]
    eps = meta["bert.attention.layer_norm_epsilon"]
    T = len(tokens)
    x = tensor("token_embd.weight")[tokens] + tensor("position_embd.weight")[:T]
    try:
        # One type (sentence A): a model with a single type stores the table as one vector.
        types = tensor("token_types.weight")
        x = x + types.reshape(-1, x.shape[1])[0]
    except KeyError:
        pass
    x = layer_norm(x, tensor("token_embd_norm.weight"), tensor("token_embd_norm.bias"), eps)
    dim = x.shape[1]
    hd = dim // n_heads
    for layer in range(n_layers):
        p = f"blk.{layer}."
        q = (x @ tensor(p + "attn_q.weight").T + tensor(p + "attn_q.bias")).reshape(T, n_heads, hd)
        k = (x @ tensor(p + "attn_k.weight").T + tensor(p + "attn_k.bias")).reshape(T, n_heads, hd)
        v = (x @ tensor(p + "attn_v.weight").T + tensor(p + "attn_v.bias")).reshape(T, n_heads, hd)
        out = np.empty((T, n_heads, hd))
        for h in range(n_heads):
            scores = q[:, h, :] @ k[:, h, :].T / math.sqrt(hd)
            scores -= scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=-1, keepdims=True)
            out[:, h, :] = probs @ v[:, h, :]
        attn = out.reshape(T, dim) @ tensor(p + "attn_output.weight").T + tensor(p + "attn_output.bias")
        x = layer_norm(attn + x, tensor(p + "attn_output_norm.weight"), tensor(p + "attn_output_norm.bias"), eps)
        hidden = gelu(x @ tensor(p + "ffn_up.weight").T + tensor(p + "ffn_up.bias"))
        ffn = hidden @ tensor(p + "ffn_down.weight").T + tensor(p + "ffn_down.bias")
        x = layer_norm(ffn + x, tensor(p + "layer_output_norm.weight"), tensor(p + "layer_output_norm.bias"), eps)
    cls = x[0]
    return cls / np.linalg.norm(cls)


def main():
    model_path, out_path, in_path = sys.argv[1], sys.argv[2], sys.argv[3]
    meta, tensor = read_gguf(model_path)
    assert meta["general.architecture"] == "bert", meta["general.architecture"]
    with open(in_path) as f:
        entries = json.load(f)["entries"]
    out = []
    for e in entries:
        vector = forward(meta, tensor, [int(t) for t in e["tokens"]])
        out.append({"text": e["text"], "tokens": e["tokens"], "embedding": [float(v) for v in vector]})
    with open(out_path, "w") as f:
        json.dump({"model": model_path.split("/")[-1], "generator": "tools/reference/bert_reference.py", "entries": out}, f)
    print(f"wrote {out_path}: {len(out)} embeddings")


if __name__ == "__main__":
    main()
