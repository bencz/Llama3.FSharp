#!/usr/bin/env python3
"""Independent NumPy reference forward pass for Inkling 2 GGUF checkpoints (architectures
"inkling2" and "inkling2_loop"; F32, F16 or Q8_0 weights).

Written from the model's definition as llama.cpp's inkling2 graph builds it, in float64: the
embedding RMS-normalized; per layer the attention inputs mixed over the depth (attention of learned
queries over the RMS-normalized outputs of earlier blocks and the current stream), Q/K/V from
separate inputs on full-attention layers, causal short convolutions on K, V and the outputs (with
input-dependent taps on K and V of full-attention layers), L2 clipping of Q, K and the relative
queries, value RMS norm, a learned relative-position bias by distance (no RoPE) with log-scaled
positions on full-attention layers, a sliding window on the other layers, a per-query sink, a
sigmoid output gate; residual streams restarted at every block; a sigmoid-routed mixture of
experts with a selection bias, normalized and scaled weights and the SiTU activation; the loop
variant's core layers run several passes, later ones steered by messages mixed from the previous
pass; the output mixed over the depth, normalized, projected and soft-capped. Each layer visit has
its own convolution history (zero at the start of the sequence). The GGUF reader is
qwen3_reference's. It shares no code with the F# runtime.

usage: inkling2_reference.py [--all] MODEL.gguf OUTPUT.json TOKEN [TOKEN ...]

With --all, OUTPUT.json holds every logit of every position (small vocabularies: synthetic test
models) instead of the top ten.
"""
import hashlib
import json
import sys

import numpy as np

from qwen3_reference import read_gguf


def rms0(x, eps=1e-6):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def clip(x, threshold):
    """Each last-axis row scaled down to an L2 norm of at most threshold."""
    norm = np.sqrt(np.sum(x * x, axis=-1, keepdims=True))
    return x * threshold / np.maximum(norm, threshold)


def mix(blocks, cur, queries):
    """Attention of each query (rows of queries) over the normalized blocks and current stream:
    one (T, E) output per query."""
    states = np.stack([rms0(b) for b in blocks] + [rms0(cur)], axis=0)  # (S, T, E)
    dim = cur.shape[-1]
    out = []
    for q in queries:
        scores = np.einsum("ste,e->st", states, q) / np.sqrt(dim)
        scores -= scores.max(axis=0, keepdims=True)
        w = np.exp(scores)
        w /= w.sum(axis=0, keepdims=True)
        out.append(np.einsum("st,ste->te", w, states))
    return out


def convolve(u, weight, taps, heads, ncv):
    """Causal short convolution with a residual: weight (C, ncv), the last tap on the current
    token; taps (T, heads, ncv) add input-dependent taps per head (lag 0 = current token)."""
    T, C = u.shape
    x = np.concatenate([np.zeros((ncv - 1, C)), u], axis=0)
    out = np.zeros((T, C))
    for k in range(ncv):
        out += x[k:k + T] * weight[:, k][None, :]
    if taps is not None:
        per = C // heads
        for lag in range(ncv):
            shifted = x[ncv - 1 - lag:ncv - 1 - lag + T]  # u(t - lag)
            out += shifted * np.repeat(taps[:, :, lag], per, axis=1)
    return (u + out) / np.sqrt((2 if taps is not None else 1) * ncv + 1)


def main():
    args = sys.argv[1:]
    every = args[0] == "--all"
    if every:
        args = args[1:]
    model_path, out_path = args[0], args[1]
    tokens = [int(t) for t in args[2:]]
    meta, tensor = read_gguf(model_path)
    logits = forward(meta, tensor, tokens)
    if every:
        with open(model_path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        with open(out_path, "w") as f:
            json.dump({"model": model_path.split("/")[-1], "sha256": digest, "generator": "tools/reference/inkling2_reference.py --all",
                       "tokens": tokens, "logits": [[float(v) for v in row] for row in logits]}, f)
        print(f"wrote {out_path}: {len(tokens)} positions of {logits.shape[1]} logits")
        return
    positions_out = []
    for t in range(len(tokens)):
        top = np.argsort(-logits[t])[:10]
        positions_out.append({"top_ids": [int(i) for i in top], "top_logits": [float(logits[t, i]) for i in top]})
    with open(out_path, "w") as f:
        json.dump({"model": model_path.split("/")[-1], "tokens": tokens, "positions": positions_out}, f, indent=1)
    print(f"wrote {out_path}: {len(tokens)} positions, argmax {[p['top_ids'][0] for p in positions_out]}")


def forward(meta, tensor, tokens):
    arch = meta["general.architecture"]
    assert arch in ("inkling2", "inkling2_loop"), arch
    rows_cache = {}

    def key(name, default=None):
        value = meta.get(f"{arch}.{name}", default)
        assert value is not None, name
        return value

    def per_layer(name, layer):
        value = key(name)
        return value[layer] if isinstance(value, list) else value

    n_phys = key("block_count")
    dim = key("embedding_length")
    head_dim = key("attention.key_length")
    eps = key("attention.layer_norm_rms_epsilon")
    n_rel = key("attention.relative_length")
    rel_extent = key("attention.relative_extent")
    qk_clip = key("attention.qk_clip")
    rel_clip = key("attention.relative_clip")
    floor = key("attention.log_scale_floor")
    alpha = key("attention.log_scale_alpha")
    window = key("attention.sliding_window")
    pattern = key("attention.sliding_window_pattern")
    ncv = key("shortconv.l_cache")
    block = key("attn_res.block_size")
    softcap = key("final_logit_softcapping", 0.0)
    beta = key("activation.situ_beta")
    linear_beta = key("activation.situ_linear_beta")
    w_scale = key("expert_weights_scale", 0.0)
    n_used = per_layer("expert_used_count", 0)
    unpadded = key("vocab_size_unpadded")
    looped = arch == "inkling2_loop"
    if looped:
        # loop.varying only lowers the minimum number of passes: loop.count passes run.
        start, end, passes = key("loop.start"), key("loop.end"), key("loop.count")

    T = len(tokens)
    positions = np.arange(T, dtype=np.float64)
    tau = (1.0 + alpha * np.log(np.maximum(1.0, (positions + 1.0) / floor)))[:, None, None]
    dist = positions[:, None] - positions[None, :]  # query minus key

    embedding = tensor("token_embd.weight")
    x = embedding[tokens]
    del embedding
    x = rms0(x, eps) * tensor("token_embd_norm.weight")

    def control(cur, message, prefix, kind):
        g = np.concatenate([rms0(cur), rms0(message)], axis=-1) @ tensor(f"{prefix}loop_{kind}_ctrl_down.weight").T
        gain = np.tanh(g @ tensor(f"{prefix}loop_{kind}_ctrl_gain.weight").T)
        forget = np.tanh(g @ tensor(f"{prefix}loop_{kind}_ctrl_forget.weight").T)
        return cur - forget * cur + gain * message

    def layer(ip, cur, blocks, messages):
        p = f"blk.{ip}."
        swa = bool(pattern[ip])
        heads = per_layer("attention.head_count", ip)
        kv_heads = per_layer("attention.head_count_kv", ip)
        inp_sa = cur
        inputs = [cur, cur, cur]
        if ip > 0:
            mixed = mix(blocks, cur, tensor(p + "attn_res_query.weight").reshape(-1, dim))
            inputs = [mixed[0 if swa else j] for j in range(3)]
        if messages is not None:
            inputs = [control(inputs[j], messages[j], p, ("q", "k", "v")[j]) for j in range(3)]
        if swa:
            w = tensor(p + "attn_norm.weight")
            inputs = [rms0(i, eps) * w for i in inputs]
        else:
            inputs = [rms0(inputs[j], eps) * tensor(p + f"attn_{'qkv'[j]}_inp_norm.weight") for j in range(3)]
        q = (inputs[0] @ tensor(p + "attn_q.weight").T).reshape(T, heads, head_dim)
        k_taps = None if swa else (inputs[1] @ tensor(p + "attn_k_conv_proj.weight").T).reshape(T, kv_heads, ncv)
        v_taps = None if swa else (inputs[2] @ tensor(p + "attn_v_conv_proj.weight").T).reshape(T, kv_heads, ncv)
        k = convolve(inputs[1] @ tensor(p + "attn_k.weight").T, tensor(p + "attn_k_conv.weight"), k_taps, kv_heads, ncv)
        v = convolve(inputs[2] @ tensor(p + "attn_v.weight").T, tensor(p + "attn_v_conv.weight"), v_taps, kv_heads, ncv)
        r = (inputs[0] @ tensor(p + "attn_rel.weight").T).reshape(T, heads, n_rel)
        q = clip(q * tensor(p + "attn_q_clip.weight")[None], qk_clip)
        k = clip(k.reshape(T, kv_heads, head_dim), qk_clip)
        v = rms0(v.reshape(T, kv_heads, head_dim), eps)
        r = clip(r * tensor(p + "attn_rel_clip.weight")[None], rel_clip)
        if not swa:
            q = q * tau
            r = r * tau
        sink = inputs[0] @ tensor(p + "attn_sink_proj.weight").T  # (T, heads)
        bias = tensor(p + "attn_rel_bias.weight")  # (extent, n_rel)
        extent = bias.shape[0]
        table = np.einsum("dr,thr->thd", bias, r)  # (T, heads, extent)
        table = np.concatenate([table, np.zeros((T, heads, 1))], axis=-1)
        index = np.where((dist >= 0) & (dist < extent), dist, extent).astype(np.int64)  # (T, T)
        visible = dist >= 0
        if swa:
            visible &= dist < window
        group = heads // kv_heads
        out = np.zeros((T, heads, head_dim))
        for h in range(heads):
            kvh = h // group
            scores = q[:, h, :] @ k[:, kvh, :].T / np.sqrt(head_dim)
            scores += np.take_along_axis(table[:, h, :], index, axis=1) - sink[:, h][:, None]
            scores = np.where(visible, scores, -np.inf)
            top = np.maximum(scores.max(axis=1, keepdims=True), 0.0)
            e = np.exp(scores - top)
            # The zero sink logit joins the denominator.
            probs = e / (np.exp(-top) + e.sum(axis=1, keepdims=True))
            out[:, h, :] = probs @ v[:, kvh, :]
        out = out.reshape(T, heads * head_dim) * sigmoid(inputs[0] @ tensor(p + "attn_gate.weight").T)
        a = convolve(out @ tensor(p + "attn_output.weight").T, tensor(p + "attn_post_conv.weight"), None, 1, ncv)
        if ip % block == 0:
            blocks.append(inp_sa)
            cur = a
        else:
            cur = inp_sa + a
        ffn_inp = cur
        f = mix(blocks, cur, tensor(p + "ffn_res_query.weight").reshape(-1, dim))[0]
        if messages is not None:
            f = control(f, messages[3], p, "ffn")
        f = rms0(f, eps) * tensor(p + "ffn_norm.weight")
        probs = sigmoid(f @ tensor(p + "ffn_gate_inp.weight").T)  # (T, experts)
        try:
            selection = probs + tensor(p + "exp_probs_b.bias")[None]
        except KeyError:
            selection = probs
        y = np.zeros((T, dim))
        for t in range(T):
            chosen = np.argsort(-selection[t], kind="stable")[:n_used]
            weights = probs[t, chosen] / (probs[t, chosen].sum() + 1e-20)
            if w_scale not in (0.0, 1.0):
                weights = weights * w_scale
            for e, w in zip(chosen, weights):
                gate_up = tensor(p + "ffn_gate_up_exps.weight", int(e)) @ f[t]
                n_ff = gate_up.shape[0] // 2
                g, u = gate_up[:n_ff], gate_up[n_ff:]
                act = beta * np.tanh(g / beta) * sigmoid(g)
                if linear_beta > 0:
                    u = linear_beta * np.tanh(u / linear_beta)
                y[t] += w * (tensor(p + "ffn_down_exps.weight", int(e)) @ (act * u))
        y = convolve(y, tensor(p + "ffn_post_conv.weight"), None, 1, ncv)
        return ffn_inp + y

    blocks = []
    cur = x
    if not looped:
        for ip in range(n_phys):
            cur = layer(ip, cur, blocks, None)
    else:
        for ip in range(start):
            cur = layer(ip, cur, blocks, None)
        prelude, prelude_blocks = cur, list(blocks)
        for pass_ in range(passes):
            bank, bank_out = None, None
            if pass_ > 0:
                bank, bank_out = blocks[len(prelude_blocks) + 1:], cur
                cur, blocks = prelude, list(prelude_blocks)
            for ip in range(start, end):
                messages = None
                if pass_ > 0:
                    messages = mix(bank, bank_out, tensor(f"blk.{ip}.loop_msg_query.weight").reshape(-1, dim))
                cur = layer(ip, cur, blocks, messages)
        for ip in range(end, n_phys):
            cur = layer(ip, cur, blocks, None)
    x = mix(blocks, cur, tensor("output_res_query.weight").reshape(-1, dim))[0]
    x = rms0(x, eps) * tensor("output_norm.weight")
    logits = np.empty((T, unpadded))
    chunk = 16384
    for lo in range(0, unpadded, chunk):
        hi = min(unpadded, lo + chunk)
        rows = tensor_rows("output.weight", lo, hi, tensor, rows_cache)
        logits[:, lo:hi] = x @ rows.T
    if softcap:
        logits = softcap * np.tanh(logits / softcap)
    return logits


def tensor_rows(name, lo, hi, tensor, cache):
    """Rows [lo, hi) of a 2-D weight, dequantized once into the caller's cache (one per model)."""
    if name not in cache:
        cache[name] = tensor(name)
    return cache[name][lo:hi]


if __name__ == "__main__":
    main()
