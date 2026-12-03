#!/usr/bin/env python3
"""Reference decodings of the group formats (Q2_K, Q3_K, Q5_K, IQ4_NL, IQ4_XS, IQ2_XXS, IQ2_XS,
IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M, Q4_1, Q5_1) and of Q5_0 (converted to Q8_0 at load) by
llama.cpp's gguf-py (its NumPy dequantizers), an oracle independent of the F# decoders.

For each format, the first tensor of that type in the first model file holding one is taken, and
its first and last rows are dequantized to float32. The output records, per format, the file
(relative to the models directory), the tensor, its row length, the rows, the SHA-256 of the rows'
float32 values (little-endian, first row then last) and their sum in float64.

usage: group_formats_reference.py LLAMA_CPP_DIR MODELS_DIR OUTPUT.json
"""
import hashlib
import json
import os
import sys

import numpy as np

FORMATS = ["Q2_K", "Q3_K", "Q5_K", "IQ4_NL", "IQ4_XS", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS",
           "IQ3_S", "IQ1_S", "IQ1_M", "Q4_1", "Q5_1", "Q5_0"]

# Qwen3-0.6B quantizations (unsloth's and llama-quantize's), searched in this order.
FILES = ["matrix/Qwen3-0.6B-Q2_K.gguf", "matrix/Qwen3-0.6B-Q3_K_M.gguf",
         "matrix/Qwen3-0.6B-Q5_K_M.gguf", "matrix/Qwen3-0.6B-IQ4_NL.gguf",
         "matrix/Qwen3-0.6B-IQ4_XS.gguf", "matrix/Qwen3-0.6B-UD-IQ1_S.gguf",
         "matrix/Qwen3-0.6B-UD-IQ2_XXS.gguf", "matrix2/Qwen3-0.6B-IQ2_XS.gguf",
         "matrix2/Qwen3-0.6B-IQ2_M.gguf", "matrix2/Qwen3-0.6B-IQ3_XXS.gguf",
         "matrix2/Qwen3-0.6B-IQ3_S.gguf", "matrix2/Qwen3-0.6B-IQ1_M.gguf",
         "matrix/Qwen3-0.6B-Q4_1.gguf", "matrix2/Qwen3-0.6B-Q5_1.gguf", "matrix2/Qwen3-0.6B-Q5_0.gguf"]


def main():
    llama_cpp, models, output = sys.argv[1:4]
    sys.path.insert(0, os.path.join(llama_cpp, "gguf-py"))
    from gguf import GGUFReader
    from gguf.quants import dequantize

    entries = []
    for fmt in FORMATS:
        found = None
        for rel in FILES:
            path = os.path.join(models, rel)
            if not os.path.exists(path):
                continue
            for t in GGUFReader(path).tensors:
                if t.tensor_type.name == fmt:
                    found = (rel, t)
                    break
            if found:
                break
        if not found:
            sys.exit("no tensor of type %s in %s" % (fmt, models))
        rel, t = found
        values = dequantize(t.data, t.tensor_type).astype(np.float32)
        columns = int(t.shape[0])
        values = values.reshape(-1, columns)
        rows = [0, values.shape[0] - 1]
        picked = np.ascontiguousarray(values[rows]).astype("<f4")
        entries.append({"format": fmt, "file": rel, "tensor": t.name, "columns": columns,
                        "rows": rows, "sha256": hashlib.sha256(picked.tobytes()).hexdigest(),
                        "sum": float(picked.astype(np.float64).sum())})
    with open(output, "w") as f:
        json.dump({"entries": entries}, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
