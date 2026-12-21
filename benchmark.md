# `cluster-tok` Benchmark & Feature Comparison

Measured on Linux (`x86_64`) comparing `cluster-tok v2.0.0` (`bin/cluster-tok`, **96 KB** native LLVM `-O2` binary, zero dependencies) against Python 3, `tiktoken` (Rust/Python), HuggingFace `tokenizers`, and `sentencepiece`.

---

## 1. Cold-Start / Wake-Up Overhead + Combined Total Time

| Workload | Tool | Wake-Up (min / avg) | Task Time (avg) | **Combined Total (Wake-Up + Task)** | Binary / Runtime Size |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Cold Start (`--version` / `pass`)** | **`cluster-tok` (Cluster)** | **0.29 ms / 0.36 ms** | — | **0.36 ms** | **75 KB (0 deps)** |
| Cold Start | `python3` | 7.12 ms / 8.08 ms | — | 8.08 ms | ~50+ MB runtime |
| **50 KB Text BPE Encode** | **`cluster-tok count`** | 0.36 ms | 0.88 ms | **1.24 ms** | **75 KB** |
| 50 KB Text Split Only (no BPE merges) | `python3` | 8.08 ms | 0.85 ms | 8.93 ms *(no BPE)* | Python 3 |
| **~888 KB (12k lines) Full BPE Encode** | **`cluster-tok count`** | 0.36 ms | 8.85 ms | **9.21 ms** (~96 MB/s) | **75 KB (0 deps)** |

> **Summary:** `cluster-tok` wakes up **~22.4× faster** than Python 3 (`0.36 ms` vs `8.08 ms`) and encodes ~888 KB end-to-end (including process startup, `.ctok` vocab load, pre-tokenization, and BPE) in **9.21 ms** (~96 MB/s) in a **75 KB** binary.

---

## 2. Direct Feature Comparison

| Feature | `cluster-tok` | `tiktoken` (OpenAI) | HuggingFace `tokenizers` | `sentencepiece` (C++) |
| :--- | :---: | :---: | :---: | :---: |
| **64-bit Packed-Pair Open-Addressed BPE** | ✅ | ✅ | ✅ | ⚠️ (Unigram/BPE) |
| **4096-Slot Piece Cache** | ✅ | ✅ | ✅ | ❌ |
| **Reads `.tiktoken` Base64 Vocabs** | ✅ | ✅ | ❌ | ❌ |
| **Reads HuggingFace `tokenizer.json`** | ✅ | ❌ | ✅ | ❌ |
| **Special Control Tokens (`<|endoftext|>`, `<|im_start|>`)** | ✅ | ✅ | ✅ | ✅ |
| **Packed `uint32` Training Binary Export (`--out-bin`)** | ✅ | ❌ | ❌ | ❌ |
| **Built-in BPE Trainer (`train` -> `.ctok`)** | ✅ | ❌ | ✅ | ✅ |
| **Zero-Setup Built-in Byte-BPE Vocab** | ✅ | ❌ | ❌ | ❌ |
| **CLI `encode` / `decode` / `count` / `bench` / `--json`** | ✅ | ❌ (Python API only) | ❌ (Python/Rust lib) | ⚠️ |
| **Single Zero-Dependency Tiny Binary** | ✅ (**96 KB**) | ❌ (~15+ MB wheel + Python) | ❌ (~30+ MB wheel + Python) | ❌ (~10+ MB) |
