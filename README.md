# `cluster-tok` — Ultra-Fast Pure-Cluster BPE AI Tokenizer

> **Status:** This project is under active development — new features will be continuously added over time, and it is **ready for testing and real-world use**.

`cluster-tok` v2.0.0 is a **96 KB** zero-dependency native BPE tokenizer written in pure **Cluster** (`cl`), engineered for maximum throughput in AI/LLM training and RAG pipelines:

- **64-bit Packed-Pair Open-Addressed Hash Table + 4096-Slot Piece Cache**: `O(1)` BPE merge lookups with zero string allocations (~**96 MB/s** end-to-end throughput).
- **Special Atomic Control Tokens**: Supports `<|endoftext|>`, `<|im_start|>`, `<|im_end|>`, and HuggingFace `added_tokens` atomically without splitting.
- **Universal Vocab Support**: Built-in Byte-BPE, OpenAI **`.tiktoken`**, HuggingFace **`tokenizer.json`**, and binary **`.ctok`** (plus built-in `train` corpus trainer).
- **LLM Training Dataset Export (`--out-bin`)**: Writes packed `uint32` little-endian token IDs directly for `nanoGPT`, `llm.c`, or PyTorch `np.memmap` training pipelines.

---

## Quick Usage

```bash
# Encode & decode with built-in BPE
cluster-tok encode "hello world! fn main() -> int"
cluster-tok encode --json "hello world"

# Train a custom BPE vocabulary from your dataset -> model.ctok
cluster-tok train corpus.txt --vocab-size 4096 -o model.ctok

# Encode or count tokens using a .ctok or .tiktoken vocab
cluster-tok count --vocab model.ctok prompt.txt

# Pre-tokenize a training corpus into packed uint32 binary IDs for LLM training
cluster-tok encode --vocab tokenizer.json --file dataset.txt --out-bin train.bin

# Benchmark encoding throughput (MB/s & tok/s)
cluster-tok bench --vocab model.ctok --runs 20 corpus.txt
```

---

## Building & Testing

```bash
# Build native Linux binary
cl build --llvm -O2 src/main.cl -o bin/cluster-tok

# Run full test suite (14 assertions)
bash tests/run_all.sh
```

Cross-platform artifacts:
- Linux (`x86_64`): `bin/cluster-tok` (`75 KB`)
- Windows (`x86_64`): `bin/cluster-tok.exe` (`131 KB`)
- macOS (`arm64`): `dist/darwin-arm64/cluster-tok.o` (`100 KB`)

---

## License

Non-Commercial License — Copyright (c) 2026 `zk-mohammad` (`zk-mohammad@proton.me`). See [LICENSE](LICENSE).
