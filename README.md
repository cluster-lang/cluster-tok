# `cluster-tok` — Ultra-Fast Pure-Cluster BPE AI Tokenizer

`cluster-tok` is a **75 KB** zero-dependency native BPE tokenizer written in pure **Cluster** (`cl`), engineered for maximum throughput in AI/LLM pipelines and RAG token-budgeting:

- **64-bit Packed-Pair Open-Addressed Hash Table**: Packs `(left_id << 32) | right_id` into a single 64-bit integer key for `O(1)` BPE merge lookups with zero heap/string allocations in the inner loop.
- **4096-Slot Word/Piece Cache**: Caches repeated words & code tokens by FNV-1a byte hash (~**96 MB/s** end-to-end throughput including process startup!).
- **Multiple Vocab Formats + Built-in Trainer**:
  - Zero-setup built-in English/Code Byte-BPE vocabulary.
  - Loads OpenAI **`.tiktoken`** base64 rank files (`cl100k_base` format).
  - Trains custom BPE vocabularies from any corpus (`train`) and saves compact binary **`.ctok`** files.
- **CLI Commands**: `encode`, `decode`, `count`, `train`, `bench` with `--json` output.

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
