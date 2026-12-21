#!/usr/bin/env bash
set -u

BIN="./bin/cluster-tok"
TMP="tests/tmp_out"
rm -rf "$TMP"
mkdir -p "$TMP"

pass=0
fail=0

assert_eq() {
    local desc="$1" got="$2" exp="$3"
    if [ "$got" = "$exp" ]; then
        echo "  [PASS] $desc"
        pass=$((pass + 1))
    else
        echo "  [FAIL] $desc: expected '$exp', got '$got'"
        fail=$((fail + 1))
    fi
}

assert_contains() {
    local desc="$1" hay="$2" needle="$3"
    if echo "$hay" | grep -qF -- "$needle"; then
        echo "  [PASS] $desc"
        pass=$((pass + 1))
    else
        echo "  [FAIL] $desc: missing '$needle'"
        fail=$((fail + 1))
    fi
}

echo "=== 1. CLI Version & Help ==="
v_out=$($BIN --version)
assert_contains "version output" "$v_out" "cluster-tok v2.0.0"
$BIN --help >/dev/null
assert_eq "help exit 0" "$?" "0"

echo "=== 2. Built-in BPE Encode / Decode Lossless Roundtrip ==="
sample="hello world! Cluster is fast and clean: fn main() -> int { return 0 }"
ids=$($BIN encode "$sample")
assert_eq "encode exit 0" "$?" "0"
dec=$($BIN decode "$ids")
assert_eq "lossless decode" "$dec" "$sample"

j_enc=$($BIN encode --json "the quick brown fox")
assert_contains "json tokens" "$j_enc" "\"tokens\":["
assert_contains "json count" "$j_enc" "\"count\":"

echo "=== 3. BPE Trainer + .ctok Binary Save/Load ==="
python3 -c 'print("the cluster language builds fast native binary tools for ai models and workflows. " * 60)' > "$TMP/corpus.txt"
tr_out=$($BIN train "$TMP/corpus.txt" --vocab-size 320 -o "$TMP/custom.ctok")
assert_eq "train exit 0" "$?" "0"
assert_contains "trained tokens" "$tr_out" "Trained BPE vocab"
assert_eq "ctok file created" "$(test -s "$TMP/custom.ctok" && echo yes || echo no)" "yes"

ids2=$($BIN encode --vocab "$TMP/custom.ctok" "the cluster language builds fast native binary tools")
dec2=$($BIN decode --vocab "$TMP/custom.ctok" "$ids2")
assert_eq "custom ctok roundtrip" "$dec2" "the cluster language builds fast native binary tools"

echo "=== 4. .tiktoken Base64 Format Loader ==="
python3 - <<'PY'
import base64
lines = []
for b in range(256):
    lines.append(f"{base64.b64encode(bytes([b])).decode()} {b}")
for idx, tok in enumerate([b"he", b"ll", b"lo", b"hello", b" wo", b"rld", b" world"], start=256):
    lines.append(f"{base64.b64encode(tok).decode()} {idx}")
with open("tests/tmp_out/mini.tiktoken", "w") as f:
    f.write("\n".join(lines) + "\n")
PY
t_ids=$($BIN encode --vocab "$TMP/mini.tiktoken" "hello world")
t_dec=$($BIN decode --vocab "$TMP/mini.tiktoken" "$t_ids")
assert_eq "tiktoken lossless roundtrip" "$t_dec" "hello world"

echo "=== 5. Count & Throughput Benchmark ==="
cnt_out=$($BIN count --vocab "$TMP/custom.ctok" "$TMP/corpus.txt")
assert_contains "count output" "$cnt_out" "Tokens:"
bn_out=$($BIN bench --vocab "$TMP/custom.ctok" --runs 10 "$TMP/corpus.txt")
assert_contains "bench MB/s" "$bn_out" "MB/s"
assert_contains "bench tok/s" "$bn_out" "tok/s"

echo "=== 6. Special Tokens, HuggingFace tokenizer.json & --out-bin ==="
sp_ids=$($BIN encode "<|im_start|>hello world<|endoftext|>")
sp_dec=$($BIN decode "$sp_ids")
assert_eq "special tokens roundtrip" "$sp_dec" "<|im_start|>hello world<|endoftext|>"

cat > "$TMP/hf_tok.json" <<'EOF'
{
  "model": {
    "vocab": {"h":0,"e":1,"l":2,"o":3,"he":256,"llo":257},
    "merges": ["h e", "l l", "ll o"]
  },
  "added_tokens": [{"id": 500, "content": "<|bos|>"}]
}
EOF
hf_ids=$($BIN encode --vocab "$TMP/hf_tok.json" "<|bos|>hello")
hf_dec=$($BIN decode --vocab "$TMP/hf_tok.json" "$hf_ids")
assert_eq "hf tokenizer.json roundtrip" "$hf_dec" "<|bos|>hello"

bin_out=$($BIN encode --out-bin "$TMP/train.bin" "hello world")
assert_contains "out-bin wrote tokens" "$bin_out" "uint32 tokens"
assert_eq "train.bin non-empty" "$(test -s "$TMP/train.bin" && echo yes || echo no)" "yes"

echo "========================================"
echo "PASSED: $pass  FAILED: $fail"
if [ "$fail" -ne 0 ]; then
    exit 1
fi
echo "ALL CLUSTER-TOK TESTS PASSED!"
