import tok_util
import bpe_engine
import tok_vocab
import std.fs
import std.strbuf
import std.binpack
import std.sysutil

fn _print_version():
    println("cluster-tok v2.0.0 (Pure Cluster High-Speed BPE AI Tokenizer)")

fn _print_help():
    println("cluster-tok v2.0.0 - Ultra-Fast Pure-Cluster BPE AI Tokenizer")
    println("")
    println("Usage:")
    println("  cluster-tok <command> [options] <input>")
    println("")
    println("Commands:")
    println("  encode [opts] <text>      Encode text (or --file <path>) to BPE token IDs")
    println("  decode [opts] <id,id,..>  Decode comma-separated token IDs back to text")
    println("  count  [opts] <text|file> Count tokens & compression ratio")
    println("  train  <corpus> -o <out.ctok> [--vocab-size N]")
    println("                            Train a custom BPE tokenizer & save binary .ctok")
    println("  bench  <file> [--runs N]  Measure encoding throughput (MB/s & tok/s)")
    println("")
    println("Options:")
    println("  --vocab <path>     Load .ctok, .tiktoken, or HuggingFace .json vocab")
    println("  --file <path>      Read input text from file")
    println("  --out-bin <path>   Write packed uint32 LE token IDs for LLM training")
    println("  --vocab-size <N>   Target vocab size for train (default: 512)")
    println("  --runs <N>         Benchmark iterations (default: 20)")
    println("  -o, --out <path>   Output file path")
    println("  --json             JSON output")
    println("  -v, --version      Print version")
    println("  -h, --help         Show help")

fn _load_vocab(vpath: string) -> BpeVocab:
    if len(vpath) == 0:
        return vocab_load_builtin()
    lv := tk_to_lower(vpath)
    if tk_ends_with(lv, ".tiktoken") == 1:
        return vocab_load_tiktoken(vpath)
    if tk_ends_with(lv, ".json") == 1:
        return vocab_load_hf_json(vpath)
    return vocab_load_ctok(vpath)

fn _parse_id_list(s: string) -> vector[int]:
    ids := vector[int]()
    cur := 0
    had := 0
    i := 0
    while i < len(s):
        c := byte_at(s, i) & 255
        if c >= 48 and c <= 57:
            cur = cur * 10 + (c - 48)
            had = 1
        else:
            if had == 1:
                ids.push(cur)
                cur = 0
                had = 0
        i = i + 1
    if had == 1:
        ids.push(cur)
    return ids

fn main() -> int:
    argc := sys_argc()
    if argc == 0:
        _print_help()
        return 0

    cmd := sys_arg(0)
    if cmd == "-h" or cmd == "--help":
        _print_help()
        return 0
    if cmd == "-v" or cmd == "--version":
        _print_version()
        return 0

    vocab_path := ""
    in_file := ""
    out_path := ""
    out_bin := ""
    vocab_sz := 512
    runs := 20
    json_out := 0
    pos := vector[string]()

    i := 1
    while i < argc:
        a := sys_arg(i)
        if a == "--vocab" and i + 1 < argc:
            i = i + 1; vocab_path = sys_arg(i)
        elif (a == "--file" or a == "-f") and i + 1 < argc:
            i = i + 1; in_file = sys_arg(i)
        elif (a == "-o" or a == "--out") and i + 1 < argc:
            i = i + 1; out_path = sys_arg(i)
        elif a == "--out-bin" and i + 1 < argc:
            i = i + 1; out_bin = sys_arg(i)
        elif a == "--vocab-size" and i + 1 < argc:
            i = i + 1; vocab_sz = to_int(sys_arg(i))
        elif a == "--runs" and i + 1 < argc:
            i = i + 1; runs = to_int(sys_arg(i))
        elif a == "--json":
            json_out = 1
        elif a == "-h" or a == "--help":
            _print_help()
            return 0
        else:
            pos.push(a)
        i = i + 1

    if cmd == "train":
        if pos.len() == 0:
            println("Error: cluster-tok train <corpus.txt> -o <model.ctok>")
            return 2
        corpus_p := pos[0]
        if path_exists(corpus_p) == 0:
            println("Error: corpus not found: " + corpus_p)
            return 2
        if len(out_path) == 0:
            out_path = "model.ctok"
        corpus := read_text(corpus_p)
        t0 := sys_mono_ns()
        v := vocab_train_bpe(corpus, vocab_sz)
        dt_ms := (sys_mono_ns() - t0) / 1000000
        vocab_save_ctok(&v, out_path)
        println("Trained BPE vocab (" + str(v.vocab_size) + " tokens, " + str(v.m_left.len()) + " merges) in " + str(dt_ms) + " ms -> " + out_path)
        return 0

    v := _load_vocab(vocab_path)

    if cmd == "encode":
        txt := ""
        if len(in_file) > 0:
            if path_exists(in_file) == 0:
                println("Error: file not found: " + in_file)
                return 2
            txt = read_text(in_file)
        elif pos.len() > 0:
            txt = pos[0]
        t0 := sys_mono_ns()
        ids := bpe_encode_str(&v, txt)
        dt_us := (sys_mono_ns() - t0) / 1000
        if len(out_bin) > 0:
            bb := binbuf_new(ids.len() * 4 + 8)
            bi := 0
            while bi < ids.len():
                binbuf_push_u32_le(&bb, ids[bi])
                bi = bi + 1
            binbuf_write_file(&bb, out_bin)
            binbuf_free(bb)
            println("Wrote " + str(ids.len()) + " uint32 tokens (" + str(ids.len() * 4) + " B) -> " + out_bin)
            return 0
        sb := strbuf_new(ids.len() * 6 + 32)
        if json_out == 1:
            strbuf_push(&sb, "{\"tokens\":[")
            k := 0
            while k < ids.len():
                if k > 0: strbuf_push(&sb, ",")
                strbuf_push_int(&sb, ids[k])
                k = k + 1
            strbuf_push(&sb, "],\"count\":")
            strbuf_push_int(&sb, ids.len())
            strbuf_push(&sb, ",\"us\":")
            strbuf_push_int(&sb, dt_us)
            strbuf_push(&sb, "}")
            println(strbuf_take(&sb))
        else:
            k := 0
            while k < ids.len():
                if k > 0: strbuf_push_char(&sb, 44)
                strbuf_push_int(&sb, ids[k])
                k = k + 1
            println(strbuf_take(&sb))
        return 0

    if cmd == "decode":
        raw_ids := ""
        if pos.len() > 0: raw_ids = pos[0]
        ids := _parse_id_list(raw_ids)
        println(bpe_decode(&v, &ids))
        return 0

    if cmd == "count":
        txt := ""
        if len(in_file) > 0:
            txt = read_text(in_file)
        elif pos.len() > 0:
            if path_exists(pos[0]) == 1: txt = read_text(pos[0])
            else: txt = pos[0]
        t0 := sys_mono_ns()
        ids := bpe_encode_str(&v, txt)
        dt_us := (sys_mono_ns() - t0) / 1000
        if json_out == 1:
            println("{\"chars\":" + str(len(txt)) + ",\"tokens\":" + str(ids.len()) + ",\"us\":" + str(dt_us) + "}")
        else:
            println("Tokens: " + str(ids.len()) + " | Bytes: " + str(len(txt)) + " | Time: " + str(dt_us / 1000) + "." + str((dt_us % 1000) / 10) + " ms")
        return 0

    if cmd == "bench":
        bpath := in_file
        if len(bpath) == 0 and pos.len() > 0: bpath = pos[0]
        if len(bpath) == 0 or path_exists(bpath) == 0:
            println("Error: provide a valid file for bench")
            return 2
        txt := read_text(bpath)
        nbytes := len(txt)
        // Warmup
        _w := bpe_encode_str(&v, txt)
        t0 := sys_mono_ns()
        tot_toks := 0
        r := 0
        while r < runs:
            enc := bpe_encode_str(&v, txt)
            tot_toks = tot_toks + enc.len()
            r = r + 1
        dt_us := (sys_mono_ns() - t0) / 1000
        if dt_us < 1: dt_us = 1
        tot_bytes := nbytes * runs
        mb_s_x10 := (tot_bytes * 10) / dt_us
        tok_s := (tot_toks * 1000000) / dt_us
        println("Bench (" + str(runs) + " runs, " + str(nbytes) + " B): " + str(dt_us / 1000) + " ms | " + str(mb_s_x10 / 10) + "." + str(mb_s_x10 % 10) + " MB/s | " + str(tok_s) + " tok/s")
        return 0

    println("Unknown command: " + cmd)
    _print_help()
    return 2
