import std.fs
import std.strbuf
import std.binpack
import std.kdf
import std.json
import tok_util
import bpe_engine

fn _tv_find_token(&v: BpeVocab, &bytes: vector[int]) -> int:
    ln := bytes.len()
    i := 0
    while i < v.vocab_size:
        if v.tok_len[i] == ln:
            off := v.tok_off[i]
            ok := 1
            j := 0
            while j < ln:
                if v.tok_bytes[off + j] != bytes[j]:
                    ok = 0
                    break
                j = j + 1
            if ok == 1: return i
        i = i + 1
    return -1

fn _tv_add_word_merges(&v: BpeVocab, word: string, &rank_ctr: vector[int]):
    // Decompose word into current byte tokens and register consecutive merges
    ids := vector[int]()
    i := 0
    while i < len(word):
        ids.push(v.byte_id[byte_at(word, i) & 255])
        i = i + 1
    if ids.len() < 2:
        return
    cur := ids[0]
    i = 1
    while i < ids.len():
        nxt := ids[i]
        out_tmp := [0]
        if bpe_lookup_pair(&v, cur, nxt, &out_tmp) >= 0:
            cur = out_tmp[0]
        else:
            merged := vector[int]()
            o1 := v.tok_off[cur]
            l1 := v.tok_len[cur]
            k := 0
            while k < l1:
                merged.push(v.tok_bytes[o1 + k])
                k = k + 1
            o2 := v.tok_off[nxt]
            l2 := v.tok_len[nxt]
            k = 0
            while k < l2:
                merged.push(v.tok_bytes[o2 + k])
                k = k + 1
            new_id := bpe_add_token(&v, &merged)
            bpe_add_merge(&v, cur, nxt, new_id, rank_ctr[0])
            rank_ctr[0] = rank_ctr[0] + 1
            cur = new_id
        i = i + 1

fn vocab_load_builtin() -> BpeVocab:
    v := bpe_new(13)
    bpe_init_bytes(&v)
    rk := [0]
    words := [
        " the", " and", " to", " of", " in", " is", " it", " for", " that", " with",
        " on", " as", " are", " was", " be", " by", " this", " have", " from", " or",
        " an", " not", " but", " what", " all", " were", " when", " we", " can", " your",
        "ing", "tion", "ment", "ness", "able", "ight", "ould", "ther", "here", "where",
        "hello", " world", " cluster", " token", " model", " fast", " code", " data",
        "fn ", "var ", "return ", "while ", "import ", "println", "string", "vector",
        "http", "https", "json", "true", "false", "null", "error", "status"
    ]
    i := 0
    while i < words.len():
        _tv_add_word_merges(&v, words[i], &rk)
        i = i + 1
    // Standard LLM special control tokens
    bpe_add_special(&v, "<|endoftext|>")
    bpe_add_special(&v, "<|im_start|>")
    bpe_add_special(&v, "<|im_end|>")
    return v

fn _tv_find_token_str(&v: BpeVocab, s: string) -> int:
    bs := vector[int]()
    i := 0
    while i < len(s):
        bs.push(byte_at(s, i) & 255)
        i = i + 1
    return _tv_find_token(&v, &bs)

fn vocab_load_hf_json(path: string) -> BpeVocab:
    doc := json_parse(read_text(path))
    if doc.ok == 0 or doc.root < 0:
        return vocab_load_builtin()
    v := bpe_new(17)
    bpe_init_bytes(&v)
    m_node := doc.jget(doc.root, "model")
    if m_node >= 0:
        v_node := doc.jget(m_node, "vocab")
        if v_node >= 0:
            // Collect vocab entries from edges
            ei := 0
            while ei < doc.edge_parent.len():
                if doc.edge_parent[ei] == v_node:
                    tstr := doc.edge_key[ei]
                    if len(tstr) > 1 or (len(tstr) == 1 and v.byte_id[byte_at(tstr, 0) & 255] < 0):
                        bpe_add_token_str(&v, tstr)
                ei = ei + 1
        merges_node := doc.jget(m_node, "merges")
        if merges_node >= 0:
            mlen := doc.arr_len(merges_node)
            mi := 0
            while mi < mlen:
                mstr := doc.as_str(doc.at(merges_node, mi))
                sp := -1
                si := 0
                while si < len(mstr):
                    if (byte_at(mstr, si) & 255) == 32:
                        sp = si
                        break
                    si = si + 1
                if sp > 0:
                    ls := substring(mstr, 0, sp)
                    rs := substring(mstr, sp + 1, len(mstr) - sp - 1)
                    lid := _tv_find_token_str(&v, ls)
                    rid := _tv_find_token_str(&v, rs)
                    if lid >= 0 and rid >= 0:
                        oid := _tv_find_token_str(&v, ls + rs)
                        if oid < 0:
                            oid = bpe_add_token_str(&v, ls + rs)
                        bpe_add_merge(&v, lid, rid, oid, mi)
                mi = mi + 1
    added := doc.jget(doc.root, "added_tokens")
    if added >= 0:
        alen := doc.arr_len(added)
        ai := 0
        while ai < alen:
            t_obj := doc.at(added, ai)
            c_str := doc.get_str(t_obj, "content", "")
            if len(c_str) > 0:
                bpe_add_special(&v, c_str)
            ai = ai + 1
    return v

fn vocab_load_tiktoken(path: string) -> BpeVocab:
    v := bpe_new(18)
    src := read_text(path)
    // First pass: load all base64 tokens & ranks
    lines := vector[string]()
    sb := strbuf_new(64)
    i := 0
    while i < len(src):
        c := byte_at(src, i) & 255
        if c == 10:
            lines.push(strbuf_finish(&sb))
            strbuf_clear(&sb)
        elif c != 13:
            strbuf_push_char(&sb, c)
        i = i + 1
    if sb.len > 0:
        lines.push(strbuf_finish(&sb))
    strbuf_free(&sb)

    // Register tokens (ranks are sequential 0..N-1 in .tiktoken files)
    li := 0
    while li < lines.len():
        ln := tk_trim(lines[li])
        if len(ln) > 0:
            sp := -1
            j := 0
            while j < len(ln):
                if (byte_at(ln, j) & 255) == 32:
                    sp = j
                    break
                j = j + 1
            if sp > 0:
                b64 := substring(ln, 0, sp)
                tok_b := base64_decode(b64)
                bpe_add_token(&v, &tok_b)
        li = li + 1

    // Register merges for multi-byte tokens by splitting into best prefix+suffix
    // (In .tiktoken, rank < N gives the exact merge priority)
    tid := 0
    while tid < v.vocab_size:
        ln_b := v.tok_len[tid]
        if ln_b >= 2:
            off := v.tok_off[tid]
            // Split into longest valid prefix + suffix in vocab
            sp_i := ln_b - 1
            while sp_i >= 1:
                p_b := vector[int]()
                s_b := vector[int]()
                k := 0
                while k < sp_i:
                    p_b.push(v.tok_bytes[off + k]); k = k + 1
                while k < ln_b:
                    s_b.push(v.tok_bytes[off + k]); k = k + 1
                pid := _tv_find_token(&v, &p_b)
                if pid >= 0:
                    sid := _tv_find_token(&v, &s_b)
                    if sid >= 0:
                        bpe_add_merge(&v, pid, sid, tid, tid)
                        break
                sp_i = sp_i - 1
        tid = tid + 1
    return v

fn vocab_save_ctok(&v: BpeVocab, path: string) -> int:
    bb := binbuf_new(v.vocab_size * 16 + 64)
    // Magic "CTOK" + version 1 + vocab_size + num_merges
    binbuf_push_str(&bb, "CTOK")
    binbuf_push_u32_le(&bb, 1)
    binbuf_push_u32_le(&bb, v.vocab_size)
    binbuf_push_u32_le(&bb, v.m_left.len())
    i := 0
    while i < v.vocab_size:
        ln := v.tok_len[i]
        off := v.tok_off[i]
        binbuf_push_u16_le(&bb, ln)
        j := 0
        while j < ln:
            binbuf_push_u8(&bb, v.tok_bytes[off + j])
            j = j + 1
        i = i + 1
    i = 0
    while i < v.m_left.len():
        binbuf_push_u32_le(&bb, v.m_left[i])
        binbuf_push_u32_le(&bb, v.m_right[i])
        binbuf_push_u32_le(&bb, v.m_out[i])
        i = i + 1
    rc := binbuf_write_file(&bb, path)
    binbuf_free(bb)
    return rc

fn vocab_load_ctok(path: string) -> BpeVocab:
    bb := binbuf_from_file(path)
    if bb.buf == null or bb.len < 16:
        binbuf_free(bb)
        return vocab_load_builtin()
    p := bb.buf
    if bin_read_u8(p, 0) != 67 or bin_read_u8(p, 1) != 84 or bin_read_u8(p, 2) != 79 or bin_read_u8(p, 3) != 75:
        binbuf_free(bb)
        return vocab_load_builtin()
    vsz := bin_read_u32_le(p, 8)
    nmerges := bin_read_u32_le(p, 12)
    pow2 := 13
    while (1 << pow2) < (nmerges * 2 + 256):
        pow2 = pow2 + 1
    v := bpe_new(pow2)
    pos := 16
    i := 0
    while i < vsz and pos + 2 <= bb.len:
        ln := bin_read_u16_le(p, pos)
        pos = pos + 2
        bs := vector[int]()
        j := 0
        while j < ln and pos < bb.len:
            bs.push(bin_read_u8(p, pos))
            pos = pos + 1
            j = j + 1
        bpe_add_token(&v, &bs)
        i = i + 1
    i = 0
    while i < nmerges and pos + 12 <= bb.len:
        l := bin_read_u32_le(p, pos)
        r := bin_read_u32_le(p, pos + 4)
        o := bin_read_u32_le(p, pos + 8)
        pos = pos + 12
        bpe_add_merge(&v, l, r, o, i)
        i = i + 1
    binbuf_free(bb)
    return v

fn vocab_train_bpe(corpus: string, target_vocab: int) -> BpeVocab:
    v := bpe_new(15)
    bpe_init_bytes(&v)
    // Encode corpus as initial byte IDs
    ids := vector[int]()
    i := 0
    while i < len(corpus):
        ids.push(v.byte_id[byte_at(corpus, i) & 255])
        i = i + 1

    merges_needed := target_vocab - 256
    if merges_needed < 0: merges_needed = 0
    rk := 0
    while rk < merges_needed and ids.len() >= 2:
        // Count adjacent pair frequencies in open-addressed table (8192 slots)
        pmask := 8191
        pkeys := vector[int]()
        pcnts := vector[int]()
        zi := 0
        while zi <= pmask:
            pkeys.push(-1)
            pcnts.push(0)
            zi = zi + 1
        best_key := -1
        best_cnt := 1
        j := 0
        while j < ids.len() - 1:
            k := (ids[j] << 32) | (ids[j + 1] & 4294967295)
            sl := tk_hash_u64(k) & pmask
            pr := 0
            while pr < 64:
                cur := pkeys[sl]
                if cur == -1 or cur == k:
                    pkeys[sl] = k
                    pcnts[sl] = pcnts[sl] + 1
                    if pcnts[sl] > best_cnt:
                        best_cnt = pcnts[sl]
                        best_key = k
                    break
                sl = (sl + 1) & pmask
                pr = pr + 1
            j = j + 1

        if best_key < 0 or best_cnt < 2:
            break
        l_id := best_key >> 32
        r_id := best_key & 4294967295

        merged := vector[int]()
        o1 := v.tok_off[l_id]
        l1 := v.tok_len[l_id]
        m := 0
        while m < l1:
            merged.push(v.tok_bytes[o1 + m]); m = m + 1
        o2 := v.tok_off[r_id]
        l2 := v.tok_len[r_id]
        m = 0
        while m < l2:
            merged.push(v.tok_bytes[o2 + m]); m = m + 1
        new_id := bpe_add_token(&v, &merged)
        bpe_add_merge(&v, l_id, r_id, new_id, rk)

        // Apply merge in-place across ids
        w := 0
        r := 0
        nids := ids.len()
        while r < nids:
            if r + 1 < nids and ids[r] == l_id and ids[r + 1] == r_id:
                ids[w] = new_id
                w = w + 1
                r = r + 2
            else:
                ids[w] = ids[r]
                w = w + 1
                r = r + 1
        new_ids := vector[int]()
        wi := 0
        while wi < w:
            new_ids.push(ids[wi])
            wi = wi + 1
        ids = new_ids
        rk = rk + 1

    return v
