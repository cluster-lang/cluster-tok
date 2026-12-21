import std.strbuf
import tok_util

model BpeVocab:
    vocab_size: int
    tok_bytes: vector[int]
    tok_off: vector[int]
    tok_len: vector[int]
    byte_id: vector[int]
    // Open-addressed hash table for merge pairs: (left << 32) | right
    pair_keys: vector[int]
    pair_rank: vector[int]
    pair_out: vector[int]
    pair_mask: int
    // Merge definitions for serialization
    m_left: vector[int]
    m_right: vector[int]
    m_out: vector[int]
    // Special atomic tokens (e.g. <|endoftext|>, <|im_start|>)
    spec_strs: vector[string]
    spec_ids: vector[int]

fn bpe_new(table_pow2: int) -> BpeVocab:
    cap := 1 << table_pow2
    pk := vector[int]()
    pr := vector[int]()
    po := vector[int]()
    i := 0
    while i < cap:
        pk.push(-1)
        pr.push(-1)
        po.push(-1)
        i = i + 1
    bid := vector[int]()
    i = 0
    while i < 256:
        bid.push(-1)
        i = i + 1
    return BpeVocab(
        0, vector[int](), vector[int](), vector[int](), bid,
        pk, pr, po, cap - 1,
        vector[int](), vector[int](), vector[int](),
        vector[string](), vector[int]()
    )

fn bpe_add_special(&v: BpeVocab, tok_str: string) -> int:
    i := 0
    while i < v.spec_strs.len():
        if v.spec_strs[i] == tok_str:
            return v.spec_ids[i]
        i = i + 1
    tid := bpe_add_token_str(&v, tok_str)
    v.spec_strs.push(tok_str)
    v.spec_ids.push(tid)
    return tid

fn bpe_add_token(&v: BpeVocab, &bytes: vector[int]) -> int:
    id := v.vocab_size
    off := v.tok_bytes.len()
    ln := bytes.len()
    i := 0
    while i < ln:
        v.tok_bytes.push(bytes[i] & 255)
        i = i + 1
    v.tok_off.push(off)
    v.tok_len.push(ln)
    v.vocab_size = id + 1
    if ln == 1:
        b := bytes[0] & 255
        if v.byte_id[b] < 0:
            v.byte_id[b] = id
    return id

fn bpe_add_token_str(&v: BpeVocab, s: string) -> int:
    bs := vector[int]()
    i := 0
    while i < len(s):
        bs.push(byte_at(s, i) & 255)
        i = i + 1
    return bpe_add_token(&v, &bs)

fn bpe_init_bytes(&v: BpeVocab):
    b := 0
    while b < 256:
        bs := [b]
        bpe_add_token(&v, &bs)
        b = b + 1

fn bpe_add_merge(&v: BpeVocab, left_id: int, right_id: int, out_id: int, rank: int):
    key := (left_id << 32) | (right_id & 4294967295)
    slot := tk_hash_u64(key) & v.pair_mask
    probes := 0
    while probes <= v.pair_mask:
        cur := v.pair_keys[slot]
        if cur == -1 or cur == key:
            v.pair_keys[slot] = key
            v.pair_rank[slot] = rank
            v.pair_out[slot] = out_id
            v.m_left.push(left_id)
            v.m_right.push(right_id)
            v.m_out.push(out_id)
            return
        slot = (slot + 1) & v.pair_mask
        probes = probes + 1

fn bpe_lookup_pair(&v: BpeVocab, left_id: int, right_id: int, &out_id: vector[int]) -> int:
    key := (left_id << 32) | (right_id & 4294967295)
    slot := tk_hash_u64(key) & v.pair_mask
    probes := 0
    while probes < 64:
        cur := v.pair_keys[slot]
        if cur == key:
            out_id[0] = v.pair_out[slot]
            return v.pair_rank[slot]
        if cur == -1:
            return -1
        slot = (slot + 1) & v.pair_mask
        probes = probes + 1
    return -1

fn _bpe_encode_piece(&v: BpeVocab, &src: vector[int], start: int, plen: int, &out_ids: vector[int]):
    if plen <= 0:
        return
    if plen == 1:
        tid := v.byte_id[src[start] & 255]
        if tid >= 0: out_ids.push(tid)
        return

    ids := vector[int]()
    i := 0
    while i < plen:
        tid2 := v.byte_id[src[start + i] & 255]
        if tid2 >= 0: ids.push(tid2)
        i = i + 1

    out_tmp := [0]
    n := ids.len()
    while n > 1:
        best_rank := 2147483647
        best_idx := -1
        best_new := -1
        j := 0
        while j < n - 1:
            rk := bpe_lookup_pair(&v, ids[j], ids[j + 1], &out_tmp)
            if rk >= 0 and rk < best_rank:
                best_rank = rk
                best_idx = j
                best_new = out_tmp[0]
            j = j + 1
        if best_idx < 0:
            break
        // Merge best_idx and best_idx + 1, plus any identical adjacent pair in one pass
        ids[best_idx] = best_new
        w := best_idx + 1
        r := best_idx + 2
        while r < n:
            ids[w] = ids[r]
            w = w + 1
            r = r + 1
        n = w

    k := 0
    while k < n:
        out_ids.push(ids[k])
        k = k + 1

fn bpe_encode_bytes(&v: BpeVocab, &src: vector[int]) -> vector[int]:
    out := vector[int]()
    n := src.len()
    if n == 0:
        return out

    // Fast 4096-slot piece cache (hash -> byte slice match -> cached token IDs)
    c_mask := 4095
    c_hash := vector[int]()
    c_src_off := vector[int]()
    c_src_len := vector[int]()
    c_tok_off := vector[int]()
    c_tok_len := vector[int]()
    c_pool := vector[int]()
    ci := 0
    while ci <= c_mask:
        c_hash.push(0)
        c_src_off.push(-1)
        c_src_len.push(0)
        c_tok_off.push(0)
        c_tok_len.push(0)
        ci = ci + 1

    piece_buf := vector[int]()
    i := 0
    while i < n:
        p_start := i
        c0 := src[i] & 255
        if c0 == 32 and i + 1 < n and tk_is_alpha(src[i + 1] & 255) == 1:
            // Leading space + word (GPT/cl100k style)
            i = i + 2
            while i < n and tk_is_alpha(src[i] & 255) == 1:
                i = i + 1
        elif tk_is_alpha(c0) == 1:
            i = i + 1
            while i < n and tk_is_alpha(src[i] & 255) == 1:
                i = i + 1
        elif tk_is_digit(c0) == 1:
            cnt := 0
            while i < n and tk_is_digit(src[i] & 255) == 1 and cnt < 3:
                i = i + 1
                cnt = cnt + 1
        elif tk_is_space(c0) == 1:
            while i < n and tk_is_space(src[i] & 255) == 1:
                i = i + 1
        else:
            i = i + 1
            while i < n and tk_is_alpha(src[i] & 255) == 0 and tk_is_digit(src[i] & 255) == 0 and tk_is_space(src[i] & 255) == 0:
                i = i + 1

        plen := i - p_start
        h := tk_hash_bytes(&src, p_start, plen)
        slot := h & c_mask
        hit := 0
        if c_src_off[slot] >= 0 and c_hash[slot] == h and c_src_len[slot] == plen:
            so := c_src_off[slot]
            eq := 1
            k := 0
            while k < plen:
                if src[so + k] != src[p_start + k]:
                    eq = 0
                    break
                k = k + 1
            if eq == 1:
                hit = 1
                to := c_tok_off[slot]
                tl := c_tok_len[slot]
                k = 0
                while k < tl:
                    out.push(c_pool[to + k])
                    k = k + 1

        if hit == 0:
            piece_buf = vector[int]()
            _bpe_encode_piece(&v, &src, p_start, plen, &piece_buf)
            new_to := c_pool.len()
            new_tl := piece_buf.len()
            k := 0
            while k < new_tl:
                tid := piece_buf[k]
                out.push(tid)
                c_pool.push(tid)
                k = k + 1
            c_hash[slot] = h
            c_src_off[slot] = p_start
            c_src_len[slot] = plen
            c_tok_off[slot] = new_to
            c_tok_len[slot] = new_tl

    return out

fn bpe_encode_str(&v: BpeVocab, text: string) -> vector[int]:
    if v.spec_strs.len() == 0:
        n := len(text)
        bs := vector[int]()
        i := 0
        while i < n:
            bs.push(byte_at(text, i) & 255)
            i = i + 1
        return bpe_encode_bytes(&v, &bs)

    // Split on special tokens atomically first
    out := vector[int]()
    n := len(text)
    seg_start := 0
    pos := 0
    while pos < n:
        matched_idx := -1
        si := 0
        while si < v.spec_strs.len():
            sp := v.spec_strs[si]
            spl := len(sp)
            if spl > 0 and pos + spl <= n:
                ok := 1
                k := 0
                while k < spl:
                    if byte_at(text, pos + k) != byte_at(sp, k):
                        ok = 0
                        break
                    k = k + 1
                if ok == 1:
                    matched_idx = si
                    break
            si = si + 1
        if matched_idx >= 0:
            if pos > seg_start:
                sub := substring(text, seg_start, pos - seg_start)
                bs2 := vector[int]()
                bi := 0
                while bi < len(sub):
                    bs2.push(byte_at(sub, bi) & 255)
                    bi = bi + 1
                sub_ids := bpe_encode_bytes(&v, &bs2)
                ui := 0
                while ui < sub_ids.len():
                    out.push(sub_ids[ui])
                    ui = ui + 1
            out.push(v.spec_ids[matched_idx])
            pos = pos + len(v.spec_strs[matched_idx])
            seg_start = pos
        else:
            pos = pos + 1
    if seg_start < n:
        rem := substring(text, seg_start, n - seg_start)
        bs3 := vector[int]()
        bi2 := 0
        while bi2 < len(rem):
            bs3.push(byte_at(rem, bi2) & 255)
            bi2 = bi2 + 1
        rem_ids := bpe_encode_bytes(&v, &bs3)
        ui2 := 0
        while ui2 < rem_ids.len():
            out.push(rem_ids[ui2])
            ui2 = ui2 + 1
    return out

fn bpe_decode(&v: BpeVocab, &ids: vector[int]) -> string:
    sb := strbuf_new(ids.len() * 4 + 16)
    i := 0
    while i < ids.len():
        tid := ids[i]
        if tid >= 0 and tid < v.vocab_size:
            off := v.tok_off[tid]
            ln := v.tok_len[tid]
            j := 0
            while j < ln:
                strbuf_push_char(&sb, v.tok_bytes[off + j])
                j = j + 1
        i = i + 1
    return strbuf_take(&sb)
