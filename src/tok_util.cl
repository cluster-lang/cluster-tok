import std.strbuf

fn tk_trim(s: string) -> string:
    n := len(s)
    a := 0
    while a < n:
        c := byte_at(s, a) & 255
        if c != 32 and c != 9 and c != 13 and c != 10: break
        a = a + 1
    b := n
    while b > a:
        c2 := byte_at(s, b - 1) & 255
        if c2 != 32 and c2 != 9 and c2 != 13 and c2 != 10: break
        b = b - 1
    if a == 0 and b == n: return s
    sb := strbuf_new(b - a + 2)
    i := a
    while i < b:
        strbuf_push_char(&sb, byte_at(s, i) & 255)
        i = i + 1
    return strbuf_take(&sb)

fn tk_to_lower(s: string) -> string:
    n := len(s)
    sb := strbuf_new(n + 2)
    i := 0
    while i < n:
        c := byte_at(s, i) & 255
        if c >= 65 and c <= 90: strbuf_push_char(&sb, c + 32)
        else: strbuf_push_char(&sb, c)
        i = i + 1
    return strbuf_take(&sb)

fn tk_ends_with(s: string, suf: string) -> int:
    ns := len(s)
    nf := len(suf)
    if nf > ns: return 0
    i := 0
    while i < nf:
        if byte_at(s, ns - nf + i) != byte_at(suf, i): return 0
        i = i + 1
    return 1

fn tk_is_alpha(c: int) -> int:
    if (c >= 65 and c <= 90) or (c >= 97 and c <= 122) or c >= 128:
        return 1
    return 0

fn tk_is_digit(c: int) -> int:
    if c >= 48 and c <= 57:
        return 1
    return 0

fn tk_is_space(c: int) -> int:
    if c == 32 or c == 9 or c == 10 or c == 13:
        return 1
    return 0

fn tk_hash_bytes(&b: vector[int], start: int, length: int) -> int:
    h := 2166136261
    i := 0
    while i < length:
        h = (h ^ (b[start + i] & 255)) * 16777619
        h = h & 4294967295
        i = i + 1
    return h

fn tk_hash_u64(k: int) -> int:
    x := (k ^ (k >> 30)) * 11400714819323198485
    if x < 0: x = -x
    return x
