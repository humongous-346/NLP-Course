import argparse
import re
import heapq
import unicodedata
from collections import Counter, defaultdict

END_WORD_CHAR = "</w>"
END_WORD_BYTE = b"</w>"

# ---------- Utilities ----------
def is_bytes_mode(mode):
    return mode == "byte"

def normalize_text(text):
    return unicodedata.normalize("NFC", text)

# ---------- Data loading ----------
def load_training_data(path, mode="char"):
    if is_bytes_mode(mode):
        with open(path, "rb") as f:
            data_bytes = f.read()
        return data_bytes
    else:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        return normalize_text(text)

# ---------- Pair counting helpers ----------
def count_adjacent_pairs(symbols):
    c = Counter()
    for i in range(len(symbols) - 1):
        c[(symbols[i], symbols[i + 1])] += 1
    return c

def occurrences_of_pair_in_symbols(symbols, pair):
    a, b = pair
    occ = 0
    for i in range(len(symbols) - 1):
        if symbols[i] == a and symbols[i + 1] == b:
            occ += 1
    return occ

# ---------- Train BPE with heap ----------
def train_bpe_tokenizer(train_path, vocab_size, mode="char"):
    raw = load_training_data(train_path, mode=mode)

    if is_bytes_mode(mode):
        words = re.findall(rb"\S+", raw)
        word_freq = Counter(words)
        END = END_WORD_BYTE
    else:
        words = re.findall(r"\S+", raw, flags=re.UNICODE)
        word_freq = Counter(words)
        END = END_WORD_CHAR

    corpus = {}
    for w, f in word_freq.items():
        if is_bytes_mode(mode):
            symbols = tuple([bytes([b]) for b in w] + [END])
        else:
            symbols = tuple(list(w) + [END])
        corpus[symbols] = corpus.get(symbols, 0) + f

    reserved = ["<pad>", "<unk>", "<s>", "</s>"]
    unique_symbols = set()
    for symt in corpus.keys():
        unique_symbols.update(symt)
    if END in unique_symbols:
        unique_symbols.remove(END)
    base_symbols = sorted(unique_symbols, key=lambda x: (x if isinstance(x, str) else x))
    vocab_list = list(reserved) + list(base_symbols) + [END]

    pair_freqs = Counter()
    pair_to_words = defaultdict(set)

    # Optimization: Only update pair frequencies for affected words, not the whole corpus
    for symt, cnt in corpus.items():
        local_pairs = count_adjacent_pairs(symt)
        for p, c in local_pairs.items():
            pair_freqs[p] += c * cnt
            pair_to_words[p].add(symt)

    # Optimization: Use a heap to efficiently select the highest-frequency pair
    heap = []
    seq_id = 0
    for p, f in pair_freqs.items():
        heapq.heappush(heap, (-f, seq_id, p))
        seq_id += 1

    merges_ordered = []
    merge_to_index = {}
    current_vocab_size = len(vocab_list)

    # Main merge loop
    while current_vocab_size < vocab_size and heap:
        # Optimization: Only pop and check top heap candidates, avoiding full scans
        while heap:
            negf, _, pair = heapq.heappop(heap)
            f = -negf
            curf = pair_freqs.get(pair, 0)
            if curf == f and f >= 2:
                best_pair = pair
                break
        else:
            break

        a, b = best_pair
        new_symbol = a + b

        affected = list(pair_to_words.get(best_pair, []))
        if not affected:
            pair_freqs.pop(best_pair, None)
            continue

        new_entries = defaultdict(int)

        # Optimization: Only update corpus and pair frequencies for affected words
        for old_symt in affected:
            cnt = corpus.get(old_symt)
            if not cnt:
                continue
            corpus.pop(old_symt, None)

            L = len(old_symt)
            pairs_in_word = []
            for i in range(L - 1):
                p = (old_symt[i], old_symt[i + 1])
                pairs_in_word.append(p)
            pair_count_local = Counter(pairs_in_word)
            for p, occ in pair_count_local.items():
                dec = occ * cnt
                prev = pair_freqs.get(p, 0)
                newv = prev - dec
                if newv > 0:
                    pair_freqs[p] = newv
                    heapq.heappush(heap, (-newv, seq_id, p))
                    seq_id += 1
                else:
                    pair_freqs.pop(p, None)
                s = pair_to_words.get(p)
                if s:
                    s.discard(old_symt)
                    if not s:
                        pair_to_words.pop(p, None)

            old = old_symt
            new_sym_list = []
            i = 0
            while i < len(old):
                if i < len(old) - 1 and old[i] == a and old[i + 1] == b:
                    new_sym_list.append(new_symbol)
                    i += 2
                else:
                    new_sym_list.append(old[i])
                    i += 1
            new_symt = tuple(new_sym_list)
            new_entries[new_symt] += cnt

        # Optimization: Only add new pairs for updated words, not the whole corpus
        for symt, cnt in new_entries.items():
            corpus[symt] = corpus.get(symt, 0) + cnt
            if len(symt) < 2:
                continue
            local_pairs = count_adjacent_pairs(symt)
            for p, c in local_pairs.items():
                prev = pair_freqs.get(p, 0)
                newv = prev + c * cnt
                pair_freqs[p] = newv
                pair_to_words[p].add(symt)
                heapq.heappush(heap, (-newv, seq_id, p))
                seq_id += 1

        merge_to_index[best_pair] = len(merges_ordered)
        merges_ordered.append(best_pair)
        vocab_list.append(new_symbol)
        current_vocab_size += 1

    tokenizer_data = {
        "merges_ordered": merges_ordered,
        "merge_to_index": merge_to_index,
    }
    return vocab_list, tokenizer_data

# ---------- Tokenize / detokenize ----------
def apply_merges_to_symbols(symbols, tokenizer_data):
    mti = tokenizer_data.get("merge_to_index", {})
    if not mti:
        return list(symbols)
    symbols = list(symbols)
    while True:
        found_any = False
        best_idx = None
        best_pair = None
        for i in range(len(symbols) - 1):
            pair = (symbols[i], symbols[i + 1])
            idx = mti.get(pair)
            if idx is not None:
                if best_idx is None or idx < best_idx:
                    best_idx = idx
                    best_pair = pair
                    found_any = True
        if not found_any:
            break
        a, b = best_pair
        new_sym = a + b
        new_list = []
        i = 0
        L = len(symbols)
        while i < L:
            if i < L - 1 and symbols[i] == a and symbols[i + 1] == b:
                new_list.append(new_sym)
                i += 2
            else:
                new_list.append(symbols[i])
                i += 1
        symbols = new_list
    return symbols

def tokenize(text, tokenizer_data, mode="char"):
    if is_bytes_mode(mode):
        if isinstance(text, str):
            text = text.encode("utf-8")
        pieces = re.findall(rb'\S+|\s+', text)
        END = END_WORD_BYTE
    else:
        if isinstance(text, bytes):
            text = text.decode("utf-8", errors="replace")
        pieces = re.findall(r'\S+|\s+', text, flags=re.UNICODE)
        END = END_WORD_CHAR

    tokens = []
    for piece in pieces:
        if (is_bytes_mode(mode) and piece.isspace()) or (not is_bytes_mode(mode) and piece.isspace()):
            tokens.append(piece)
            continue
        if is_bytes_mode(mode):
            symbols = [bytes([b]) for b in piece] + [END]
        else:
            symbols = list(piece) + [END]
        final_symbols = apply_merges_to_symbols(symbols, tokenizer_data)
        tokens.extend(final_symbols)
    return tokens

def detokenize(tokens, mode="char"):
    if is_bytes_mode(mode):
        joined = b"".join(tokens)
        joined = joined.replace(END_WORD_BYTE, b"")
        try:
            return joined.decode("utf-8")
        except Exception:
            return joined.decode("utf-8", errors="replace")
    else:
        joined = "".join(tokens)
        joined = joined.replace(END_WORD_CHAR, "")
        return joined

# ---------- Save helpers ----------
def save_vocab(vocab, rollno, vocab_size):
    fname = f"{rollno}_assignment2_bpe_vocab_{vocab_size}.txt"
    with open(fname, "w", encoding="utf-8") as f:
        for token in vocab:
            if isinstance(token, bytes):
                f.write(token.hex() + "\n")
            else:
                f.write(str(token) + "\n")
    print(f"Saved vocab -> {fname}")

def save_tokens(tokens, rollno, mode="char"):
    fname = f"{rollno}_assignment2_bpe_tokens.txt"
    if is_bytes_mode(mode):
        with open(fname, "wb") as f:
            for tok in tokens:
                if isinstance(tok, bytes):
                    f.write(tok)
                else:
                    f.write(str(tok).encode("utf-8"))
                f.write(b"\n")
    else:
        with open(fname, "w", encoding="utf-8") as f:
            for tok in tokens:
                f.write(str(tok) + "\n")
    print(f"Saved tokens -> {fname}")

def save_detokenized(text, rollno):
    fname = f"{rollno}_assignment2_bpe_detokenized.txt"
    with open(fname, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Saved detokenized text -> {fname}")

# ---------- Main ----------
if __name__ == "__main__":
    # import time
    # start_time = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--vocab_size", required=True, type=int)
    parser.add_argument("--mode", choices=["char", "byte"], default="char")
    args = parser.parse_args()

    rollno = 220535
    vocab, tokenizer = train_bpe_tokenizer(args.train, args.vocab_size, mode=args.mode)
    save_vocab(vocab, rollno, args.vocab_size)

    if is_bytes_mode(args.mode):
        with open(args.input, "rb") as f:
            sample = f.read()
    else:
        with open(args.input, "r", encoding="utf-8") as f:
            sample = f.read()
    tokens = tokenize(sample, tokenizer, mode=args.mode)
    save_tokens(tokens, rollno, mode=args.mode)

    detok = detokenize(tokens, mode=args.mode)
    save_detokenized(detok, rollno)
    # end_time = time.time()
    # print(f"Total time taken: {end_time - start_time:.2f} seconds")
    # print("Done.")
