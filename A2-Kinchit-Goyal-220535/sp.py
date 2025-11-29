import argparse
import os
import sys
import io
import unicodedata
import heapq
from collections import Counter, defaultdict

SPACE_MARK = "▁"
RESERVED = ["<pad>", "<unk>", "<s>", "</s>"]

def normalize_text(text):
    # NFKC normalization and lowercase
    return unicodedata.normalize("NFKC", text).lower()

def add_space_markers(text):
    # Collapse spaces and add marker for SentencePiece
    collapsed = " ".join(text.split())
    if not collapsed:
        return ""
    marked = SPACE_MARK + collapsed.replace(" ", f" {SPACE_MARK}")
    return marked.replace(" ", "")

def load_training_data(train_path):
    # Read training file
    with open(train_path, "r", encoding="utf-8") as f:
        return f.read()

def iter_segments_from_marked(continuous_text):
    # Yield segments split by marker
    parts = continuous_text.split(SPACE_MARK)
    for seg in parts[1:]:
        if seg:
            yield seg

def build_word_counts(continuous_text):
    # Count words and character frequencies
    word_counts = Counter()
    char_freq = Counter()
    for seg in iter_segments_from_marked(continuous_text):
        symbols = [SPACE_MARK] + list(seg)
        word_counts[tuple(symbols)] += 1
        char_freq.update(symbols)
    return word_counts, char_freq

def get_pair_counts(word_counts):
    # Count adjacent symbol pairs in all words
    pair_counts = Counter()
    for word, freq in word_counts.items():
        if len(word) < 2:
            continue
        for i in range(len(word) - 1):
            pair_counts[(word[i], word[i+1])] += freq
    return pair_counts

def merge_in_word(word, pair, merged):
    # Merge a pair in a word
    if len(word) < 2:
        return word
    a, b = pair
    out = []
    i = 0
    while i < len(word):
        if i < len(word) - 1 and word[i] == a and word[i+1] == b:
            out.append(merged)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)

def update_pair_counts(word, old_word, freq, pair_counts, pair_to_words):
    # Remove counts for old_word, add counts for new word
    for i in range(len(old_word) - 1):
        pair = (old_word[i], old_word[i+1])
        pair_counts[pair] -= freq
        if pair_counts[pair] <= 0:
            pair_counts.pop(pair, None)
        pair_to_words[pair].discard(old_word)
    for i in range(len(word) - 1):
        pair = (word[i], word[i+1])
        pair_counts[pair] += freq
        pair_to_words[pair].add(word)

def train_sp_tokenizer(text, vocab_size, recount_every=500):
    # SentencePiece-style BPE training
    continuous = add_space_markers(text)
    if not continuous:
        vocab = RESERVED.copy()
        tokenizer = {
            "merges": [], "ranks": {}, "base_symbols": set(),
            "has_byte_fallback": (vocab_size >= len(RESERVED) + 256),
        }
        return vocab[:vocab_size], tokenizer

    word_counts, char_freq = build_word_counts(continuous)
    base_symbols = set(char_freq.keys())

    include_bytes = (vocab_size >= len(RESERVED) + 256)
    byte_tokens = [f"<0x{b:02X}>" for b in range(256)] if include_bytes else []
    merges = []
    ranks = {}
    pair_counts = get_pair_counts(word_counts)
    pair_to_words = defaultdict(set)
    for word in word_counts:
        for i in range(len(word) - 1):
            pair_to_words[(word[i], word[i+1])].add(word)

    # Optimization: use heap for efficient pair selection
    heap = [(-count, pair) for pair, count in pair_counts.items()]
    heapq.heapify(heap)
    merges_budget = max(0, vocab_size - len(RESERVED) - (256 if include_bytes else 0) - len(base_symbols))

    while merges_budget > 0 and heap:
        count, pair = heapq.heappop(heap)
        count = -count
        # Optimization: only merge if pair is still valid and frequent
        if pair_counts.get(pair, 0) != count or count < 2:
            continue

        merged_token = "".join(pair)
        merges.append(merged_token)
        ranks[pair] = len(ranks)
        merges_budget -= 1

        affected_words = list(pair_to_words[pair])
        for old_word in affected_words:
            freq = word_counts.pop(old_word)
            new_word = merge_in_word(old_word, pair, merged_token)
            word_counts[new_word] = word_counts.get(new_word, 0) + freq

            # Optimization: update only affected pairs and words
            for i in range(len(old_word) - 1):
                p = (old_word[i], old_word[i+1])
                pair_to_words[p].discard(old_word)
                if not pair_to_words[p]:
                    pair_to_words.pop(p)
            for i in range(len(new_word) - 1):
                p = (new_word[i], new_word[i+1])
                pair_to_words[p].add(new_word)

            for i in range(len(old_word) - 1):
                p = (old_word[i], old_word[i+1])
                pair_counts[p] -= freq
                if pair_counts[p] <= 0:
                    pair_counts.pop(p)

            for i in range(len(new_word) - 1):
                p = (new_word[i], new_word[i+1])
                pair_counts[p] += freq
                heapq.heappush(heap, (-pair_counts[p], p))

    vocab = RESERVED.copy()
    if include_bytes:
        vocab.extend(byte_tokens)
    base_chars_sorted = sorted(base_symbols, key=lambda s: (-char_freq[s], s))
    vocab.extend(base_chars_sorted)
    vocab.extend(merges)
    vocab = vocab[:vocab_size]

    tokenizer = {
        "merges": merges,
        "ranks": ranks,
        "base_symbols": set(base_symbols),
        "has_byte_fallback": include_bytes,
    }
    return vocab, tokenizer


# ---------------- Encoding / Decoding ----------------

def bpe_encode_segment(chars, ranks):
    # Optimization: greedy BPE encoding for a segment
    if not chars or len(chars) == 1:
        return chars
    tokens = list(chars)

    def best_pair(tokens):
        best = None
        best_rank = None
        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i+1])
            if pair in ranks:
                r = ranks[pair]
                if best_rank is None or r < best_rank:
                    best_rank = r
                    best = i
        return best

    while True:
        idx = best_pair(tokens)
        if idx is None:
            break
        merged = tokens[idx] + tokens[idx+1]
        tokens = tokens[:idx] + [merged] + tokens[idx+2:]
    return tokens

def tokenize(text, tokenizer, vocab_set=None):
    # Tokenize text using trained SentencePiece BPE
    continuous = add_space_markers(text)
    if not continuous:
        return []
    ranks = tokenizer["ranks"]
    has_byte = tokenizer["has_byte_fallback"]
    tokens_out = []
    if vocab_set is None:
        vocab_set = set()

    for seg in iter_segments_from_marked(continuous):
        chars = [SPACE_MARK] + list(seg)
        if has_byte:
            processed = []
            for ch in chars:
                if ch in vocab_set or len(ch) != 1:
                    processed.append(ch)
                else:
                    if ch in tokenizer["base_symbols"]:
                        processed.append(ch)
                    else:
                        for b in ch.encode("utf-8"):
                            processed.append(f"<0x{b:02X}>")
            chars = processed
        tokens = bpe_encode_segment(chars, ranks)
        tokens_out.extend(tokens)
    return tokens_out

def detokenize(tokens, tokenizer):
    # Detokenize tokens back to text
    out_chunks = []
    byte_buf = bytearray()
    def flush_bytes():
        if byte_buf:
            try:
                out_chunks.append(byte_buf.decode("utf-8", errors="strict"))
            except UnicodeDecodeError:
                out_chunks.append(byte_buf.decode("utf-8", errors="replace"))
            byte_buf.clear()

    for tok in tokens:
        if len(tok) == 6 and tok.startswith("<0x") and tok.endswith(">"):
            try:
                val = int(tok[3:5], 16)
                byte_buf.append(val)
            except Exception:
                flush_bytes()
                out_chunks.append(tok)
        else:
            flush_bytes()
            out_chunks.append(tok)
    flush_bytes()

    joined = "".join(out_chunks)
    return joined.replace(SPACE_MARK, " ").lstrip()

def save_vocab(vocab, rollno, vocab_size):
    # Save vocab to file
    fname = f"{rollno}_assignment2_sp_vocab_{vocab_size}.txt"
    with open(fname, "w", encoding="utf-8") as f:
        for token in vocab:
            f.write(token + "\n")

def save_tokens(tokens, rollno):
    # Save tokens to file
    fname = f"{rollno}_assignment2_sp_tokens.txt"
    with open(fname, "w", encoding="utf-8") as f:
        for tok in tokens:
            f.write(tok + "\n")

def save_detokenized(text, rollno):
    # Save detokenized text to file
    fname = f"{rollno}_assignment2_sp_detokenized.txt"
    with open(fname, "w", encoding="utf-8") as f:
        f.write(text)

if __name__ == "__main__":
    # Main script: train, tokenize, detokenize, save outputs
    # import time
    # start_time = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=str, required=True)
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--vocab_size", type=int, required=True)
    parser.add_argument("--recount_every", type=int, default=100)
    args = parser.parse_args()

    rollno = 220535
    train_text = load_training_data(args.train)
    train_text = normalize_text(train_text)
    vocab, tokenizer = train_sp_tokenizer(train_text, args.vocab_size, recount_every=args.recount_every)
    vocab_set = set(vocab)
    save_vocab(vocab, rollno, args.vocab_size)

    with open(args.input, "r", encoding="utf-8") as f:
        sample_text = normalize_text(f.read())
    tokens = tokenize(sample_text, tokenizer, vocab_set=vocab_set)
    save_tokens(tokens, rollno)

    detok_text = detokenize(tokens, tokenizer)
    # save_detokenized(detok_text, rollno)
    # end_time = time.time()
    # print(f"Total execution time: {end_time - start_time:.2f} seconds")
