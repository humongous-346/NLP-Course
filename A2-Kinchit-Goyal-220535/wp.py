import argparse
import os

def load_training_data(train_path):
    with open(train_path, "r", encoding="utf-8") as f:
        return f.read()

def train_wordpiece_tokenizer(text, vocab_size):
    # WordPiece training using linked lists and local pair updates

    import re, math, heapq
    from collections import defaultdict

    RESERVED = ["<pad>", "<unk>", "<s>", "</s>"]

    # ---------- helpers ----------
    def words_from_text(t):
        return re.findall(r"\S+", t)

    def base_chars(words):
        chars = set()
        for w in words:
            chars.update(list(w))
        return chars

    def merged_token(left, right):
        # Merge two tokens, handling continuation prefix
        def raw(tok):
            return tok[2:] if tok.startswith("##") else tok
        prefix = "##" if left.startswith("##") else ""
        return prefix + raw(left) + raw(right)

    def safe_xlogx(x):
        return 0.0 if x <= 0 else x * math.log(x)

    def delta_log_likelihood(fa, fb, x, N):
        # Measures the gain in log-likelihood for merging a pair
        if x <= 0 or x > fa or x > fb or x >= N:
            return float("-inf")
        before = safe_xlogx(fa) + safe_xlogx(fb) - N * math.log(N)
        after = (
            safe_xlogx(fa - x)
            + safe_xlogx(fb - x)
            + safe_xlogx(x)
            - (N - x) * math.log(N - x)
        )
        return after - before

    # ---------- corpus as linked lists ----------
    class Node:
        __slots__ = ("tok", "prev", "next")
        def __init__(self, tok):
            self.tok = tok
            self.prev = None
            self.next = None

    def make_linked_list(tokens):
        head = None
        prev = None
        nodes = []
        for tok in tokens:
            node = Node(tok)
            if prev:
                prev.next = node
                node.prev = prev
            else:
                head = node
            prev = node
            nodes.append(node)
        return head, nodes

    # initial vocab
    words = words_from_text(text)
    chars = base_chars(words)

    vocab = list(RESERVED)
    for ch in sorted(chars):
        vocab.append(ch)
    for ch in sorted(chars):
        vocab.append("##" + ch)

    if len(vocab) > vocab_size:
        vocab = vocab[:vocab_size]

    vocab_set = set(vocab)

    # tokenize corpus into char-level WordPiece (IDs)
    def tokenize_word(word, vocab_set):
        return [word[0]] + ["##" + c for c in word[1:]]

    tokenized = [tokenize_word(w, vocab_set) for w in words]

    # build linked lists
    linked_corpus = []
    all_nodes = []
    for seq in tokenized:
        head, nodes = make_linked_list(seq)
        linked_corpus.append(head)
        all_nodes.extend(nodes)

    # token and pair freqs
    tok_freq = defaultdict(int)
    pair_occurrences = defaultdict(set)
    N = 0

    def register_pair(left, right, node):
        pair_occurrences[(left.tok, right.tok)].add(left)
    
    for node in all_nodes:
        tok_freq[node.tok] += 1
        N += 1
    for node in all_nodes:
        if node.next:
            register_pair(node, node.next, node)

    # heap of candidates
    heap = []
    def push_pair(a, b):
        # Optimization: Only push pairs with positive gain to heap
        occs = pair_occurrences.get((a, b))
        if not occs:
            return
        x = len(occs)
        gain = delta_log_likelihood(tok_freq[a], tok_freq[b], x, N)
        if gain > float("-inf"):
            heapq.heappush(heap, (-gain, merged_token(a, b), a, b))

    for (a, b) in list(pair_occurrences.keys()):
        push_pair(a, b)

    # ---------- merging loop ----------
    while len(vocab) < vocab_size and heap:
        # Optimization: Use heap to select best pair to merge
        gain, new_tok, a, b = heapq.heappop(heap)
        gain = -gain

        if new_tok in vocab_set:
            continue
        if gain <= 0:
            break

        occs = list(pair_occurrences.pop((a, b), []))
        if not occs:
            continue

        vocab.append(new_tok)
        vocab_set.add(new_tok)

        x = 0
        for left in occs:
            right = left.next
            if not right or left.tok != a or right.tok != b:
                continue
            # Optimization: Merge tokens in-place using linked list
            left.tok = new_tok
            left.next = right.next
            if right.next:
                right.next.prev = left
            tok_freq[a] -= 1
            tok_freq[b] -= 1
            tok_freq[new_tok] += 1
            N -= 1
            x += 1

            # Optimization: Only update pairs adjacent to merged token
            if left.prev:
                pair_occurrences[(left.prev.tok, new_tok)].add(left.prev)
                push_pair(left.prev.tok, new_tok)
            if left.next:
                pair_occurrences[(new_tok, left.next.tok)].add(left)
                push_pair(new_tok, left.next.tok)

        if x == 0:
            continue

    # ---------- tokenizer object as dict of functions ----------
    vocab_set_final = set(vocab)
    reserved_set = set(RESERVED)

    def wp_tokenize(text):
        # Tokenize text using learned vocab
        ws = words_from_text(text)
        toks = []
        for w in ws:
            toks.extend(tokenize_word(w, vocab_set_final))
        return toks

    def wp_detokenize(tokens):
        # Detokenize tokens back to text
        words_out = []
        cur = ""
        for tok in tokens:
            if tok in reserved_set:
                continue
            if tok.startswith("##"):
                cur += tok[2:]
            else:
                if cur:
                    words_out.append(cur)
                cur = tok
        if cur:
            words_out.append(cur)
        return " ".join(words_out)

    tokenizer = {"tokenize": wp_tokenize, "detokenize": wp_detokenize}
    return vocab, tokenizer



def save_vocab(vocab, rollno, vocab_size):
    # Save vocab to file
    fname = f"{rollno}_assignment2_wp_vocab_{vocab_size}.txt"
    with open(fname, "w", encoding="utf-8") as f:
        for token in vocab:
            f.write(token + "\n")
    print(f"Saved vocab -> {fname}")
    

def tokenize(text, tokenizer):
    # Tokenize text using WordPiece tokenizer
    return tokenizer["tokenize"](text)


def detokenize(tokens, tokenizer):
    # Detokenize tokens using WordPiece tokenizer
    return tokenizer["detokenize"](tokens)


def save_tokens(tokens, rollno):
    fname = f"{rollno}_assignment2_wp_tokens.txt"
    with open(fname, "w", encoding="utf-8") as f:
        for tok in tokens:
            f.write(tok + "\n")
    print(f"Saved tokens -> {fname}")

def save_detokenized(text, rollno):
    fname = f"{rollno}_assignment2_wp_detokenized.txt"
    with open(fname, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Saved detokenized text -> {fname}")
    

if __name__ == "__main__":
    # import time
    # start_time = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=str, required=True)
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--vocab_size", type=int, required=True)
    args = parser.parse_args()

    rollno = "220535"

    train_text = load_training_data(args.train)
    vocab, tokenizer = train_wordpiece_tokenizer(train_text, args.vocab_size)
    save_vocab(vocab, rollno, args.vocab_size)

    with open(args.input, "r", encoding="utf-8") as f:
        sample_text = f.read()
    tokens = tokenize(sample_text, tokenizer)
    save_tokens(tokens, rollno)

    detok_text = detokenize(tokens, tokenizer)
    save_detokenized(detok_text, rollno)
    # end_time = time.time()
    # print(f"Total execution time: {end_time - start_time:.2f} seconds")