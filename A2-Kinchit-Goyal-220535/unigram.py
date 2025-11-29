import argparse
import re
import math
from collections import defaultdict, Counter
from typing import Dict, List, Tuple

NEG_INF = -1e30

def logsumexp_list(vals):
    # Optimization: numerically stable log-sum-exp for probabilities
    if not vals:
        return NEG_INF
    m = max(vals)
    if m <= -1e29:
        return NEG_INF
    s = sum(math.exp(v - m) for v in vals)
    return m + math.log(s)

def load_training_data(train_path):
    # just read the file
    with open(train_path, "r", encoding="utf-8") as f:
        return f.read()

def _make_runs(text):
    runs = re.findall(r'\s+|\S+', text)
    run_counts = Counter(runs)
    return list(run_counts.keys()), run_counts

def _build_initial_candidates(runs, run_counts, max_sub_len=10, min_freq=1):
    # Optimization: build all substrings up to max_sub_len, count only those with enough frequency
    counts = defaultdict(int)
    for run in runs:
        freq = run_counts[run]
        n = len(run)
        for i in range(n):
            limit = min(max_sub_len, n - i)
            for l in range(1, limit + 1):
                s = run[i:i + l]
                counts[s] += freq
    all_chars = set("".join(runs))
    for ch in all_chars:
        counts[ch] = counts.get(ch, 0)
    filtered = {tok: cnt for tok, cnt in counts.items() if cnt >= min_freq or len(tok) == 1}
    return filtered

def _compute_expected_counts_and_likelihood(vocab_probs, runs_unique, run_counts, max_token_len):
    # Optimization: forward-backward for expected counts and likelihood
    token_logprob = {t: math.log(max(p, 1e-300)) for t, p in vocab_probs.items()}
    token_lengths = sorted(set(len(t) for t in vocab_probs))
    expected_counts = defaultdict(float)
    total_log_likelihood = 0.0

    for run in runs_unique:
        n = len(run)
        count_multiplier = run_counts[run]

        fwd = [NEG_INF] * (n + 1)
        fwd[0] = 0.0

        for i in range(n):
            for l in token_lengths:
                j = i + l
                if j > n:
                    break
                piece = run[i:j]
                if piece in token_logprob:
                    candidate = fwd[i] + token_logprob[piece]
                    fwd[j] = logsumexp_list([fwd[j], candidate])

        log_total = fwd[n]
        if log_total <= -1e29:
            log_total = -1e300

        total_log_likelihood += count_multiplier * log_total

        bwd = [NEG_INF] * (n + 1)
        bwd[n] = 0.0

        for i in range(n - 1, -1, -1):
            vals = []
            for l in token_lengths:
                j = i + l
                if j > n:
                    break
                piece = run[i:j]
                if piece in token_logprob:
                    vals.append(token_logprob[piece] + bwd[j])
            bwd[i] = logsumexp_list(vals) if vals else NEG_INF

        for i in range(n):
            for l in token_lengths:
                j = i + l
                if j > n:
                    break
                piece = run[i:j]
                if piece in token_logprob:
                    log_contrib = fwd[i] + token_logprob[piece] + bwd[j] - log_total
                    contrib = math.exp(log_contrib) if log_contrib > -1000 else 0.0
                    if contrib > 0.0:
                        expected_counts[piece] += contrib * count_multiplier

    return expected_counts, total_log_likelihood

def train_unigram_tokenizer(text: str, vocab_size: int) -> Tuple[List[str], Dict[str, float]]:
    # Unigram training loop
    max_sub_len = 10
    min_sub_freq = 1
    em_iters_per_prune = 2
    prune_keep_fraction = 0.9

    reserved_tokens = ["<unk>", "<s>", "</s>", "<pad>"]

    desired_total_vocab = vocab_size
    desired_token_count = max(0, desired_total_vocab - len(reserved_tokens))
    runs_unique, run_counts = _make_runs(text)
    cand_counts = _build_initial_candidates(runs_unique, run_counts, max_sub_len, min_sub_freq)
    single_chars = {c for run in runs_unique for c in run}

    for ch in single_chars:
        if ch not in cand_counts:
            cand_counts[ch] = 1

    items = sorted(cand_counts.items(), key=lambda x: -x[1])
    initial_tokens = [tok for tok, _ in items]
    for ch in single_chars:
        if ch not in initial_tokens:
            initial_tokens.append(ch)

    total_count = sum(cand_counts.get(tok, 1) for tok in initial_tokens)
    vocab_probs = {tok: max(cand_counts.get(tok, 1), 1e-6) / total_count for tok in initial_tokens}
    single_char_tokens = set(tok for tok in vocab_probs if len(tok) == 1)

    # Optimization: EM loop with periodic pruning to keep vocab size manageable
    while True:
        for _ in range(em_iters_per_prune):
            expected_counts, ll = _compute_expected_counts_and_likelihood(vocab_probs, runs_unique, run_counts, max_sub_len)
            total_exp = sum(expected_counts.values()) + 1e-12
            for t in list(vocab_probs.keys()):
                vocab_probs[t] = max(expected_counts.get(t, 0.0), 1e-12) / total_exp

        current_list = sorted(vocab_probs.keys(), key=lambda t: -vocab_probs[t])
        prune_candidates = [t for t in current_list if len(t) > 1]
        mandatory_count = len([t for t in current_list if len(t) == 1])
        current_non_reserved_count = len(current_list)

        if current_non_reserved_count <= desired_token_count:
            break

        expected_counts, ll = _compute_expected_counts_and_likelihood(vocab_probs, runs_unique, run_counts, max_sub_len)
        scores = [(expected_counts.get(t, 0.0), t) for t in prune_candidates]
        scores.sort(key=lambda x: x[0])
        num_pruneable = len(scores)

        if num_pruneable == 0:
            break

        keep_count = max(int(math.ceil(num_pruneable * prune_keep_fraction)), 1)
        if mandatory_count + keep_count > desired_token_count:
            keep_count = max(desired_token_count - mandatory_count, 0)

        top_keep = set([t for _, t in sorted(scores, key=lambda x: -x[0])[:keep_count]])
        new_vocab = set(single_char_tokens) | top_keep

        if set(vocab_probs.keys()) == new_vocab:
            break
        new_vocab_probs = {}
        total_mass = sum(vocab_probs.get(t, 1e-12) for t in new_vocab)

        for t in new_vocab:
            new_vocab_probs[t] = vocab_probs.get(t, 1e-12)
        vocab_probs = {t: (new_vocab_probs[t] / total_mass) for t in new_vocab}

    final_tokens_sorted = sorted(vocab_probs.items(), key=lambda x: -x[1])
    final_vocab = [tok for tok, _ in final_tokens_sorted]
    final_vocab_with_reserved = reserved_tokens + [t for t in final_vocab if t not in reserved_tokens]
    final_probs = {r: 1e-6 for r in reserved_tokens}

    for t, p in final_tokens_sorted:
        final_probs[t] = p
    s = sum(final_probs.values())

    for k in final_probs:
        final_probs[k] /= s
    return final_vocab_with_reserved[:desired_total_vocab], final_probs

def tokenize(text: str, tokenizer: Dict[str, float], max_token_len: int = 10) -> List[str]:
    # Optimization: Viterbi for best segmentation only
    runs = re.findall(r'\s+|\S+', text)
    token_logprob = {t: math.log(max(p, 1e-300)) for t, p in tokenizer.items()}
    token_lengths = sorted(set(len(t) for t in tokenizer))
    all_tokens = []

    for run in runs:
        n = len(run)
        best_log = [NEG_INF] * (n + 1)
        backptr = [-1] * (n + 1)
        best_log[0] = 0.0

        for i in range(n):
            for l in token_lengths:
                j = i + l
                if j > n:
                    break
                piece = run[i:j]
                if piece in token_logprob:
                    cand = best_log[i] + token_logprob[piece]
                    if cand > best_log[j]:
                        best_log[j] = cand
                        backptr[j] = i

        if best_log[n] <= -1e29:
            toks = list(run)
        else:
            toks = []
            idx = n
            while idx > 0:
                i = backptr[idx]
                if i is None or i < 0:
                    toks = list(run)
                    break
                toks.append(run[i:idx])
                idx = i
            toks.reverse()
        all_tokens.extend(toks)

    return all_tokens

def detokenize(tokens: List[str]) -> str:
    return "".join(tokens)

def save_vocab(vocab: List[str], rollno: str, vocab_size: int):
    fname = f"{rollno}_assignment2_unigram_vocab_{vocab_size}.txt"
    with open(fname, "w", encoding="utf-8") as f:
        for token in vocab:
            f.write(token + "\n")

def save_tokens(tokens: List[str], rollno: str):
    fname = f"{rollno}_assignment2_unigram_tokens.txt"
    with open(fname, "w", encoding="utf-8") as f:
        for tok in tokens:
            f.write(tok + "\n")

def save_detokenized(text: str, rollno: str):
    fname = f"{rollno}_assignment2_unigram_detokenized.txt"
    with open(fname, "w", encoding="utf-8") as f:
        f.write(text)

if __name__ == "__main__":
    # import time
    # start_time = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=str, required=True)
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--vocab_size", type=int, required=True)
    args = parser.parse_args()
    rollno = 220535
    train_text = load_training_data(args.train)
    vocab, tokenizer = train_unigram_tokenizer(train_text, args.vocab_size)
    save_vocab(vocab, rollno, args.vocab_size)
    with open(args.input, "r", encoding="utf-8") as f:
        sample_text = f.read()
    tokens = tokenize(sample_text, tokenizer)
    save_tokens(tokens, rollno)
    detok_text = detokenize(tokens)
    save_detokenized(detok_text, rollno)

    # end_time = time.time()
    # print("All done.")
    # print(f"Total execution time: {end_time - start_time:.2f} seconds")
