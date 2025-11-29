#WorpdPiece Tokenizer training script as adapted from Assignment 2.

import argparse
import collections
import heapq
import math
import os
import re
import time
import json

def build_training_text_from_json(json_path, output_txt_path):
    """
    Create a unified training text file from the provided dataset JSON.
    """
    with open(json_path, 'r', encoding='utf-8') as file:
        data = json.load(file)

    out_dir = os.path.dirname(output_txt_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    count = 0
    print(f"Creating combined training file at '{output_txt_path}' from '{json_path}'...")
    with open(output_txt_path, 'w', encoding='utf-8') as out_f:
        if "English-Hindi" in data and "Train" in data["English-Hindi"]:
            for _, entry_data in data["English-Hindi"]["Train"].items():
                out_f.write(entry_data.get("source", "") + '\n')
                out_f.write(entry_data.get("target", "") + '\n')
                count += 2

        if "English-Bengali" in data and "Train" in data["English-Bengali"]:
            for _, entry_data in data["English-Bengali"]["Train"].items():
                out_f.write(entry_data.get("source", "") + '\n')
                out_f.write(entry_data.get("target", "") + '\n')
                count += 2

    print(f"Done. Wrote {count} total sentences to {output_txt_path}.")
    return count

special_tokens = ['<pad>', '<unk>', '<s>', '</s>']

def pre_tokenize(text):
    """
    Splits text into a sequence of words, punctuation, and special tokens.
    We handle special tokens as exceptions to the category-based splitting.
    Category based pretokenization ensures that the bpe algorithm also works on encrypted texts containing very long sentences without taking much RAM
    Example: 
    Input: "Hello, world!<s>"
    Output: ["Hello", ", ", "world", "!", "<s>"]
    """
    if not text:
        return []

    # This regex pattern finds all special tokens in the text.
    special_token_pattern = re.compile('|'.join(re.escape(token) for token in special_tokens))
    
    # Split the text based on these special tokens, keeping them in the list.
    segments = special_token_pattern.split(text)
    special_tokens_found = special_token_pattern.findall(text)
    
    rebuilt_segments = []
    # Interleave the special tokens back into the list.
    for i, seg in enumerate(segments):
        rebuilt_segments.append(seg)
        if i < len(special_tokens_found):
            rebuilt_segments.append(special_tokens_found[i])
    
    final_tokens = []
    for segment in rebuilt_segments:
        if segment in special_tokens:
            final_tokens.append(segment)
            continue
        
        # For all other segments, apply the original category-based splitting logic.
        if not segment:
            continue
        
        current_chunk = ""
        current_category = None

        def get_category(char):
            if char.isalpha(): return 'L'
            if char.isnumeric(): return 'N'
            if char.isspace(): return 'Z'
            return 'P'

        for char in segment:
            category = get_category(char)
            if category == 'Z':
                if current_chunk:
                    final_tokens.append(current_chunk)
                final_tokens.append(char)
                current_chunk = ""
                current_category = None
                continue
            if not current_chunk:
                current_chunk = char
                current_category = category
            elif category == current_category:
                current_chunk += char
            else:
                final_tokens.append(current_chunk)
                current_chunk = char
                current_category = category
        if current_chunk:
            final_tokens.append(current_chunk)

    return final_tokens

def preprocess_text(text, special_tokens_local=special_tokens):
    """Pads special tokens with spaces to ensure they are treated as whole words."""
    processed_text = text
    for token in special_tokens_local:
        processed_text = processed_text.replace(token, f' {token} ')
    return processed_text

def count_word_frequencies_stream(train_path, min_freq=1, keep_top_k=50000):
    """
    Counts word frequencies by streaming a file line-by-line.

    This avoids loading the entire training corpus into memory. It can also
    filter for common words, which speeds up training and saves memory by
    focusing the WP algorithm on a more manageable vocabulary.
    """
    counter = collections.Counter()
    special_set = set(special_tokens)
    all_chars = set()

    with open(train_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = preprocess_text(line)
            for w in pre_tokenize(line):
                if w.isspace():
                    all_chars.update(w)  # still collect whitespace chars
                    continue
                if w in special_set:
                    continue
                counter[w] += 1
                all_chars.update(w)  # collect every character seen

    # Filter by min_freq and keep_top_k
    if min_freq > 1:
        counter = collections.Counter({w: c for w, c in counter.items() if c >= min_freq})
    if keep_top_k is not None and keep_top_k > 0:
        most = counter.most_common(keep_top_k)
        counter = collections.Counter(dict(most))

    return counter, all_chars


def build_initial_tokenization(word_freqs, all_chars):
    """
    Creates the initial vocab from all unique characters and prepares the starting
    tokenization for each word. Every word is first split into its characters.
    e.g., 'hello' -> ['h', '##e', '##l', '##l', '##o']
    """
    special_set = set(special_tokens)

    chars = sorted(all_chars)

    id_to_token = list(special_tokens)
    for c in chars:
        id_to_token.append(c)
    for c in chars:
        id_to_token.append("##" + c)

    token_to_id = {t: i for i, t in enumerate(id_to_token)}

    tokenized_words = {}
    for w in word_freqs:
        if not w or w.isspace() or w in special_set:
            continue
        # First char is normal, rest are prefixed with '##'
        tokens = [token_to_id[w[0]]]
        for ch in w[1:]:
            tokens.append(token_to_id["##" + ch])
        tokenized_words[w] = tokens

    return id_to_token, token_to_id, tokenized_words


def compute_pair_and_token_freqs(tokenized_words, word_freqs):
    """
    Calculates the frequency of adjacent token pairs and individual tokens.
    This is what is needed to decide which pair to merge next.
    """
    pair_freqs = collections.Counter()
    token_freqs = collections.Counter()
    total_tokens = 0
    for w, tokens in tokenized_words.items():
        freq = word_freqs.get(w,0)
        total_tokens += len(tokens) * freq
        for t in tokens:
            token_freqs[t] += freq
        for i in range(len(tokens)-1):
            pair = (tokens[i], tokens[i+1])
            pair_freqs[pair] += freq
    return pair_freqs, token_freqs, total_tokens

def calculate_delta_l(pair_freq, token_freqs, total_tokens, a_id, b_id):
    """Calculates the log-likelihood score for merging a pair. Higher is better."""
    f_new = pair_freq
    f_a = token_freqs.get(a_id, 0)
    f_b = token_freqs.get(b_id, 0)
    if total_tokens <= 0 or f_new <= 0:
        return float('-inf')
    # same formula as original
    delta_l = (f_new - (f_a + f_b)) * math.log(f_new / total_tokens)
    return delta_l

def merge_pair_inplace(tokenized_words, a_id, b_id, new_id):
    """
    Merges a pair of tokens (a, b) into a new token (new_id) everywhere it appears.
    This is done in-place to save memory.
    """
    for w, toks in tokenized_words.items():
        i = 0
        tlist = toks
        while i < len(tlist)-1:
            if tlist[i] == a_id and tlist[i+1] == b_id:
                # replace slice [i,i+2) with new_id
                tlist[i:i+2] = [new_id]
                # continue from next position (don't increment i: next element now at i)
            else:
                i += 1


def train_wp_tokenizer(train_path, vocab_size, keep_top_k=20000, min_freq=2, batch_size=100, verbose=False):
    """
    The main training loop. Iteratively finds the best pairs to merge based on
    log-likelihood, merges them, and repeats until the target vocab size is
    reached. Merges are done in batches for efficiency.
    """
    if vocab_size < len(special_tokens) + 1:
        raise ValueError("vocab_size too small")
    if verbose: print("Counting word frequencies (streaming)...")
    word_freqs, all_chars = count_word_frequencies_stream(
        train_path, min_freq=min_freq, keep_top_k=keep_top_k
    )
    if verbose: print(f"Unique words kept: {len(word_freqs)}  (top_k={keep_top_k}, min_freq={min_freq})")
    id_to_token, token_to_id, tokenized_words = build_initial_tokenization(word_freqs, all_chars)
    vocab = list(id_to_token)  
    merges_needed = vocab_size - len(vocab)
    if merges_needed <= 0:
        if verbose: print("Requested vocab size already satisfied by initial tokens.")
        vocab_map = {t:i for i,t in enumerate(vocab)}
        tokenizer = {
            "vocab": vocab_map,
            "id_to_vocab": {i:t for t,i in vocab_map.items()},
            "vocab_list": vocab
        }
        return vocab, tokenizer
    
    merges_done = 0
    iteration = 0
    # Main loop: perform batches of merges
    while merges_done < merges_needed:
        iteration += 1
        if verbose: print(f"\nIteration {iteration}: computing pair frequencies...")
        pair_freqs, token_freqs, total_tokens = compute_pair_and_token_freqs(tokenized_words, word_freqs)
        if not pair_freqs:
            if verbose: print("No pairs left to merge.")
            break
        if verbose: print(f"Pairs: {len(pair_freqs)}  tokens total estimate: {total_tokens}")
        # build a list of (score, (a,b)) for top selection
        # Use heap to extract top-K efficiently without sorting entire list if very large
        heap = []
        for pair, freq in pair_freqs.items():
            a_id, b_id = pair
            score = calculate_delta_l(freq, token_freqs, total_tokens, a_id, b_id)
            heap.append((score, pair))
        # Select top candidates
        top_k = min(batch_size, len(heap), merges_needed - merges_done)
        top_pairs = heapq.nlargest(top_k, heap, key=lambda x: x[0])
        if not top_pairs:
            if verbose: print("No beneficial pairs found.")
            break
        # Apply merges sequentially (within the batch)
        for score, pair in top_pairs:
            if merges_done >= merges_needed:
                break
            a_id, b_id = pair
            # Create new token string following WordPiece-like rules
            token_a = id_to_token[a_id]
            token_b = id_to_token[b_id]
            if token_a.startswith('##') and token_b.startswith('##'):
                new_token = token_a + token_b[2:]
            elif token_a.startswith('##'):
                new_token = token_a + token_b
            elif token_b.startswith('##'):
                new_token = token_a + token_b[2:]
            else:
                new_token = token_a + token_b
            # Avoid duplicates (very rare)
            if new_token in token_to_id:
                new_id = token_to_id[new_token]
            else:
                new_id = len(id_to_token)
                id_to_token.append(new_token)
                token_to_id[new_token] = new_id
                vocab.append(new_token)
            # Merge in tokenized words in-place
            merge_pair_inplace(tokenized_words, a_id, b_id, new_id)
            merges_done += 1
            if verbose and (merges_done % 10 == 0 or merges_done == merges_needed):
                print(f"  Merges done: {merges_done}/{merges_needed} (New token: {new_token})")
                
    # Finalize tokenizer dict
    vocab_map = {token: i for i, token in enumerate(vocab)}
    tokenizer = {
        "vocab": vocab_map,
        "id_to_vocab": {i:t for t,i in vocab_map.items()},
        "vocab_list": vocab
    }
    if verbose: print(f"\nTraining finished. Final vocab size: {len(vocab)}  (merges_done={merges_done})")
    return vocab, tokenizer

def greedy_tokenize_word(word, vocab_set):
    """
    Tokenizes a single word by finding the longest possible subword from the
    start of the word that is in the vocabulary.
    """
    if not word:
        return []
    tokens = []
    start = 0
    L = len(word)
    while start < L:
        # Find the longest match starting from `start`.
        end = L
        found = False
        while end > start:
            subword = word[start:end]
            if start == 0:
                candidate = subword
            else:
                candidate = f"##{subword}"
            if candidate in vocab_set:
                tokens.append(candidate)
                start = end
                found = True
                break
            end -= 1
        if not found:
            single = word[start:start+1]
            if start == 0:
                candidate = single
            else:
                candidate = f"##{single}"
            if candidate in vocab_set:
                tokens.append(candidate)
            else:
                # Fallback to <unk> if even a single character isn't in vocab
                tokens.append("<unk>" if start == 0 else "##<unk>")
            start += 1
    return tokens

def tokenize(input_path, tokenizer, out_tokens_path, verbose=False):
    """
    Tokenizes a whole file line-by-line and writes the output tokens to
    another file. This is memory-efficient for large input files like the ones given for training.
    """
    vocab_set = set(tokenizer["vocab_list"])
    special_set = set(special_tokens)
    final_tokens = []
    with open(input_path, 'r', encoding='utf-8') as fin, open(out_tokens_path, 'w', encoding='utf-8') as fout:
        for line in fin:
            line = preprocess_text(line)
            for w in pre_tokenize(line):
                if w in special_set:
                    fout.write(w + "\n")
                    final_tokens.append(w)
                    continue
                if w.isspace():
                    fout.write(w + "\n")
                    final_tokens.append(w)
                    continue
                word_tokens = greedy_tokenize_word(w, vocab_set)
                for t in word_tokens:
                    fout.write(t + "\n")
                final_tokens.extend(word_tokens)
    if verbose: print(f"Tokenization complete. Tokens saved to {out_tokens_path}")
    return final_tokens

def save_detokenized(text, rollno):
    fname = f"{rollno}_assignment2_wp_detokenized.txt"
    with open(fname, "w", encoding="utf-8") as f:
        f.write(text)

def detokenize(tokens, tokenizer):
    """
    Converts a list of tokens back into a single string. It handles merging
    subwords prefixed with '##' and preserves spaces.
    """
    special_set = set(special_tokens)
    out_parts = []
    current_word = ""

    for tok in tokens:
        # whitespace
        if tok.isspace():
            if current_word:
                out_parts.append(current_word)
                current_word = ""
            out_parts.append(tok)
            continue

        # special tokens
        if tok in special_set or tok == "<unk>" or tok == "##<unk>":
            if current_word:
                out_parts.append(current_word)
                current_word = ""
            out_parts.append("<unk>" if "unk" in tok else tok)
            continue

        # wordpiece logic
        if tok.startswith("##"):
            current_word += tok[2:]
        else:
            if current_word:
                out_parts.append(current_word)
            current_word = tok

    if current_word:
        out_parts.append(current_word)

    return "".join(out_parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a WordPiece Tokenizer and save to JSON.")
    
    parser.add_argument("--vocab_size", type=int, required=True, 
                        help="Target vocabulary size.")
    parser.add_argument("--train_file", type=str, required=True, 
                        help="Path to training data. If a .txt file, it will be used directly. If a .json file, it will be converted into a merged training .txt first.")
    parser.add_argument("--save_path", type=str, required=True, 
                        help="Path to save the output tokenizer JSON file.")
    parser.add_argument("--verbose", action='store_true', 
                        help="Enable verbose logging during training.")
    parser.add_argument("--train_text_out", type=str, default=None,
                        help="Optional path to write the merged training text when --train_file points to a dataset JSON.")
    
    # --- Optional training parameters from your WP script ---
    parser.add_argument("--keep_top_k", type=int, default=50000, 
                        help="Keep top K most frequent words for training. (default: 50000)")
    parser.add_argument("--min_freq", type=int, default=3, 
                        help="Minimum word frequency to be included. (default: 3)")
    parser.add_argument("--batch_size", type=int, default=200, 
                        help="Number of merges to perform in each batch. (default: 200)")

    args = parser.parse_args()

    # Determine the actual training text path (convert JSON if needed)
    train_input = args.train_file
    if train_input.lower().endswith('.json'):
        # Derive default output if not provided
        if args.train_text_out:
            merged_txt = args.train_text_out
        else:
            base, _ = os.path.splitext(train_input)
            merged_txt = base + "_wp.txt"
        # Build merged training text file
        build_training_text_from_json(train_input, merged_txt)
        train_text_path = merged_txt
    else:
        train_text_path = train_input

    print(f"Starting WordPiece Tokenizer Training on '{train_text_path}'...")
    print(f"Target vocab size: {args.vocab_size}")

    t_total_start = time.time()
    
    # Call the training function with all arguments
    vocab_list, tokenizer_data = train_wp_tokenizer(
        train_path=train_text_path,
        vocab_size=args.vocab_size,
        keep_top_k=args.keep_top_k,
        min_freq=args.min_freq,
        batch_size=args.batch_size,
        verbose=args.verbose
    )
    
    t_train_end = time.time()
    print(f"\nTraining completed in {t_train_end - t_total_start:.2f} seconds.")

    try:
        print(f"Saving tokenizer state to '{args.save_path}'...")
        save_dir = os.path.dirname(args.save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        with open(args.save_path, 'w', encoding='utf-8') as f:
            json.dump(tokenizer_data, f, ensure_ascii=False, indent=2)
        print("Save successful.")
    
    except Exception as e:
        print(f"Error saving tokenizer to JSON: {e}")

    print(" WordPiece Training Script Finished ")