"""
Data preparation for seq2seq NMT (PyTorch). Produces tokenized, truncated,
padded, saved datasets (train.pt / val.pt) ready for DataLoader.
"""

from __future__ import annotations
import argparse
import json
import os
import random
import re
import unicodedata
from functools import partial
from multiprocessing import Pool

import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from tqdm.auto import tqdm

def normalize_path(path):
    """
    Normalize file paths to work across Windows and Linux.
    """
    return os.path.normpath(path)

from wp_tokenizer import WP_Tokenizer 

def truncate_keep_specials(token_ids, max_len, eos_id):
    """
    Truncate token_ids to max_len while preserving the first token (assumed <s>)
    and ensuring eos_id is the final token.
    """
    if len(token_ids) <= max_len:
        if token_ids[-1] != eos_id:
            token_ids = token_ids[:-1] + [eos_id]
        return token_ids
    if max_len < 2:
        raise ValueError("max_len must be >= 2 to keep <s> and <eos>.")
    truncated = [token_ids[0]] + token_ids[1 : (max_len - 1)] + [eos_id]
    return truncated


def pad_right(seq, length, pad_id):
    if len(seq) >= length:
        return seq[:length]
    return seq + [pad_id] * (length - len(seq))

def normalize_unicode(text):
    return unicodedata.normalize('NFC', text)


def normalize_whitespace(text):
    """
    Replace multiple whitespaces with single space and strip leading/trailing spaces.
    """
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def normalize_punctuation(text):
    # single quotes variants -> apostrophe
    text = re.sub(r"[‘’‚‛′`]", "'", text)
    # double quotes variants -> "
    text = re.sub(r'[“”„‟″]', '"', text)
    # various dashes -> single hyphen
    text = re.sub(r"[‐-‒–—―]+", "-", text)
    # multi-dot -> ellipsis
    text = re.sub(r"\.{2,}", "...", text)
    # collapse repeated punctuation like "!!!" -> "!"
    text = re.sub(r"([!?])\1{1,}", r"\1", text)
    return text

def remove_html_tags(text):
    #Strip HTML/XML tags and common HTML entities.
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&nbsp;|&amp;|&lt;|&gt;|&quot;|&#\d+;", " ", text)
    return text

def remove_urls_and_emails(text):
    #Remove URLs and email addresses (replace with a space).
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", " ", text)
    return text

def remove_bracketed_content(text):
    #Remove bracketed asides often present in scraped corpora.
    text = re.sub(r"\[[^\]]+\]", " ", text)
    text = re.sub(r"\([^)]+\)", " ", text)
    text = re.sub(r"\{[^}]+\}", " ", text)
    return text

def remove_control_characters(text):
    """
    Remove control characters except newlines and tabs (which we normalize anyway).
    """
    return ''.join(char for char in text if not unicodedata.category(char).startswith('C') or char in '\n\t')


def normalize_indic_numerals(text):
    """
    Normalize Indic numerals to Arabic numerals for consistency.
    """
    bengali_to_arabic = str.maketrans('০১২৩৪৫৬৭৮৯', '0123456789')
    devanagari_to_arabic = str.maketrans('०१२३४५६७८९', '0123456789')
    
    text = text.translate(bengali_to_arabic)
    text = text.translate(devanagari_to_arabic)
    return text


def preprocess_text(text, is_source=True):

    if not text:
        return ""
    
    text = remove_html_tags(text)
    
    text = remove_urls_and_emails(text)

    text = remove_bracketed_content(text)
    
    text = remove_control_characters(text)
    
    text = normalize_unicode(text)
    
    text = normalize_whitespace(text)
    
    text = normalize_punctuation(text)
    
    if not is_source:
        text = normalize_indic_numerals(text)
    
    if is_source:
        text = text.lower()
    
    text = normalize_whitespace(text)    
    return text


def is_valid_pair(src, tgt, 
                  min_len=3, 
                  max_len_ratio=3.0,
                  max_word_len=50):
    """
    Filter out invalid sentence pairs based on quality heuristics.
    """
    if len(src) < min_len or len(tgt) < min_len:
        return False
    
    # Check if either is empty after stripping
    if not src.strip() or not tgt.strip():
        return False
    
    # Check for extremely long words (often indicates garbage/URLs)
    src_words = src.split()
    tgt_words = tgt.split()
    
    if not src_words or not tgt_words:
        return False
    
    if max(len(w) for w in src_words) > max_word_len:
        return False
    if max(len(w) for w in tgt_words) > max_word_len:
        return False
    
    src_word_count = len(src_words)
    tgt_word_count = len(tgt_words)
    
    # Minimum token count
    if src_word_count < 2 or tgt_word_count < 2:
        return False

    # Check length ratio based on word counts
    len_ratio = max(src_word_count, tgt_word_count) / max(min(src_word_count, tgt_word_count), 1)
    if len_ratio > max_len_ratio:
        return False
    
    # Check for excessive repetition (same character repeated many times)
    if re.search(r'(.)\1{10,}', src) or re.search(r'(.)\1{10,}', tgt):
        return False
    
    return True


def preprocess_pair(src, tgt):
    """
    Preprocess a sentence pair and validate.
    """
    src_clean = preprocess_text(src, is_source=True)
    tgt_clean = preprocess_text(tgt, is_source=False)
    
    if is_valid_pair(src_clean, tgt_clean):
        return src_clean, tgt_clean
    else:
        return None, None

_worker_tokenizer = None


def _init_worker(tokenizer_path):
    global _worker_tokenizer
    _worker_tokenizer = WP_Tokenizer(tokenizer_path)


def _tokenize_and_validate_worker(
    pair, 
    max_src_len, 
    max_tgt_len,
    max_token_len_ratio,
    min_tokens,
):
    global _worker_tokenizer
    if _worker_tokenizer is None:
        raise RuntimeError("Worker tokenizer not initialized. Use initializer in Pool.")

    src_text, tgt_text, orig_src, orig_tgt = pair

    src_ids = _worker_tokenizer.tokenize(src_text)
    tgt_ids = _worker_tokenizer.tokenize(tgt_text)

    # Count actual content tokens (excluding special tokens)
    src_token_count = len([t for t in src_ids if t not in [_worker_tokenizer.sos_id, _worker_tokenizer.eos_id, _worker_tokenizer.pad_id]])
    tgt_token_count = len([t for t in tgt_ids if t not in [_worker_tokenizer.sos_id, _worker_tokenizer.eos_id, _worker_tokenizer.pad_id]])
    
    # Minimum tokens check
    if src_token_count < min_tokens or tgt_token_count < min_tokens:
        return None
    
    # Token length ratio check
    token_ratio = max(src_token_count, tgt_token_count) / max(min(src_token_count, tgt_token_count), 1)
    if token_ratio > max_token_len_ratio:
        return None
    
    src_ids = truncate_keep_specials(src_ids, max_src_len, _worker_tokenizer.eos_id)
    tgt_ids = truncate_keep_specials(tgt_ids, max_tgt_len, _worker_tokenizer.eos_id)

    decoder_input_ids = tgt_ids[:-1]
    labels = tgt_ids[1:]

    return {
        "input_ids": src_ids,
        "decoder_input_ids": decoder_input_ids,
        "labels": labels,
        "src_len": len(src_ids),
        "tgt_len": len(decoder_input_ids),
        "original_src": orig_src,
        "original_tgt": orig_tgt,
        "preprocessed_src": src_text,
        "preprocessed_tgt": tgt_text,
        "src_token_count": src_token_count,
        "tgt_token_count": tgt_token_count,
    }

class TokenizedDataset(Dataset):
    """
    Loads pre-tokenized examples from a saved .pt file, or accepts a list during runtime.
    """

    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        return {
            "input_ids": ex["input_ids"],
            "decoder_input_ids": ex["decoder_input_ids"],
            "labels": ex["labels"],
            "src_len": ex.get("src_len", len(ex["input_ids"])),
            "tgt_len": ex.get("tgt_len", len(ex["decoder_input_ids"])),
        }


def collate_fn_factory(
    pad_id,
    max_src_len,
    max_tgt_len,
):
    """
    Returns a collate_fn that pads:
      - encoder input_ids -> max_src_len
      - decoder_input_ids & labels -> max_tgt_len - 1
    Labels' pad tokens are converted to -100 (ignore_index).
    """

    decoder_fixed_len = max_tgt_len - 1
    if decoder_fixed_len < 1:
        raise ValueError("max_tgt_len must be >= 2 (to allow at least one decoder token).")

    def collate_fn(batch):
        bsize = len(batch)

        input_ids_batch = torch.full((bsize, max_src_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bsize, max_src_len), dtype=torch.long)

        decoder_input_batch = torch.full((bsize, decoder_fixed_len), pad_id, dtype=torch.long)
        decoder_attention_mask = torch.zeros((bsize, decoder_fixed_len), dtype=torch.long)

        labels_batch = torch.full((bsize, decoder_fixed_len), -100, dtype=torch.long)  

        for i, ex in enumerate(batch):
            src = ex["input_ids"]
            dec_in = ex["decoder_input_ids"]
            lbl = ex["labels"]

            src_p = pad_right(src, max_src_len, pad_id)[:max_src_len]
            input_ids_batch[i] = torch.tensor(src_p, dtype=torch.long)
            attention_mask[i, : min(len(src), max_src_len)] = 1

            dec_p = pad_right(dec_in, decoder_fixed_len, pad_id)[:decoder_fixed_len]
            decoder_input_batch[i] = torch.tensor(dec_p, dtype=torch.long)
            decoder_attention_mask[i, : min(len(dec_in), decoder_fixed_len)] = 1

            lbl_p = pad_right(lbl, decoder_fixed_len, pad_id)[:decoder_fixed_len]
            lbl_tensor = torch.tensor(lbl_p, dtype=torch.long)
            lbl_tensor[lbl_tensor == pad_id] = -100
            labels_batch[i] = lbl_tensor

        batch_out = {
            "input_ids": input_ids_batch,
            "attention_mask": attention_mask,
            "decoder_input_ids": decoder_input_batch,
            "decoder_attention_mask": decoder_attention_mask,
            "labels": labels_batch,
        }
        return batch_out

    return collate_fn

class BucketBatchSampler(Sampler):

    def __init__(self, lengths, batch_size, shuffle=True):
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_samples = len(lengths)

        self.sorted_indices = sorted(range(self.num_samples), key=lambda i: lengths[i])

    def __iter__(self):
        batches = []
        for i in range(0, self.num_samples, self.batch_size):
            batch = self.sorted_indices[i : i + self.batch_size]
            batches.append(batch)

        if self.shuffle:
            random.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self):
        return (self.num_samples + self.batch_size - 1) // self.batch_size

class PrepConfig:
    def __init__(self, tokenizer_path, data_json_path, src_lang="English", tgt_lang="Bengali", 
                 train_key="Train", val_split=0.1, max_src_len=128, max_tgt_len=128,
                 out_dir="/working", num_workers=2, batch_size=32, seed=42, 
                 use_bucket=True, max_token_len_ratio=4.0, min_tokens=2):
        self.tokenizer_path = tokenizer_path
        self.data_json_path = data_json_path
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.train_key = train_key
        self.val_split = val_split
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len
        self.out_dir = out_dir
        self.num_workers = num_workers
        self.batch_size = batch_size
        self.seed = seed
        self.use_bucket = use_bucket
        self.max_token_len_ratio = max_token_len_ratio
        self.min_tokens = min_tokens


def build_and_save_datasets(cfg):
    cfg.out_dir = normalize_path(cfg.out_dir)
    cfg.tokenizer_path = normalize_path(cfg.tokenizer_path)
    cfg.data_json_path = normalize_path(cfg.data_json_path)

    os.makedirs(cfg.out_dir, exist_ok=True)
    random.seed(cfg.seed)
    torch.set_num_threads(max(1, cfg.num_workers))

    tokenizer = WP_Tokenizer(cfg.tokenizer_path)

    with open(cfg.data_json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    src_key = cfg.src_lang
    tgt_key = cfg.tgt_lang
    dataset_pairs = []

    compound_key = f"{cfg.src_lang}-{cfg.tgt_lang}"
    if compound_key in raw and cfg.train_key in raw[compound_key]:
        entries = raw[compound_key][cfg.train_key]
        for _id, item in entries.items():
            s = item.get("source", "").strip()
            t = item.get("target", "").strip()
            if s == "" or t == "":
                continue
            dataset_pairs.append((s, t))
    else:
        if isinstance(raw, list):
            for item in raw:
                s = item.get("source", "").strip()
                t = item.get("target", "").strip()
                if s == "" or t == "":
                    continue
                dataset_pairs.append((s, t))
        elif isinstance(raw, dict):
            # try top-level dict of pairs
            for k, item in raw.items():
                if isinstance(item, dict) and "source" in item and "target" in item:
                    s = item.get("source", "").strip()
                    t = item.get("target", "").strip()
                    if s == "" or t == "":
                        continue
                    dataset_pairs.append((s, t))

    if len(dataset_pairs) == 0:
        raise RuntimeError("No sentence pairs found in JSON. Check structure or provide a list of pairs.")

    print(f"PREPROCESSING PIPELINE (Enhanced with Token-Based Validation)")
    print(f"Found {len(dataset_pairs)} sentence pairs from raw data.")
    
    print(f"\nApplying text preprocessing:")
    preprocessed_pairs = []
    text_filter_count = 0
    
    for src, tgt in tqdm(dataset_pairs, desc="Text preprocessing"):
        src_clean, tgt_clean = preprocess_pair(src, tgt)
        if src_clean is not None and tgt_clean is not None:
            preprocessed_pairs.append((src_clean, tgt_clean, src, tgt))
        else:
            text_filter_count += 1
    
    print(f"\n Text preprocessing complete!")
    print(f"  - Valid pairs after text cleaning: {len(preprocessed_pairs)}")
    print(f"  - Filtered in text stage: {text_filter_count}")

    random.shuffle(preprocessed_pairs)
    split_idx = int(len(preprocessed_pairs) * (1.0 - cfg.val_split))
    train_pairs = preprocessed_pairs[:split_idx]
    val_pairs = preprocessed_pairs[split_idx:]

    print(f"Split: Train pairs: {len(train_pairs)}, Val pairs: {len(val_pairs)}")

    def tokenize_and_validate_pairs(pairs, out_path, split_name):
        print(f"TOKENIZATION & TOKEN-BASED VALIDATION ({split_name})")
        print(f"Processing {len(pairs)} pairs with {cfg.num_workers} workers...")
        print(f"Token validation criteria:")
        print(f"  - Minimum tokens per sentence: {cfg.min_tokens}")
        print(f"  - Maximum token length ratio: {cfg.max_token_len_ratio}")
        
        with Pool(processes=max(1, cfg.num_workers), initializer=_init_worker, initargs=(cfg.tokenizer_path,)) as pool:
            worker_fn = partial(
                _tokenize_and_validate_worker, 
                max_src_len=cfg.max_src_len, 
                max_tgt_len=cfg.max_tgt_len,
                max_token_len_ratio=cfg.max_token_len_ratio,
                min_tokens=cfg.min_tokens,
            )
            results = list(tqdm(pool.imap(worker_fn, pairs), total=len(pairs)))
        
        # Filter out None results (failed token validation)
        valid_results = [r for r in results if r is not None]
        token_filter_count = len(results) - len(valid_results)
        
        print(f"\n Tokenization complete for {split_name}!")
        print(f"  - Valid pairs after token validation: {len(valid_results)}")
        print(f"  - Filtered in token stage: {token_filter_count}")
        
        if valid_results:
            src_token_counts = [r["src_token_count"] for r in valid_results]
            tgt_token_counts = [r["tgt_token_count"] for r in valid_results]
            token_ratios = [max(s, t) / max(min(s, t), 1) for s, t in zip(src_token_counts, tgt_token_counts)]
            
            print(f"\n  Token statistics:")
            print(f"     Avg source tokens: {sum(src_token_counts) / len(src_token_counts):.1f}")
            print(f"    Avg target tokens: {sum(tgt_token_counts) / len(tgt_token_counts):.1f}")
            print(f"     Avg token ratio: {sum(token_ratios) / len(token_ratios):.2f}")
            print(f"    Max token ratio: {max(token_ratios):.2f}")
        
        examples_to_save = []
        for r in valid_results:
            examples_to_save.append({
                "input_ids": r["input_ids"],
                "decoder_input_ids": r["decoder_input_ids"],
                "labels": r["labels"],
                "src_len": r["src_len"],
                "tgt_len": r["tgt_len"],
            })
        torch.save(examples_to_save, out_path)
        
        src_lens = [r["src_len"] for r in valid_results]
        tgt_lens = [r["tgt_len"] for r in valid_results]
        return valid_results, src_lens, tgt_lens, token_filter_count

    train_out = os.path.join(cfg.out_dir, "train.pt")
    val_out = os.path.join(cfg.out_dir, "val.pt")

    train_examples, train_src_lens, train_tgt_lens, train_token_filtered = tokenize_and_validate_pairs(train_pairs, train_out, "TRAIN")
    val_examples, val_src_lens, val_tgt_lens, val_token_filtered = tokenize_and_validate_pairs(val_pairs, val_out, "VAL")

    total_filtered = text_filter_count + train_token_filtered + val_token_filtered
    
    meta = {
        "tokenizer_path": cfg.tokenizer_path,
        "max_src_len": cfg.max_src_len,
        "max_tgt_len": cfg.max_tgt_len,
        "pad_id": tokenizer.pad_id,
        "unk_id": tokenizer.unk_id,
        "sos_id": tokenizer.sos_id,
        "eos_id": tokenizer.eos_id,
        "preprocessing_applied": True,
        "token_validation_applied": True,
        "total_pairs_original": len(dataset_pairs),
        "total_pairs_after_text_preprocessing": len(preprocessed_pairs),
        "total_pairs_after_token_validation": len(train_examples) + len(val_examples),
        "filtered_text_stage": text_filter_count,
        "filtered_token_stage": train_token_filtered + val_token_filtered,
        "total_filtered": total_filtered,
        "max_token_len_ratio": cfg.max_token_len_ratio,
        "min_tokens": cfg.min_tokens,
    }
    meta_path = os.path.join(cfg.out_dir, "data_prep_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\nSaved tokenized datasets to {train_out} and {val_out}")
    print(f"Saved metadata to {meta_path}")
    
    # Final statistics
    print(f"FINAL STATISTICS")
    print(f"Original pairs: {len(dataset_pairs)}")
    print(f"After text preprocessing: {len(preprocessed_pairs)} ({text_filter_count} filtered)")
    print(f"After token validation: {len(train_examples) + len(val_examples)} ({train_token_filtered + val_token_filtered} filtered)")
    print(f"Total filtered: {total_filtered} ({total_filtered / len(dataset_pairs) * 100:.1f}%)")
    print(f"\nTraining examples: {len(train_examples)}")
    print(f"Validation examples: {len(val_examples)}")
    print(f"Avg source length (tokens): {sum(train_src_lens) / len(train_src_lens):.1f}")
    print(f"Avg target length (tokens): {sum(train_tgt_lens) / len(train_tgt_lens):.1f}")

def make_dataloader(
    tokenized_pt_path,
    meta_json_path,
    batch_size,
    num_workers=2,
    shuffle=False,
    use_bucket=True,
):
    tokenized_pt_path = normalize_path(tokenized_pt_path)
    meta_json_path = normalize_path(meta_json_path)

    examples = torch.load(tokenized_pt_path)
    with open(meta_json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    pad_id = meta["pad_id"]
    max_src_len = meta["max_src_len"]
    max_tgt_len = meta["max_tgt_len"]

    dataset = TokenizedDataset(examples)
    collate_fn = collate_fn_factory(pad_id, max_src_len, max_tgt_len)

    prefetch = 2 if num_workers > 0 else None
    persistent = num_workers > 0
    
    if use_bucket:
        lengths = [ex.get("src_len", len(ex["input_ids"])) for ex in examples]
        batch_sampler = BucketBatchSampler(lengths, batch_size=batch_size, shuffle=shuffle)
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            collate_fn=collate_fn,
            num_workers=num_workers,
            pin_memory=True,
            prefetch_factor=prefetch,
            persistent_workers=persistent,
        )
    else:
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
            prefetch_factor=prefetch,
            persistent_workers=persistent,
        )

def main():
    parser = argparse.ArgumentParser(description="Prepare tokenized NMT dataset for PyTorch training.")
    parser.add_argument("--tokenizer-path", required=True, help="Path to WP tokenizer JSON (wp_tokenizer.json)")
    parser.add_argument("--data-json", required=True, help="Path to train_data1.json (raw dataset)")
    parser.add_argument("--out-dir", default=normalize_path("/working"), help="Output dir for train.pt / val.pt / meta")
    parser.add_argument("--src-lang", type=str, default="English", help="Source language name in compound key, e.g., 'English'")
    parser.add_argument("--tgt-lang", type=str, default="Bengali", help="Target language name in compound key, e.g., 'Bengali' or 'Hindi'")
    parser.add_argument("--max-src-len", type=int, default=128)
    parser.add_argument("--max-tgt-len", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-bucket", action="store_true", help="Enable length-based bucketing sampler")
    parser.add_argument("--max-token-ratio", type=float, default=4.0, help="Maximum token length ratio for filtering")
    parser.add_argument("--min-tokens", type=int, default=2, help="Minimum number of tokens per sentence")
    args = parser.parse_args()

    cfg = PrepConfig(
        tokenizer_path=normalize_path(args.tokenizer_path),
        data_json_path=normalize_path(args.data_json),
        src_lang=args.src_lang,
        tgt_lang=args.tgt_lang,
        max_src_len=args.max_src_len,
        max_tgt_len=args.max_tgt_len,
        out_dir=normalize_path(args.out_dir),
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        val_split=args.val_split,
        seed=args.seed,
        use_bucket=args.use_bucket,
        max_token_len_ratio=args.max_token_ratio,
        min_tokens=args.min_tokens,
    )
    build_and_save_datasets(cfg)


if __name__ == "__main__":
    main()