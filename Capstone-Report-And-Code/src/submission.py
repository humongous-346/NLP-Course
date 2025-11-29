from __future__ import annotations
import argparse
import json
from pathlib import Path
import os

import torch
from torch.utils.data import DataLoader, Dataset
import pandas as pd
from tqdm.auto import tqdm

from model import Seq2SeqTransformer
from wp_tokenizer import WP_Tokenizer

from data_prep import preprocess_text

def normalize_path(path):
    """
    Normalize file paths to work across Windows(local) and Linux(Kaggle environment).
    """
    return os.path.normpath(path)


def collate_src_only(batch):
    input_ids_list = [ex["input_ids"] for ex in batch]
    input_ids_tensor = torch.tensor(input_ids_list, dtype=torch.long)
    return {"input_ids": input_ids_tensor, "src_len": torch.tensor([ex["src_len"] for ex in batch], dtype=torch.long)}


class SrcOnlyDataset(Dataset):
    def __init__(self, tokenized_inputs):
        self.inputs = tokenized_inputs

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return {"input_ids": self.inputs[idx], "src_len": len(self.inputs[idx])}


def pad_right_seq(seq, length, pad_id):
    if len(seq) >= length:
        return seq[:length]
    return seq + [pad_id] * (length - len(seq))


def summarize_state_dict(sd, top_n=20):
    keys = list(sd.keys())
    print(f"State dict has {len(keys)} keys. Showing first {min(top_n, len(keys))}:")
    for k in keys[:top_n]:
        v = sd[k]
        try:
            print(f"  {k} -> {tuple(v.shape)}")
        except Exception:
            print(f"  {k} -> (type: {type(v)})")


def infer_transformer_params_from_state(sd):
    keys = list(sd.keys())
    has_transformer = any(k.startswith("transformer.") for k in keys)
    if not has_transformer:
        return None

    d_model = None
    src_vocab = None
    tgt_vocab = None

    for k in keys:
        if k.endswith("src_tok_emb.weight"):
            w = sd[k]
            if len(w.shape) == 2:
                src_vocab = w.shape[0]
                d_model = w.shape[1]
            break
    
    for k in keys:
        if k.endswith("tgt_tok_emb.weight"):
            w = sd[k]
            if len(w.shape) == 2:
                tgt_vocab = w.shape[0]
                if d_model is None:
                    d_model = w.shape[1]
            break
    
    if tgt_vocab is None or d_model is None:
        for k in keys:
            if k.endswith("generator.weight"):
                w = sd[k]
                if len(w.shape) == 2:
                    if tgt_vocab is None:
                        tgt_vocab = w.shape[0]
                    if d_model is None:
                        d_model = w.shape[1]
                    break

    import re
    enc_idxs = set()
    dec_idxs = set()
    for k in keys:
        m1 = re.match(r"transformer\.encoder\.layers\.(\d+)\.", k)
        m2 = re.match(r"transformer\.decoder\.layers\.(\d+)\.", k)
        if m1:
            enc_idxs.add(int(m1.group(1)))
        if m2:
            dec_idxs.add(int(m2.group(1)))
    num_enc = max(enc_idxs) + 1 if enc_idxs else None
    num_dec = max(dec_idxs) + 1 if dec_idxs else None

    dim_feedforward = None
    for k in keys:
        if k.endswith("linear1.weight") and k.startswith("transformer.encoder.layers."):
            w = sd[k]
            if len(w.shape) == 2:
                dim_feedforward = w.shape[0]
                break
    if dim_feedforward is None:
        for k in keys:
            if k.endswith("linear1.weight") and k.startswith("transformer.decoder.layers."):
                w = sd[k]
                if len(w.shape) == 2:
                    dim_feedforward = w.shape[0]
                    break

    nhead = 8
    if d_model:
        if d_model % nhead != 0:
            found = None
            for h in range(16, 0, -1):
                if d_model % h == 0:
                    found = h
                    break
            if found:
                nhead = found
            else:
                nhead = 1

    inferred = {
        "d_model": d_model,
        "src_vocab_size": src_vocab,
        "tgt_vocab_size": tgt_vocab,
        "num_encoder_layers": num_enc,
        "num_decoder_layers": num_dec,
        "nhead": nhead,
        "dim_feedforward": dim_feedforward,
    }
    return inferred


def detokenize_ids(ids, tokenizer, sos_id, eos_id, pad_id):
    if not isinstance(ids, list):
        ids = list(ids)
    if len(ids) > 0 and ids[0] == sos_id:
        ids = ids[1:]
    if eos_id in ids:
        idx = ids.index(eos_id)
        ids = ids[:idx]
    ids = [i for i in ids if i != pad_id]
    try:
        return tokenizer.detokenize(ids)
    except Exception:
        return " ".join(str(i) for i in ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--codabench-json", required=True)
    parser.add_argument("--out", default=normalize_path("submission_bengali.csv"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-src-len", type=int, default=128)
    parser.add_argument("--max-tgt-len", type=int, default=128)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--compound-key",
        type=str,
        default="English-Bengali",
        help="Top-level language key in the codabench JSON",
    )
    parser.add_argument("--beam-size", type=int, default=5, help="Beam size for beam search (default: 5)")
    parser.add_argument("--length-penalty", type=float, default=0.6, help="Length penalty for beam search (default: 0.6)")
    parser.add_argument("--use-greedy", action="store_true", help="Use greedy decoding instead of beam search")
    parser.add_argument("--compile", action="store_true", help="Use torch.compile for faster inference")
    args = parser.parse_args()

    args.checkpoint = normalize_path(args.checkpoint)
    args.tokenizer = normalize_path(args.tokenizer)
    args.codabench_json = normalize_path(args.codabench_json)
    args.out = normalize_path(args.out)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")

    print("Loading tokenizer...")
    tokenizer = WP_Tokenizer(args.tokenizer)
    pad_id = tokenizer.pad_id
    sos_id = tokenizer.sos_id
    eos_id = tokenizer.eos_id

    ckpt_path = Path(args.checkpoint)
    assert ckpt_path.exists(), "checkpoint not found"
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    state = ckpt.get("model_state", ckpt) if isinstance(ckpt, dict) else ckpt
    if not isinstance(state, dict):
        print("Checkpoint content:", type(ckpt))
        raise RuntimeError("Unexpected checkpoint format.")

    print("Checkpoint loaded. Inspecting state_dict keys...")
    summarize_state_dict(state, top_n=50)
    inferred = infer_transformer_params_from_state(state)
    if inferred is None:
        print("Top-level checkpoint keys (sample):")
        for i, k in enumerate(list(ckpt.keys())[:50]):
            print(f"  {i+1:03d}. {k}")
        return

    print("\nInferred transformer params from checkpoint:")
    for k, v in inferred.items():
        print(f"  {k}: {v}")

    d_model = inferred["d_model"]
    src_vocab = inferred["src_vocab_size"]
    tgt_vocab = inferred["tgt_vocab_size"] or inferred["src_vocab_size"]  
    enc_layers = inferred["num_encoder_layers"]
    dec_layers = inferred["num_decoder_layers"]
    nhead = inferred["nhead"]
    inferred_ff = inferred.get("dim_feedforward")
    
    if any(v is None for v in [d_model, src_vocab, tgt_vocab, enc_layers, dec_layers, nhead]):
        print("\nCould not infer all required parameters from checkpoint.")
        return

    if d_model % nhead != 0:
        for h in (8, 4, 2, 1):
            if d_model % h == 0:
                nhead = h
                break

    if inferred_ff is not None:
        dim_feedforward = inferred_ff
    else:
        dim_feedforward = 4 * d_model

    print(f"Reconstructing Seq2SeqTransformer with: d_model={d_model}, nhead={nhead}, enc={enc_layers}, dec={dec_layers}, ffn={dim_feedforward}")
    model = Seq2SeqTransformer(
        src_vocab_size=src_vocab,
        tgt_vocab_size=tgt_vocab,
        d_model=d_model,
        nhead=nhead,
        num_encoder_layers=enc_layers,
        num_decoder_layers=dec_layers,
        dim_feedforward=dim_feedforward,
        dropout=0.1,
        max_src_len=args.max_src_len,
        max_tgt_len=args.max_tgt_len,
        pad_idx=pad_id,
    )

    try:
        model.load_state_dict(state)
    except Exception as e:
        print("\nFailed to load state_dict into inferred transformer model. Error:")
        print(e)
        return

    model.to(device)
    model.eval()
    
    if args.compile and hasattr(torch, 'compile'):
        print("Compiling model with torch.compile for faster inference...")
        try:
            model = torch.compile(model, mode='reduce-overhead')
            print("Model compiled successfully.")
        except Exception as e:
            print(f"Warning: Model compilation failed: {e}")
            print("Continuing without compilation.")
    
    print("Model reconstructed and weights loaded successfully.")

    with open(args.codabench_json, "r", encoding="utf-8") as f:
        codabench = json.load(f)

    compound_key = args.compound_key
    if compound_key in codabench :
        if "Validation" in codabench[compound_key]:
            entries = codabench[compound_key]["Validation"]
        elif "Test" in codabench[compound_key]:
            entries = codabench[compound_key]["Test"]
        ids = list(entries.keys())
        src_texts = []
        for k in ids:
            s = entries[k].get("source", "")
            if isinstance(s, list):
                s = s[0] if len(s) > 0 else ""
            src_texts.append(s)
    elif isinstance(codabench, list):
        ids = [str(i) for i in range(len(codabench))]
        src_texts = []
        for item in codabench:
            s = item.get("source", "")
            if isinstance(s, list):
                s = s[0] if len(s) > 0 else ""
            src_texts.append(s)
    else:
        raise RuntimeError("Unexpected codabench JSON shape.")

    print(f"IDs found: {len(ids)}; source sentences found: {len(src_texts)}")

    print(f"Found {len(src_texts)} codabench source sentences. Tokenizing...")
    
    if preprocess_text is not None:
        print("Applying preprocessing to test data (same as training)...")
        src_texts = [preprocess_text(s, is_source=True) for s in src_texts]
    
    model_src_vocab = src_vocab
    tokenizer_vocab_size = tokenizer.vocab_size
    print(f"Model src_vocab_size: {model_src_vocab}, Tokenizer vocab_size: {tokenizer_vocab_size}")
    print(f"Special tokens - pad_id: {pad_id}, sos_id: {sos_id}, eos_id: {eos_id}")
    
    special_tokens_ok = all(t < model_src_vocab for t in [pad_id, sos_id, eos_id])    
    if tokenizer_vocab_size != model_src_vocab:
        print(f"\n WARNING: Tokenizer vocab size ({tokenizer_vocab_size}) != Model vocab size ({model_src_vocab})")
    
    tokenized_srcs = []
    clipped_count = 0
    for s in src_texts:
        toks = tokenizer.tokenize(s)
        # Clip token IDs to model's vocab size to avoid out-of-bounds errors
        # But preserve special tokens (pad, sos, eos) even if they're beyond model vocab
        original_toks = toks
        toks = [t if t in (pad_id, sos_id, eos_id) else min(t, model_src_vocab - 1) for t in toks]
        if any(o != t for o, t in zip(original_toks, toks)):
            clipped_count += 1
        toks = toks[:args.max_src_len] if len(toks) > args.max_src_len else toks
        toks = pad_right_seq(toks, args.max_src_len, pad_id)
        tokenized_srcs.append(toks)
    
    if clipped_count > 0:
        print(f"Clipped out-of-vocab tokens in {clipped_count}/{len(src_texts)} sentences")

    ds = SrcOnlyDataset(tokenized_srcs)
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == 'cuda'),  # Only use pin_memory for GPU
        collate_fn=collate_src_only,
        persistent_workers=(args.num_workers > 0),  # Keep workers alive
        prefetch_factor=2 if args.num_workers > 0 else None, 
    )

    decode_method = "greedy" if args.use_greedy else f"beam search (beam_size={args.beam_size}, length_penalty={args.length_penalty})"
    print(f"Decoding ({decode_method})...")
    translations = []
    batch_sizes = []
    produced_counts = []

    # Enable cuDNN autotuner for faster convolutions
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    
    use_amp = device.type == 'cuda' and torch.cuda.is_available()
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dl, desc="Decoding")):
            input_ids_batch = batch["input_ids"].to(device, non_blocking=True)  # shape (B, L)
            B = input_ids_batch.size(0)
            batch_sizes.append(B)

            if use_amp:
                with torch.cuda.amp.autocast():
                    if args.use_greedy:
                        out_ids = model.greedy_decode(
                            input_ids_batch,
                            max_len=args.max_tgt_len,
                            sos_id=sos_id,
                            eos_id=eos_id,
                            device=device,
                        )
                    else:
                        out_ids = model.beam_search_decode(
                            input_ids_batch,
                            max_len=args.max_tgt_len,
                            sos_id=sos_id,
                            eos_id=eos_id,
                            device=device,
                            beam_size=args.beam_size,
                            length_penalty=args.length_penalty,
                        )
            else:
                if args.use_greedy:
                    out_ids = model.greedy_decode(
                        input_ids_batch,
                        max_len=args.max_tgt_len,
                        sos_id=sos_id,
                        eos_id=eos_id,
                        device=device,
                    )
                else:
                    out_ids = model.beam_search_decode(
                        input_ids_batch,
                        max_len=args.max_tgt_len,
                        sos_id=sos_id,
                        eos_id=eos_id,
                        device=device,
                        beam_size=args.beam_size,
                        length_penalty=args.length_penalty,
                    )

            if isinstance(out_ids, torch.Tensor):
                out_list = out_ids.cpu().tolist()
            else:
                out_list = [o.cpu().tolist() for o in out_ids]

            produced_counts.append(len(out_list))

            for ids_seq in out_list:
                translations.append(detokenize_ids(ids_seq, tokenizer, sos_id, eos_id, pad_id))

            if produced_counts[-1] != B:
                print(f"\n batch_idx={batch_idx} expected {B} outputs but produced {produced_counts[-1]}")
                print(f" input_ids_batch.shape = {tuple(input_ids_batch.shape)}")

    n_ids = len(ids)
    n_trans = len(translations)
    if n_trans != n_ids:
        print("\n number of translations != number of IDs")
        print(f"  IDs count   : {n_ids}")
        print(f"  Trans count : {n_trans}")
        print("\nPer-batch summary (first 60):")
        for i, (exp, prod) in enumerate(zip(batch_sizes[:60], produced_counts[:60])):
            print(f"  batch {i:03d}: expected={exp}, produced={prod}")
        take = min(n_ids, n_trans)
        print(f"\nProceeding to write submission with first {take} entries (min length).")
        ids = ids[:take]
        translations = translations[:take]
        problem = True
    else:
        problem = False

    df = pd.DataFrame({"ID": ids, "Translation": translations})
    df.to_csv(args.out, index=False)
    print(f"Saved submission to {args.out}")
    print(df.head(10))

    if problem:
        raise RuntimeError("Translation count mismatch occurred during decoding — CSV written with truncated results.")


if __name__ == "__main__":
    main()