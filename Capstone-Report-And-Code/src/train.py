"""
Training script for Seq2SeqTransformer (model.py).
Optimized for Kaggle P100 (16GB) with AMP, gradient accumulation, warmup scheduler, checkpointing.
"""

import argparse
import time
import json
import os
import math
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.amp.grad_scaler import GradScaler
from torch.amp.autocast_mode import autocast
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from model import Seq2SeqTransformer
import data_prep 
from embedding_utils import initialize_model_embeddings

TORCH_COMPILE_AVAILABLE = hasattr(torch, 'compile')

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


def build_optimizer_and_scheduler(model, lr, weight_decay, warmup_steps, total_steps, scheduler_type='cosine'):

    # AdamW with Transformer-optimized hyperparameters
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=lr, 
        weight_decay=weight_decay,
        betas=(0.9, 0.98),  # Transformer paper uses (0.9, 0.98)
        eps=1e-9  # More stable for mixed precision
    )

    if scheduler_type == 'cosine':
        # Cosine annealing with warmup (best for most NMT tasks)
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
        
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    elif scheduler_type == 'inverse_sqrt':
        # Inverse square root schedule (original Transformer paper)
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            # Inverse square root decay
            return math.sqrt(warmup_steps) / math.sqrt(max(current_step, warmup_steps))
        
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    elif scheduler_type == 'linear':
        # Linear decay schedule (for experimentation)
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            return max(0.0, float(total_steps - current_step) / float(max(1, total_steps - warmup_steps)))
        
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    else:
        raise ValueError(f"Unknown scheduler_type: {scheduler_type}")
    
    return optimizer, scheduler


def evaluate(model, dataloader, device, loss_fn, use_amp=True):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        iterator = dataloader if len(dataloader) > 50 else tqdm(dataloader, desc="Eval", leave=False)
        for batch in iterator:
            if isinstance(batch, list):
                batch = batch[0]
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            decoder_input_ids = batch["decoder_input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            src_key_padding_mask = input_ids.eq(model.pad_idx if hasattr(model, 'pad_idx') else 0)
            tgt_key_padding_mask = decoder_input_ids.eq(model.pad_idx if hasattr(model, 'pad_idx') else 0)

            with autocast(device_type=device.type, enabled=use_amp):
                logits = model(
                    input_ids,
                    decoder_input_ids,
                    src_key_padding_mask=src_key_padding_mask,
                    tgt_key_padding_mask=tgt_key_padding_mask,
                )

                B, T, V = logits.shape
                loss = loss_fn(logits.view(-1, V), labels.view(-1))
            
            mask = labels.view(-1) != -100
            ntokens = int(mask.sum().item())
            total_loss += loss.item() * ntokens
            total_tokens += ntokens
    avg_loss = total_loss / total_tokens if total_tokens > 0 else float("nan")
    return avg_loss

def train(
    train_pt,
    val_pt,
    meta_json,
    tokenizer_path,
    out_dir,
    device,
    epochs=10,
    batch_size=32,
    num_workers=2,
    lr=5e-4,
    weight_decay=0.0,
    warmup_steps=400,
    max_grad_norm=1.0,
    accum_steps=1,
    resume_checkpoint=None,  
    use_compile=True,
    static_embeddings_path=None,  # Path to static embeddings
    embedding_type='auto',  # Type: 'word2vec', 'glove', 'fasttext', 'auto'
    freeze_embeddings=False,  # Whether to freeze embeddings during training
    d_model=512,
    nhead=8,
    num_encoder_layers=4,
    num_decoder_layers=4,
    dim_feedforward=2048,
    drop=0.1,
    share_embeddings=False, 
    label_smoothing=0.1,  
    scheduler_type='cosine',  
):
    def normalize_path(path):
        # For windows compatibility in loacl environment while testing
        return os.path.normpath(path)

    train_pt = normalize_path(train_pt)
    val_pt = normalize_path(val_pt)
    meta_json = normalize_path(meta_json)
    tokenizer_path = normalize_path(tokenizer_path)
    out_dir = normalize_path(out_dir)

    os.makedirs(out_dir, exist_ok=True)
    
    with open(meta_json, "r", encoding="utf-8") as f:
        meta = json.load(f)
    pad_id = meta["pad_id"]
    max_src_len = meta["max_src_len"]
    max_tgt_len = meta["max_tgt_len"]
    sos_id = meta["sos_id"]
    eos_id = meta["eos_id"]

    train_examples = torch.load(train_pt)
    val_examples = torch.load(val_pt)

    train_dataset = data_prep.TokenizedDataset(train_examples)
    val_dataset = data_prep.TokenizedDataset(val_examples)

    collate_fn = data_prep.collate_fn_factory(pad_id, max_src_len, max_tgt_len)

    train_loader = data_prep.make_dataloader(train_pt, meta_json, batch_size=batch_size, num_workers=num_workers, shuffle=True, use_bucket=True)
    val_loader = data_prep.make_dataloader(val_pt, meta_json, batch_size=batch_size, num_workers=num_workers, shuffle=False, use_bucket=False)

    import json as _json
    with open(tokenizer_path, "r", encoding="utf-8") as f:
        tokdata = _json.load(f)
    src_vocab_size = len(tokdata["vocab"])
    tgt_vocab_size = src_vocab_size  # same tokenizer used both sides in setup

    model = Seq2SeqTransformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=d_model,
        nhead=nhead,
        num_encoder_layers=num_encoder_layers,
        num_decoder_layers=num_decoder_layers,
        dim_feedforward=dim_feedforward,
        dropout=drop,
        max_src_len=max_src_len,
        max_tgt_len=max_tgt_len,
        share_embeddings=share_embeddings,  
        pad_idx=pad_id,
    ).to(device)

    # Initialize embeddings with static pretrained vectors if provided
    if static_embeddings_path:
        initialize_model_embeddings(
            model=model,
            tokenizer_path=tokenizer_path,
            embedding_path=static_embeddings_path,
            embedding_type=embedding_type,
            freeze_embeddings=freeze_embeddings
        )
    
    # Save complete training configuration
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    config = {
        "training_config": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": lr,
            "weight_decay": weight_decay,
            "warmup_steps": warmup_steps,
            "max_grad_norm": max_grad_norm,
            "accum_steps": accum_steps,
            "num_workers": num_workers,
            "seed": 42,  
        },
        "model_config": {
            "d_model": d_model,
            "nhead": nhead,
            "num_encoder_layers": num_encoder_layers,
            "num_decoder_layers": num_decoder_layers,
            "dim_feedforward": dim_feedforward,
            "dropout": drop,
            "share_embeddings": share_embeddings,
            "src_vocab_size": src_vocab_size,
            "tgt_vocab_size": tgt_vocab_size,
            "max_src_len": max_src_len,
            "max_tgt_len": max_tgt_len,
            "pad_idx": pad_id,
            "sos_idx": sos_id,
            "eos_idx": eos_id,
        },
        "data_config": {
            "train_examples": len(train_examples),
            "val_examples": len(val_examples),
            "train_pt": train_pt,
            "val_pt": val_pt,
            "tokenizer_path": tokenizer_path,
        },
        "embeddings_config": {
            "static_embeddings_path": static_embeddings_path,
            "embedding_type": embedding_type,
            "freeze_embeddings": freeze_embeddings,
        },
        "system_config": {
            "device": str(device),
            "use_amp": True,
            "use_compile": use_compile,
        },
        "model_size": {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "frozen_parameters": total_params - trainable_params,
        }
    }
    
    #Saving training configuration
    config_path = os.path.join(out_dir, "training_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    print(f" Saved training configuration to {config_path}")
    print(f"  Model parameters: {total_params:,} total, {trainable_params:,} trainable")

    loss_fn = nn.CrossEntropyLoss(
        ignore_index=-100, 
        reduction="mean", 
        label_smoothing=label_smoothing
    )

    num_train_examples = len(train_dataset)
    steps_per_epoch = len(train_loader) 
    total_steps = steps_per_epoch * epochs
    
    print(f"\nTraining schedule:")
    print(f"  Total training steps: {total_steps:,} ({steps_per_epoch} steps/epoch × {epochs} epochs)")
    print(f"  Warmup steps: {warmup_steps:,} ({100*warmup_steps/total_steps:.1f}% of total)")
    print(f"  Scheduler type: {scheduler_type}")
    print(f"  Peak learning rate: {lr:.2e}")
    print(f"  Label smoothing: {label_smoothing}")

    optimizer, scheduler = build_optimizer_and_scheduler(
        model, 
        lr=lr, 
        weight_decay=weight_decay, 
        warmup_steps=warmup_steps, 
        total_steps=total_steps,
        scheduler_type=scheduler_type
    )

    scaler = GradScaler()
    best_val_loss = float("inf")
    global_step = 0
    
    training_log = []

    if resume_checkpoint and os.path.exists(resume_checkpoint):
        ckpt = torch.load(resume_checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["opt_state"])
        scheduler.load_state_dict(ckpt.get("sched_state", scheduler.state_dict()))
        scaler.load_state_dict(ckpt.get("scaler_state", scaler.state_dict()))
        best_val_loss = ckpt.get("best_val_loss", best_val_loss)
        global_step = ckpt.get("global_step", 0)
        print(f"Resumed checkpoint {resume_checkpoint} at step {global_step}, best_val_loss={best_val_loss}")
        
        log_path = os.path.join(out_dir, "log_train.json")
        if os.path.exists(log_path):
            with open(log_path, "r", encoding="utf-8") as f:
                training_log = json.load(f)
            print(f"Loaded existing training log with {len(training_log)} epochs")

    model.train()
    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")
        epoch_start_time = time.time()  
        epoch_loss = 0.0
        epoch_tokens = 0
        loop = enumerate(train_loader)
        pbar = tqdm(loop, total=len(train_loader), desc="Train")
        optimizer.zero_grad()

        for batch_idx, batch in pbar:
            if isinstance(batch, list):
                batch = batch[0]
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            decoder_input_ids = batch["decoder_input_ids"].to(device)
            labels = batch["labels"].to(device)

            with autocast(device_type=device.type):
                logits = model(
                    input_ids,
                    decoder_input_ids,
                    src_key_padding_mask=input_ids.eq(pad_id),
                    tgt_key_padding_mask=decoder_input_ids.eq(pad_id),
                )  # (B, T, V)
                B, T, V = logits.shape
                loss = loss_fn(logits.view(-1, V), labels.view(-1))
                loss_value = loss.item()

            # scale loss for gradient accumulation
            loss = loss / accum_steps
            scaler.scale(loss).backward()

            if (batch_idx + 1) % accum_steps == 0:
                # gradient clipping
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

            epoch_loss += loss_value * (labels != -100).sum().item()
            epoch_tokens += (labels != -100).sum().item()

            pbar.set_postfix({"lr": scheduler.get_last_lr()[0], "loss": loss_value})

        epoch_avg_loss = epoch_loss / epoch_tokens if epoch_tokens > 0 else float("nan")
        print(f"Epoch {epoch} training loss (token-avg): {epoch_avg_loss:.6f}")

        val_loss = evaluate(model, val_loader, device, loss_fn)
        print(f"Validation loss (token-avg): {val_loss:.6f}")

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
        
        epoch_duration = time.time() - epoch_start_time
        train_perplexity = math.exp(epoch_avg_loss) if epoch_avg_loss < 10 else float('inf')
        val_perplexity = math.exp(val_loss) if val_loss < 10 else float('inf')
        
        epoch_log = {
            "epoch": epoch,
            "train_loss": epoch_avg_loss,
            "val_loss": val_loss,
            "perplexity": {
                "train": train_perplexity,
                "val": val_perplexity,
            },
            "learning_rate": scheduler.get_last_lr()[0],
            "best_val_loss": best_val_loss,
            "global_step": global_step,
            "is_best": is_best,
            "timing": {
                "epoch_duration_seconds": epoch_duration,
                "tokens_per_second": epoch_tokens / epoch_duration if epoch_duration > 0 else 0,
                "batches_per_second": len(train_loader) / epoch_duration if epoch_duration > 0 else 0,
            },
            "data_stats": {
                "tokens_processed": epoch_tokens,
                "batches_processed": len(train_loader),
            }
        }
        training_log.append(epoch_log)
        
        print(f"Train Perplexity: {train_perplexity:.2f} , Val Perplexity: {val_perplexity:.2f}")
        print(f"Epoch time: {epoch_duration:.2f}s , Tokens/sec: {epoch_tokens/epoch_duration:.0f}")
        
        log_path = os.path.join(out_dir, "log_train.json")
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(training_log, f, indent=2)
        print(f" Logged epoch {epoch} results to {log_path}")
        
        ckpt = {
            "model_state": model.state_dict(),
            "opt_state": optimizer.state_dict(),
            "sched_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "best_val_loss": best_val_loss,
            "global_step": global_step,
        }
        # Disabled checkpoints at each epoch to save space
        # ckpt_path = os.path.join(out_dir, f"ckpt_epoch{epoch}.pt")
        # torch.save(ckpt, ckpt_path)
        if is_best:
            torch.save(ckpt, os.path.join(out_dir, "best.ckpt.pt"))
            print("Saved new best model.")

    print("Training complete.")

    parser = argparse.ArgumentParser()
    parser.add_argument("--train-pt", type=str, default="/kaggle/working/train.pt")
    parser.add_argument("--val-pt", type=str, default="/kaggle/working/val.pt")
    parser.add_argument("--meta-json", type=str, default="/kaggle/working/data_prep_meta.json")
    parser.add_argument("--tokenizer-path", type=str, default="/kaggle/input/cs779-dataset/wp_tokenizer.json")
    parser.add_argument("--out-dir", type=str, default="/kaggle/working/model_out")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-steps", type=int, default=400)
    parser.add_argument("--accum-steps", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--enc-layers", type=int, default=4)
    parser.add_argument("--dec-layers", type=int, default=4)
    parser.add_argument("--ffn-dim", type=int, default=2048)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--static-embeddings", type=str, default=None,
                        help="Path to static pretrained embeddings (FastText/GloVe/Word2Vec)")
    parser.add_argument("--embedding-type", type=str, default='auto',
                        choices=['auto', 'word2vec', 'glove', 'fasttext'])
    parser.add_argument("--freeze-embeddings", action='store_true',
                        help="Freeze embedding weights during training")
    parser.add_argument("--share-embeddings", action="store_true",
                        help="Share src/tgt embedding matrices (requires same vocab).")
    parser.add_argument("--label-smoothing", type=float, default=0.1,
                        help="Label smoothing factor")
    parser.add_argument("--scheduler", type=str, default='cosine',
                        choices=['cosine', 'inverse_sqrt', 'linear'],
                        help="Learning rate scheduler type")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    train(
        train_pt=args.train_pt,
        val_pt=args.val_pt,
        meta_json=args.meta_json,
        tokenizer_path=args.tokenizer_path,
        out_dir=args.out_dir,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        max_grad_norm=args.max_grad_norm,
        accum_steps=args.accum_steps,
        resume_checkpoint=args.resume,
        static_embeddings_path=args.static_embeddings,
        embedding_type=args.embedding_type,
        freeze_embeddings=args.freeze_embeddings,
        d_model=args.d_model,
        nhead=args.nhead,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        dim_feedforward=args.ffn_dim,
        drop=args.dropout,
        share_embeddings=args.share_embeddings, 
        label_smoothing=args.label_smoothing,
        scheduler_type=args.scheduler,
    )