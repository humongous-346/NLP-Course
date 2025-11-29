"""
Transformer seq2seq model (PyTorch) for NMT.
"""

import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)  

    def forward(self, x):
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class Seq2SeqTransformer(nn.Module):
    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        d_model=512,
        nhead=8,
        num_encoder_layers=6,
        num_decoder_layers=6,
        dim_feedforward=2048,
        dropout=0.1,
        max_src_len=512,
        max_tgt_len=512,
        share_embeddings=False,
        pad_idx=0,
    ):
        super().__init__()

        self.d_model = d_model
        self.src_tok_emb = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_idx)
        self.tgt_tok_emb = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_idx)
        if share_embeddings:
            assert src_vocab_size == tgt_vocab_size, "To share embeddings, src and tgt vocab must be same."
            self.tgt_tok_emb.weight = self.src_tok_emb.weight

        self.positional_encoding = PositionalEncoding(d_model, max_len=max(max_src_len, max_tgt_len), dropout=dropout)

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )

        self.generator = nn.Linear(d_model, tgt_vocab_size)
        self._reset_parameters()

        self.pad_idx = pad_idx
        
        # Cache for causal masks to avoid regenerating them every forward pass
        self._causal_mask_cache = {}

    def _reset_parameters(self):
        # initialization as in Fairseq / Transformer paper
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def make_src_key_padding_mask(self, src):
        return src.eq(self.pad_idx)

    def make_tgt_key_padding_mask(self, tgt):
        return tgt.eq(self.pad_idx)

    def forward(
        self,
        src,
        tgt_inp,
        src_mask=None,
        tgt_mask=None,
        src_key_padding_mask=None,
        tgt_key_padding_mask=None,
        memory_key_padding_mask=None,
    ):
        
        src_emb = self.src_tok_emb(src) * math.sqrt(self.d_model)
        src_emb = self.positional_encoding(src_emb)

        tgt_emb = self.tgt_tok_emb(tgt_inp) * math.sqrt(self.d_model)
        tgt_emb = self.positional_encoding(tgt_emb)

        if src_key_padding_mask is None:
            src_key_padding_mask = self.make_src_key_padding_mask(src)
        if tgt_key_padding_mask is None:
            tgt_key_padding_mask = self.make_tgt_key_padding_mask(tgt_inp)
        if memory_key_padding_mask is None:
            memory_key_padding_mask = src_key_padding_mask

        # If no tgt_mask provided, creating causal mask to prevent looking ahead
        if tgt_mask is None:
            tgt_len = tgt_inp.size(1)
            cache_key = (tgt_len, tgt_inp.device)
            if cache_key not in self._causal_mask_cache:
                self._causal_mask_cache[cache_key] = self._generate_square_subsequent_mask(tgt_len).to(tgt_inp.device)
            tgt_mask = self._causal_mask_cache[cache_key]

        output = self.transformer(
            src=src_emb,
            tgt=tgt_emb,
            src_mask=src_mask,
            tgt_mask=tgt_mask,
            memory_mask=None,
            src_key_padding_mask=src_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )

        logits = self.generator(output)
        return logits

    @staticmethod
    def _generate_square_subsequent_mask(sz):
        # upper triangular matrix with -inf in masked positions
        mask = torch.triu(torch.ones((sz, sz), dtype=torch.bool), diagonal=1)
        return mask 

    # Helper for greedy decoding (single sample / batch)
    @torch.no_grad()
    def greedy_decode(self, src, max_len, sos_id, eos_id, device):
        self.eval()
        batch_size = src.size(0)
        src_mask = None
        src_key_padding_mask = self.make_src_key_padding_mask(src)

        src_emb = self.src_tok_emb(src) * math.sqrt(self.d_model)
        src_emb = self.positional_encoding(src_emb)
        memory = self.transformer.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)

        ys = torch.full((batch_size, 1), sos_id, dtype=torch.long, device=device)

        for i in range(max_len - 1):
            tgt_emb = self.tgt_tok_emb(ys) * math.sqrt(self.d_model)
            tgt_emb = self.positional_encoding(tgt_emb)
            tgt_mask = self._generate_square_subsequent_mask(ys.size(1)).to(device)
            out = self.transformer.decoder(tgt_emb, memory, tgt_mask=tgt_mask, memory_key_padding_mask=src_key_padding_mask)
            logits = self.generator(out[:, -1:, :])  
            next_token = logits.argmax(-1)  
            ys = torch.cat([ys, next_token], dim=1)
            if (next_token == eos_id).all():
                break

        return ys 

    @torch.no_grad()
    def beam_search_decode(
        self,
        src,
        max_len,
        sos_id,
        eos_id,
        device,
        beam_size=5,
        length_penalty=0.6,
    ):
        """
        Beam search decoding with length penalty for better BLEU scores.
        """
        self.eval()
        batch_size = src.size(0)
        src_key_padding_mask = self.make_src_key_padding_mask(src)
        
        src_emb = self.src_tok_emb(src) * math.sqrt(self.d_model)
        src_emb = self.positional_encoding(src_emb)
        memory = self.transformer.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)
        
        memory_beam = memory.unsqueeze(1).expand(-1, beam_size, -1, -1).reshape(batch_size * beam_size, -1, self.d_model)
        src_key_padding_mask_beam = src_key_padding_mask.unsqueeze(1).expand(-1, beam_size, -1).reshape(batch_size * beam_size, -1)
        
        beams = torch.full((batch_size, beam_size, 1), sos_id, dtype=torch.long, device=device)
        beam_scores = torch.zeros((batch_size, beam_size), device=device)
        beam_scores[:, 1:] = float('-inf')  
        
        finished = torch.zeros((batch_size, beam_size), dtype=torch.bool, device=device)
        
        causal_masks = {}
        
        for step in range(max_len - 1):
            current_len = beams.size(2)
            beams_flat = beams.view(batch_size * beam_size, current_len)
            
            tgt_emb = self.tgt_tok_emb(beams_flat) * math.sqrt(self.d_model)
            tgt_emb = self.positional_encoding(tgt_emb)
            
            # Caching causal mask for this length
            if current_len not in causal_masks:
                causal_masks[current_len] = self._generate_square_subsequent_mask(current_len).to(device)
            tgt_mask = causal_masks[current_len]
            
            out = self.transformer.decoder(
                tgt_emb, memory_beam, tgt_mask=tgt_mask, 
                memory_key_padding_mask=src_key_padding_mask_beam
            )
            logits = self.generator(out[:, -1, :])  
            log_probs = torch.log_softmax(logits, dim=-1)  
            
            log_probs = log_probs.view(batch_size, beam_size, -1)
            vocab_size = log_probs.size(-1)
            
            candidate_scores = beam_scores.unsqueeze(-1) + log_probs
            
            if finished.any():
                # Set all tokens to -inf for finished beams
                candidate_scores = candidate_scores.masked_fill(
                    finished.unsqueeze(-1).expand(-1, -1, vocab_size), float('-inf')
                )
                # Allow EOS for finished beams with their current score (no penalty)
                candidate_scores[:, :, eos_id] = torch.where(
                    finished,
                    beam_scores,
                    candidate_scores[:, :, eos_id]
                )
            
            candidate_scores_flat = candidate_scores.view(batch_size, -1)
            
            length_penalty_factor = ((5.0 + current_len) / 6.0) ** length_penalty
            normalized_scores = candidate_scores_flat / length_penalty_factor
            
            top_scores, top_indices = torch.topk(normalized_scores, beam_size, dim=-1, sorted=False)
            
            top_scores = top_scores * length_penalty_factor
            
            beam_indices = top_indices // vocab_size  
            token_indices = top_indices % vocab_size  
            
            beam_indices_expanded = beam_indices.unsqueeze(-1).expand(-1, -1, current_len)
            new_beams = torch.gather(beams, 1, beam_indices_expanded) 
            
            new_beams = torch.cat([new_beams, token_indices.unsqueeze(-1)], dim=-1) 
            
            beams = new_beams
            beam_scores = top_scores
            
            finished = torch.gather(finished, 1, beam_indices) | (token_indices == eos_id)
            
            if finished.all():
                break
            
        
        best_beam_idx = beam_scores.argmax(dim=1)  
        best_beams = beams[torch.arange(batch_size, device=device), best_beam_idx] 
        
        return best_beams