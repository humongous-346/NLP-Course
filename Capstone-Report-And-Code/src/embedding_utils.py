"""
Utility functions for loading and initializing static embeddings (FastText, GloVe, Word2Vec).
"""

import os
import numpy as np
import torch


def load_word2vec_format(filepath, binary=False):
    """
    Load embeddings in Word2Vec format (text or binary).
    """
    embeddings = {}
    
    if binary:
        try:
            from gensim.models import KeyedVectors
            model = KeyedVectors.load_word2vec_format(filepath, binary=True)
            return {word: model[word] for word in model.index_to_key}
        except ImportError:
            raise ImportError("Binary Word2Vec format requires gensim. Install with: pip install gensim")
    
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        first_line = f.readline().strip().split()
        if len(first_line) == 2:
            vocab_size, dim = int(first_line[0]), int(first_line[1])
            print(f"Loading {vocab_size} word vectors of dimension {dim}...")
        else:
            f.seek(0)
        
        for line_num, line in enumerate(f):
            parts = line.rstrip().split(' ')
            if len(parts) < 2:
                continue
            
            word = parts[0]
            try:
                vector = np.array([float(x) for x in parts[1:]], dtype=np.float32)
                embeddings[word] = vector
            except ValueError:
                continue
    
    print(f"Loaded {len(embeddings)} word vectors")
    return embeddings


def load_glove_format(filepath):
    """
    Load embeddings in GloVe format (space-separated, no header).
    """
    embeddings = {}
    
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            parts = line.rstrip().split(' ')
            if len(parts) < 2:
                continue
            
            word = parts[0]
            try:
                vector = np.array([float(x) for x in parts[1:]], dtype=np.float32)
                embeddings[word] = vector
            except ValueError:
                continue
    
    print(f"Loaded {len(embeddings)} GloVe vectors")
    return embeddings


def load_fasttext_format(filepath):
    """
    Load embeddings in FastText format (similar to Word2Vec text format).
    """
    return load_word2vec_format(filepath, binary=False)


def load_static_embeddings(
    embedding_path,
    embedding_type='auto'
):
    """
    Load static embeddings with automatic format detection.
    """
    if not os.path.exists(embedding_path):
        raise FileNotFoundError(f"Embedding file not found: {embedding_path}")
    
    if embedding_type == 'auto':
        filename = os.path.basename(embedding_path).lower()
        if 'glove' in filename:
            embedding_type = 'glove'
        elif 'fasttext' in filename or 'ft' in filename:
            embedding_type = 'fasttext'
        elif 'word2vec' in filename or 'w2v' in filename:
            embedding_type = 'word2vec'
        elif filename.endswith('.bin'):
            embedding_type = 'word2vec'
        else:
            embedding_type = 'fasttext'
    
    print(f"Loading {embedding_type} embeddings from {embedding_path}")
    
    if embedding_type == 'glove':
        return load_glove_format(embedding_path)
    elif embedding_type == 'fasttext':
        return load_fasttext_format(embedding_path)
    elif embedding_type == 'word2vec':
        is_binary = embedding_path.endswith('.bin')
        return load_word2vec_format(embedding_path, binary=is_binary)
    else:
        raise ValueError(f"Unknown embedding type: {embedding_type}")


def align_embeddings_with_vocab(
    tokenizer_vocab,
    pretrained_embeddings,
    embedding_dim,
    pad_idx=0,
    init_std=0.02
):
    """
    Align pre-trained embeddings with tokenizer vocabulary.
    """
    vocab_size = len(tokenizer_vocab)
    
    sample_vec = next(iter(pretrained_embeddings.values()))
    pretrained_dim = len(sample_vec)
    
    if pretrained_dim != embedding_dim:
        print(f"Pretrained embedding dim ({pretrained_dim}) != model d_model ({embedding_dim})")
        print(f"Will pad/truncate embeddings to match model dimension")
    
    # Initialize with random values
    embedding_matrix = np.random.normal(0, init_std, (vocab_size, embedding_dim)).astype(np.float32)
    
    embedding_matrix[pad_idx] = 0.0
    
    matched = 0
    special_tokens = {'<pad>', '<unk>', '<s>', '</s>'}
    
    for token, idx in tokenizer_vocab.items():
        vector = None
        
        if idx == pad_idx:
            continue
        
        if token in pretrained_embeddings:
            vector = pretrained_embeddings[token]
            matched += 1
        
        elif token.startswith('##'):
            clean_token = token[2:]
            if clean_token in pretrained_embeddings:
                vector = pretrained_embeddings[clean_token]
                matched += 1
            # Also try lowercase version
            elif clean_token.lower() in pretrained_embeddings:
                vector = pretrained_embeddings[clean_token.lower()]
                matched += 1
        
        elif token.lower() in pretrained_embeddings:
            vector = pretrained_embeddings[token.lower()]
            matched += 1
        
        # If matched, copy to embedding matrix
        if vector is not None:
            if len(vector) == embedding_dim:
                embedding_matrix[idx] = vector
            elif len(vector) < embedding_dim:
                embedding_matrix[idx, :len(vector)] = vector
            else:
                embedding_matrix[idx] = vector[:embedding_dim]
    
    coverage = matched / vocab_size * 100
    print(f"Initialized {matched}/{vocab_size} tokens ({coverage:.2f}%) from pretrained embeddings")
    
    special_matched = sum(1 for t in special_tokens if t in pretrained_embeddings)
    print(f"Special tokens covered: {special_matched}/{len(special_tokens)}")
    
    return torch.FloatTensor(embedding_matrix), matched, coverage


def initialize_model_embeddings(
    model,
    tokenizer_path,
    embedding_path=None,
    embedding_type='auto',
    freeze_embeddings=False
):
    """
    Initialize model embeddings with static pretrained embeddings.
    """
    import json
    
    with open(tokenizer_path, 'r', encoding='utf-8') as f:
        tokenizer_data = json.load(f)
    
    vocab = tokenizer_data['vocab']
    
    if embedding_path is None or not os.path.exists(embedding_path):
        if embedding_path is not None:
            print(f"Embedding file not found: {embedding_path}")
        print("Skipping static embedding initialization")
        return 0, 0.0
    
    print("Initializing embeddings with static pretrained vectors")
    
    pretrained = load_static_embeddings(embedding_path, embedding_type)
    
    d_model = model.d_model
    pad_idx = model.pad_idx
    
    embedding_matrix, matched, coverage = align_embeddings_with_vocab(
        vocab, pretrained, d_model, pad_idx
    )
    
    model.src_tok_emb.weight.data.copy_(embedding_matrix)
    model.tgt_tok_emb.weight.data.copy_(embedding_matrix)
    
    print(f"Initialized source and target embeddings with static vectors")
    
    if freeze_embeddings:
        model.src_tok_emb.weight.requires_grad = False
        model.tgt_tok_emb.weight.requires_grad = False
        print("Embeddings frozen (will not be updated during training)")
    else:
        print("Embeddings will be fine-tuned during training")
    
    print(f"{'='*60}\n")
    
    return matched, coverage
