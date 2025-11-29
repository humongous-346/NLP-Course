# Tokenizer class for WordPiece tokenization so that later files can use it easily.

import json
import re
import collections

class WP_Tokenizer:
    def __init__(self, tokenizer_path):
        print(f"Loading trained WordPiece tokenizer from {tokenizer_path}...")
        try:
            with open(tokenizer_path, 'r', encoding='utf-8') as f:
                tokenizer_data = json.load(f)
        except FileNotFoundError:
            print(f"Error: Tokenizer file not found at '{tokenizer_path}'")
            raise
        except Exception as e:
            print(f"Error loading tokenizer: {e}")
            raise

        self.special_tokens_list = ['<pad>', '<unk>', '<s>', '</s>']
        self.special_tokens = set(self.special_tokens_list)
        
        self.vocab = tokenizer_data.get('vocab')
        self.id_to_vocab = tokenizer_data.get('id_to_vocab')
        vocab_list = tokenizer_data.get('vocab_list')
        
        if not all([self.vocab, self.id_to_vocab, vocab_list]):
            raise ValueError("Tokenizer JSON is missing required keys: 'vocab', 'id_to_vocab', 'vocab_list'")

        self.vocab_set = set(vocab_list)
        
        # Store special token IDs
        self.pad_id = self.vocab['<pad>']
        self.unk_id = self.vocab['<unk>']
        self.sos_id = self.vocab['<s>']
        self.eos_id = self.vocab['</s>']
        
        self._tokenize_cache = {}
        print(f"Tokenizer loaded. Vocab size: {len(self.vocab)}")

    @property
    def vocab_size(self):
        return len(self.vocab)

    # Helper functions copied from the WordPiece training script train_wordpiece.py
    
    def _preprocess_text(self, text):
        """Pads special tokens with spaces to ensure they are treated as whole words."""
        processed_text = text
        for token in self.special_tokens_list:
            processed_text = processed_text.replace(token, f' {token} ')
        return processed_text
        
    def _pre_tokenize(self, text):
        """
        Splits text into a sequence of words, punctuation, and special tokens.
        """
        if not text:
            return []

        special_token_pattern = re.compile('|'.join(re.escape(token) for token in self.special_tokens_list))
        segments = special_token_pattern.split(text)
        special_tokens_found = special_token_pattern.findall(text)
        
        rebuilt_segments = []
        for i, seg in enumerate(segments):
            rebuilt_segments.append(seg)
            if i < len(special_tokens_found):
                rebuilt_segments.append(special_tokens_found[i])
        
        final_tokens = []
        for segment in rebuilt_segments:
            if segment in self.special_tokens:
                final_tokens.append(segment)
                continue
            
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

    def _tokenize_word(self, word):
        """
        Tokenizes a single word using the greedy longest-match-first algorithm.
        """
        if not word:
            return []
        tokens = []
        start = 0
        L = len(word)
        while start < L:
            end = L
            found = False
            while end > start:
                subword = word[start:end]
                if start == 0:
                    candidate = subword
                else:
                    candidate = f"##{subword}"
                if candidate in self.vocab_set:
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
                
                if candidate in self.vocab_set:
                    tokens.append(candidate)
                else:
                    # Fallback to <unk> if even a single character isn't in vocab
                    tokens.append("<unk>" if start == 0 else "##<unk>")
                start += 1
        return tokens

    def tokenize(self, text):
        """
        Tokenizes a string into a list of token IDs, adding <s> and </s>.
        """
        final_token_ids = []
        
        # Add special start token
        final_token_ids.append(self.sos_id)
        
        processed_text = self._preprocess_text(text)
        pre_tokens = self._pre_tokenize(processed_text)
        
        for word in pre_tokens:
            if word in self.special_tokens:
                final_token_ids.append(self.vocab[word])
                continue
            
            # Check for whitespace, which is a valid token
            if word.isspace():
                if word in self.vocab:
                    final_token_ids.append(self.vocab[word])
                continue
                
            # Check cache
            if word in self._tokenize_cache:
                final_token_ids.extend(self._tokenize_cache[word])
                continue
            
            token_strings = self._tokenize_word(word)
            token_ids = [self.vocab.get(t, self.unk_id) for t in token_strings]
            
            self._tokenize_cache[word] = token_ids
            final_token_ids.extend(token_ids)
            
        final_token_ids.append(self.eos_id)
        return final_token_ids

    def detokenize(self, ids):
        """
        Converts a list of token IDs back into a single string.
        """
        out_parts = []
        current_word = ""

        tokens = []
        for i in ids:
            if i in {self.pad_id, self.sos_id, self.eos_id}:
                continue
            
            tokens.append(self.id_to_vocab.get(str(i), '<unk>')) 
            # Using str(i) for robustness if id_to_vocab keys are strings

        for tok in tokens:
            if tok.isspace():
                if current_word:
                    out_parts.append(current_word)
                current_word = ""
                out_parts.append(tok)
                continue

            if tok in self.special_tokens or tok == "##<unk>":
                if current_word:
                    out_parts.append(current_word)
                current_word = ""
                out_parts.append("<unk>" if "unk" in tok else tok)
                continue

            if tok.startswith("##"):
                current_word += tok[2:]
            else:
                if current_word:
                    out_parts.append(current_word)
                current_word = tok

        if current_word:
            out_parts.append(current_word)

        return "".join(out_parts)