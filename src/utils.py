import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)


def create_padding_mask(seq: torch.Tensor, pad_token_id: int) -> torch.Tensor:
    mask = (seq == pad_token_id).unsqueeze(1).unsqueeze(2)
    return mask


def create_look_ahead_mask(size: int) -> torch.Tensor:
    mask = torch.triu(torch.ones(size, size), diagonal=1)
    mask = mask.masked_fill(mask == 1, float('-inf'))
    return mask


def create_masks(inp_seq: torch.Tensor, tar_seq: torch.Tensor, pad_token_id: int) -> tuple:
    enc_padding_mask = create_padding_mask(inp_seq, pad_token_id)
    dec_padding_mask = create_padding_mask(inp_seq, pad_token_id)

    look_ahead_mask = create_look_ahead_mask(tar_seq.size(1))
    dec_target_padding_mask = create_padding_mask(tar_seq, pad_token_id)
    combined_mask = torch.max(dec_target_padding_mask, look_ahead_mask)

    return enc_padding_mask, combined_mask, dec_padding_mask


class Tokenizer:
    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size
        self.special_tokens = {
            '<PAD>': 0,
            '<START>': 1,
            '<END>': 2,
            '<UNK>': 3
        }
        self.token_to_id = {}
        self.id_to_token = {}
        
        for i in range(4, vocab_size):
            self.token_to_id[f'word_{i}'] = i
            self.id_to_token[i] = f'word_{i}'
        
        for token, idx in self.special_tokens.items():
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token

    def encode(self, text: str) -> torch.Tensor:
        tokens = text.split()
        ids = [self.token_to_id.get(token, self.special_tokens['<UNK>']) for token in tokens]
        ids = [self.special_tokens['<START>']] + ids + [self.special_tokens['<END>']]
        return torch.tensor(ids, dtype=torch.long)

    def decode(self, ids: torch.Tensor) -> str:
        tokens = []
        for idx in ids:
            idx = idx.item() if isinstance(idx, torch.Tensor) else idx
            if idx == self.special_tokens['<END>']:
                break
            if idx not in [self.special_tokens['<PAD>'], self.special_tokens['<START>']]:
                tokens.append(self.id_to_token.get(idx, '<UNK>'))
        return ' '.join(tokens)