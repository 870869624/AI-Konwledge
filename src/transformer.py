import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        
        assert d_model % num_heads == 0
        
        self.depth = d_model // num_heads
        
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        
        self.dense = nn.Linear(d_model, d_model)
    
    def split_heads(self, x: torch.Tensor, batch_size: int) -> torch.Tensor:
        x = x.view(batch_size, -1, self.num_heads, self.depth)
        return x.permute(0, 2, 1, 3)
    
    def scaled_dot_product_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor = None) -> tuple:
        matmul_qk = torch.matmul(q, k.permute(0, 1, 3, 2))
        
        dk = torch.tensor(k.size(-1), dtype=torch.float32)
        scaled_attention_logits = matmul_qk / torch.sqrt(dk)
        
        if mask is not None:
            scaled_attention_logits += mask
        
        attention_weights = F.softmax(scaled_attention_logits, dim=-1)
        output = torch.matmul(attention_weights, v)
        
        return output, attention_weights
    
    def forward(self, v: torch.Tensor, k: torch.Tensor, q: torch.Tensor, mask: torch.Tensor = None) -> tuple:
        batch_size = q.size(0)
        
        q = self.wq(q)
        k = self.wk(k)
        v = self.wv(v)
        
        q = self.split_heads(q, batch_size)
        k = self.split_heads(k, batch_size)
        v = self.split_heads(v, batch_size)
        
        scaled_attention, attention_weights = self.scaled_dot_product_attention(q, k, v, mask)
        
        scaled_attention = scaled_attention.permute(0, 2, 1, 3).contiguous()
        original_size_attention = scaled_attention.view(batch_size, -1, self.d_model)
        
        output = self.dense(original_size_attention)
        
        return output, attention_weights


class PointWiseFeedForwardNetwork(nn.Module):
    def __init__(self, d_model: int, dff: int, dropout_rate: float = 0.1):
        super().__init__()
        self.dense1 = nn.Linear(d_model, dff)
        self.dense2 = nn.Linear(dff, d_model)
        self.dropout = nn.Dropout(dropout_rate)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dense1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.dense2(x)
        return x


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dff: int, dropout_rate: float = 0.1):
        super().__init__()
        self.mha = MultiHeadAttention(d_model, num_heads)
        self.ffn = PointWiseFeedForwardNetwork(d_model, dff, dropout_rate)
        
        self.layernorm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.layernorm2 = nn.LayerNorm(d_model, eps=1e-6)
        
        self.dropout1 = nn.Dropout(dropout_rate)
        self.dropout2 = nn.Dropout(dropout_rate)
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        attn_output, _ = self.mha(x, x, x, mask)
        attn_output = self.dropout1(attn_output)
        out1 = self.layernorm1(x + attn_output)
        
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output)
        out2 = self.layernorm2(out1 + ffn_output)
        
        return out2


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dff: int, dropout_rate: float = 0.1):
        super().__init__()
        self.mha1 = MultiHeadAttention(d_model, num_heads)
        self.mha2 = MultiHeadAttention(d_model, num_heads)
        
        self.ffn = PointWiseFeedForwardNetwork(d_model, dff, dropout_rate)
        
        self.layernorm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.layernorm2 = nn.LayerNorm(d_model, eps=1e-6)
        self.layernorm3 = nn.LayerNorm(d_model, eps=1e-6)
        
        self.dropout1 = nn.Dropout(dropout_rate)
        self.dropout2 = nn.Dropout(dropout_rate)
        self.dropout3 = nn.Dropout(dropout_rate)
    
    def forward(self, x: torch.Tensor, enc_output: torch.Tensor, look_ahead_mask: torch.Tensor = None, padding_mask: torch.Tensor = None) -> tuple:
        attn1, attn_weights_block1 = self.mha1(x, x, x, look_ahead_mask)
        attn1 = self.dropout1(attn1)
        out1 = self.layernorm1(attn1 + x)
        
        attn2, attn_weights_block2 = self.mha2(enc_output, enc_output, out1, padding_mask)
        attn2 = self.dropout2(attn2)
        out2 = self.layernorm2(attn2 + out1)
        
        ffn_output = self.ffn(out2)
        ffn_output = self.dropout3(ffn_output)
        out3 = self.layernorm3(ffn_output + out2)
        
        return out3, attn_weights_block1, attn_weights_block2


class Transformer(nn.Module):
    def __init__(self, num_layers: int, d_model: int, num_heads: int, dff: int, input_vocab_size: int, target_vocab_size: int, dropout_rate: float = 0.1):
        super().__init__()
        
        self.encoder_embedding = nn.Embedding(input_vocab_size, d_model)
        self.decoder_embedding = nn.Embedding(target_vocab_size, d_model)
        
        from src.utils import PositionalEncoding
        self.pos_encoding = PositionalEncoding(d_model, dropout_rate)
        
        self.encoder_layers = nn.ModuleList([EncoderLayer(d_model, num_heads, dff, dropout_rate) for _ in range(num_layers)])
        self.decoder_layers = nn.ModuleList([DecoderLayer(d_model, num_heads, dff, dropout_rate) for _ in range(num_layers)])
        
        self.final_layer = nn.Linear(d_model, target_vocab_size)
    
    def encode(self, input_seq: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        seq_len = input_seq.size(1)
        
        x = self.encoder_embedding(input_seq)
        x *= torch.sqrt(torch.tensor(self.encoder_embedding.embedding_dim, dtype=torch.float32))
        x = self.pos_encoding(x)
        
        for encoder_layer in self.encoder_layers:
            x = encoder_layer(x, mask)
        
        return x
    
    def decode(self, target_seq: torch.Tensor, enc_output: torch.Tensor, look_ahead_mask: torch.Tensor = None, padding_mask: torch.Tensor = None) -> tuple:
        seq_len = target_seq.size(1)
        
        x = self.decoder_embedding(target_seq)
        x *= torch.sqrt(torch.tensor(self.decoder_embedding.embedding_dim, dtype=torch.float32))
        x = self.pos_encoding(x)
        
        for decoder_layer in self.decoder_layers:
            x, attn_weights_block1, attn_weights_block2 = decoder_layer(x, enc_output, look_ahead_mask, padding_mask)
        
        final_output = self.final_layer(x)
        
        return final_output, attn_weights_block1, attn_weights_block2
    
    def forward(self, input_seq: torch.Tensor, target_seq: torch.Tensor, enc_padding_mask: torch.Tensor = None, look_ahead_mask: torch.Tensor = None, dec_padding_mask: torch.Tensor = None) -> tuple:
        enc_output = self.encode(input_seq, enc_padding_mask)
        final_output, attn_weights_block1, attn_weights_block2 = self.decode(target_seq, enc_output, look_ahead_mask, dec_padding_mask)
        return final_output, attn_weights_block1, attn_weights_block2