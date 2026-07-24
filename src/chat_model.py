import torch
import torch.nn as nn
import torch.nn.functional as F
from src.transformer import Transformer
from src.utils import create_masks, Tokenizer


class ChatModel(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int = 4, d_model: int = 128, num_heads: int = 4, dff: int = 512, dropout_rate: float = 0.1):
        super().__init__()
        self.transformer = Transformer(
            num_layers=num_layers,
            d_model=d_model,
            num_heads=num_heads,
            dff=dff,
            input_vocab_size=vocab_size,
            target_vocab_size=vocab_size,
            dropout_rate=dropout_rate
        )
        self.vocab_size = vocab_size
        self.tokenizer = Tokenizer(vocab_size)
        self.pad_token_id = self.tokenizer.special_tokens['<PAD>']
        self.start_token_id = self.tokenizer.special_tokens['<START>']
        self.end_token_id = self.tokenizer.special_tokens['<END>']
    
    def forward(self, input_seq: torch.Tensor, target_seq: torch.Tensor) -> tuple:
        enc_padding_mask, combined_mask, dec_padding_mask = create_masks(input_seq, target_seq, self.pad_token_id)
        output, attn_weights_block1, attn_weights_block2 = self.transformer(
            input_seq, target_seq, enc_padding_mask, combined_mask, dec_padding_mask
        )
        return output, attn_weights_block1, attn_weights_block2
    
    def generate(self, input_text: str, max_len: int = 50, temperature: float = 0.5, top_k: int = 0) -> str:
        self.eval()
        input_ids = self.tokenizer.encode(input_text).unsqueeze(0)
        
        target_ids = torch.tensor([[self.start_token_id]], dtype=torch.long)
        
        with torch.no_grad():
            enc_output = self.transformer.encode(input_ids)
            
            for _ in range(max_len):
                look_ahead_mask = self._create_look_ahead_mask(target_ids.size(1))
                
                output, _, _ = self.transformer.decode(target_ids, enc_output, look_ahead_mask)
                
                next_token_logits = output[:, -1, :] / temperature
                
                if top_k > 0:
                    top_k_values, top_k_indices = torch.topk(next_token_logits, top_k)
                    next_token_idx = torch.multinomial(F.softmax(top_k_values[0], dim=-1), 1)
                    next_token = top_k_indices[0, next_token_idx]
                else:
                    next_token = torch.argmax(next_token_logits, dim=-1)
                
                next_token = next_token.unsqueeze(0)
                target_ids = torch.cat([target_ids, next_token], dim=1)
                
                if next_token.item() == self.end_token_id:
                    break
        
        generated_text = self.tokenizer.decode(target_ids[0])
        self.train()
        return generated_text
    
    def _create_look_ahead_mask(self, size: int) -> torch.Tensor:
        mask = torch.triu(torch.ones(size, size), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask.unsqueeze(0).unsqueeze(0)
    
    def save(self, path: str) -> None:
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        checkpoint = {
            'vocab_size': self.vocab_size,
            'num_layers': self.transformer.encoder_layers.__len__(),
            'd_model': self.transformer.encoder_layers[0].mha.d_model,
            'num_heads': self.transformer.encoder_layers[0].mha.num_heads,
            'dff': self.transformer.encoder_layers[0].ffn.dense1.out_features,
            'dropout_rate': 0.1,
            'state_dict': self.state_dict()
        }
        torch.save(checkpoint, path)
    
    @classmethod
    def load(cls, path: str) -> 'ChatModel':
        checkpoint = torch.load(path, map_location='cpu')
        model = cls(
            vocab_size=checkpoint['vocab_size'],
            num_layers=checkpoint['num_layers'],
            d_model=checkpoint['d_model'],
            num_heads=checkpoint['num_heads'],
            dff=checkpoint['dff'],
            dropout_rate=checkpoint['dropout_rate']
        )
        model.load_state_dict(checkpoint['state_dict'])
        return model


class ChatModelTrainer:
    def __init__(self, model: ChatModel, learning_rate: float = 1e-4):
        self.model = model
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=model.pad_token_id)
    
    def train_step(self, input_seq: torch.Tensor, target_seq: torch.Tensor) -> float:
        self.model.train()
        self.optimizer.zero_grad()
        
        target_input = target_seq[:, :-1]
        target_output = target_seq[:, 1:]
        
        predictions, _, _ = self.model(input_seq, target_input)
        
        loss = self.loss_fn(predictions.reshape(-1, self.model.vocab_size), target_output.reshape(-1))
        
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def train_epoch(self, dataloader: torch.utils.data.DataLoader) -> float:
        total_loss = 0.0
        num_batches = 0
        
        for batch in dataloader:
            input_seq, target_seq = batch
            loss = self.train_step(input_seq, target_seq)
            total_loss += loss
            num_batches += 1
        
        return total_loss / num_batches if num_batches > 0 else 0.0