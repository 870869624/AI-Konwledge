import torch
import torch.nn as nn
import torch.nn.functional as F
from src.chat_model import ChatModel


class DistillationLoss(nn.Module):
    def __init__(self, alpha: float = 0.5, temperature: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.temperature = temperature
        self.ce_loss = nn.CrossEntropyLoss()
    
    def forward(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        hard_loss = self.ce_loss(student_logits.reshape(-1, student_logits.size(-1)), labels.reshape(-1))
        
        student_probs = F.log_softmax(student_logits / self.temperature, dim=-1)
        teacher_probs = F.softmax(teacher_logits / self.temperature, dim=-1)
        
        soft_loss = F.kl_div(student_probs, teacher_probs, reduction='batchmean') * (self.temperature ** 2)
        
        total_loss = self.alpha * soft_loss + (1 - self.alpha) * hard_loss
        
        return total_loss


class DistillationTrainer:
    def __init__(self, teacher_model: ChatModel, student_model: ChatModel, learning_rate: float = 1e-4, alpha: float = 0.5, temperature: float = 2.0):
        self.teacher_model = teacher_model
        self.student_model = student_model
        self.optimizer = torch.optim.Adam(student_model.parameters(), lr=learning_rate)
        self.loss_fn = DistillationLoss(alpha=alpha, temperature=temperature)
        
        self.teacher_model.eval()
    
    def train_step(self, input_seq: torch.Tensor, target_seq: torch.Tensor) -> float:
        self.student_model.train()
        self.optimizer.zero_grad()
        
        target_input = target_seq[:, :-1]
        target_output = target_seq[:, 1:]
        
        with torch.no_grad():
            teacher_output, _, _ = self.teacher_model(input_seq, target_input)
        
        student_output, _, _ = self.student_model(input_seq, target_input)
        
        loss = self.loss_fn(student_output, teacher_output, target_output)
        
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


def create_teacher_student_pair(vocab_size: int) -> tuple:
    teacher_model = ChatModel(
        vocab_size=vocab_size,
        num_layers=6,
        d_model=256,
        num_heads=8,
        dff=1024,
        dropout_rate=0.1
    )
    
    student_model = ChatModel(
        vocab_size=vocab_size,
        num_layers=2,
        d_model=64,
        num_heads=2,
        dff=256,
        dropout_rate=0.1
    )
    
    return teacher_model, student_model


class SelfDistillationTrainer:
    def __init__(self, model: ChatModel, learning_rate: float = 1e-4, alpha: float = 0.3, temperature: float = 2.0):
        self.model = model
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        self.loss_fn = DistillationLoss(alpha=alpha, temperature=temperature)
    
    def train_step(self, input_seq: torch.Tensor, target_seq: torch.Tensor) -> float:
        self.model.train()
        self.optimizer.zero_grad()
        
        target_input = target_seq[:, :-1]
        target_output = target_seq[:, 1:]
        
        with torch.no_grad():
            self.model.eval()
            teacher_output, _, _ = self.model(input_seq, target_input)
        
        self.model.train()
        student_output, _, _ = self.model(input_seq, target_input)
        
        loss = self.loss_fn(student_output, teacher_output, target_output)
        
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