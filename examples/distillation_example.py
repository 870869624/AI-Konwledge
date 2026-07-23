import torch
import sys
import os
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.chat_model import ChatModel, ChatModelTrainer
from src.distillation import DistillationTrainer, create_teacher_student_pair
from src.utils import Tokenizer


def create_sample_data(tokenizer: Tokenizer, num_samples: int = 100):
    samples = []
    
    for i in range(num_samples):
        input_text = f"question_{i} answer"
        target_text = f"answer_{i} response"
        
        input_ids = tokenizer.encode(input_text)
        target_ids = tokenizer.encode(target_text)
        
        samples.append((input_ids, target_ids))
    
    return samples


def collate_fn(batch, pad_token_id: int):
    input_seqs = [item[0] for item in batch]
    target_seqs = [item[1] for item in batch]
    
    max_len = max(max(len(seq) for seq in input_seqs), max(len(seq) for seq in target_seqs))
    
    padded_input = torch.full((len(input_seqs), max_len), pad_token_id, dtype=torch.long)
    padded_target = torch.full((len(target_seqs), max_len), pad_token_id, dtype=torch.long)
    
    for i, seq in enumerate(input_seqs):
        padded_input[i, :len(seq)] = seq
    
    for i, seq in enumerate(target_seqs):
        padded_target[i, :len(seq)] = seq
    
    return padded_input, padded_target


def main():
    vocab_size = 150
    num_samples = 200
    num_epochs = 10
    batch_size = 8
    
    print("=== 初始化 ===")
    teacher_model, student_model = create_teacher_student_pair(vocab_size)
    
    print(f"Teacher模型参数数量: {sum(p.numel() for p in teacher_model.parameters()):,}")
    print(f"Student模型参数数量: {sum(p.numel() for p in student_model.parameters()):,}")
    
    tokenizer = teacher_model.tokenizer
    
    print("\n=== 第一步: 预训练Teacher模型 ===")
    teacher_trainer = ChatModelTrainer(teacher_model, learning_rate=1e-3)
    
    data = create_sample_data(tokenizer, num_samples=num_samples)
    
    dataloader = torch.utils.data.DataLoader(
        data,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda x: collate_fn(x, tokenizer.special_tokens['<PAD>'])
    )
    
    for epoch in range(num_epochs):
        loss = teacher_trainer.train_epoch(dataloader)
        print(f"Teacher Epoch {epoch+1}/{num_epochs} - Loss: {loss:.4f}")
    
    print("\n=== 第二步: 知识蒸馏训练Student模型 ===")
    distillation_trainer = DistillationTrainer(
        teacher_model=teacher_model,
        student_model=student_model,
        learning_rate=1e-3,
        alpha=0.5,
        temperature=2.0
    )
    
    for epoch in range(num_epochs):
        loss = distillation_trainer.train_epoch(dataloader)
        print(f"Distillation Epoch {epoch+1}/{num_epochs} - Loss: {loss:.4f}")
    
    print("\n=== 第三步: 对比生成效果 ===")
    test_inputs = ["hello", "how are you", "what is your name"]
    
    for test_input in test_inputs:
        teacher_output = teacher_model.generate(test_input, max_len=20)
        student_output = student_model.generate(test_input, max_len=20)
        
        print(f"输入: {test_input}")
        print(f"Teacher输出: {teacher_output}")
        print(f"Student输出: {student_output}")
        print()
    
    print("\n=== 模型大小对比 ===")
    teacher_params = sum(p.numel() for p in teacher_model.parameters())
    student_params = sum(p.numel() for p in student_model.parameters())
    
    print(f"Teacher模型: {teacher_params:,} 参数")
    print(f"Student模型: {student_params:,} 参数")
    print(f"压缩比例: {student_params / teacher_params:.2%}")


if __name__ == "__main__":
    main()