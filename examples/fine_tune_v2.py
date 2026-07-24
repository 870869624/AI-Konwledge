import torch
import torch.nn as nn
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.chat_model import ChatModel, ChatModelTrainer
from src.data import ChatDataset


def evaluate(model, test_data):
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for input_text, target_text in test_data:
            generated = model.generate(input_text, max_len=50, temperature=0.5, top_k=2)
            
            target_tokens = target_text.strip()
            generated_tokens = generated.strip()
            
            if target_tokens in generated_tokens or generated_tokens in target_tokens:
                correct += 1
            total += 1
    
    model.train()
    return correct / total if total > 0 else 0.0


def main():
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'chat_model.pth')
    
    print("=" * 50)
    print("      模型微调 (改进版)")
    print("=" * 50)
    print()
    
    print("1. 加载预训练模型...")
    if os.path.exists(model_path):
        model = ChatModel.load(model_path)
        print(f"模型加载成功！参数数量: {sum(p.numel() for p in model.parameters()):,}")
    else:
        print("未找到预训练模型，创建新模型")
        model = ChatModel(vocab_size=500)
    
    print()
    
    print("2. 准备数据集...")
    dataset = ChatDataset(model.tokenizer)
    
    train_size = int(len(dataset) * 0.8)
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    print(f"训练集: {train_size} 条")
    print(f"验证集: {val_size} 条")
    print()
    
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True,
        collate_fn=lambda x: ChatDataset.collate_fn(x, model.pad_token_id)
    )
    
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=8,
        collate_fn=lambda x: ChatDataset.collate_fn(x, model.pad_token_id)
    )
    
    print("3. 开始训练...")
    print("使用学习率调度器和早停机制...")
    print()
    
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    loss_fn = nn.CrossEntropyLoss(ignore_index=model.pad_token_id)
    
    best_val_loss = float('inf')
    patience = 10
    counter = 0
    
    num_epochs = 100
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        num_batches = 0
        
        for batch in train_dataloader:
            input_seq, target_seq = batch
            optimizer.zero_grad()
            
            target_input = target_seq[:, :-1]
            target_output = target_seq[:, 1:]
            
            predictions, _, _ = model(input_seq, target_input)
            loss = loss_fn(predictions.reshape(-1, model.vocab_size), target_output.reshape(-1))
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            num_batches += 1
        
        avg_train_loss = train_loss / num_batches
        
        model.eval()
        val_loss = 0.0
        val_batches = 0
        
        with torch.no_grad():
            for batch in val_dataloader:
                input_seq, target_seq = batch
                target_input = target_seq[:, :-1]
                target_output = target_seq[:, 1:]
                
                predictions, _, _ = model(input_seq, target_input)
                loss = loss_fn(predictions.reshape(-1, model.vocab_size), target_output.reshape(-1))
                
                val_loss += loss.item()
                val_batches += 1
        
        avg_val_loss = val_loss / val_batches
        scheduler.step()
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{num_epochs}")
            print(f"  训练Loss: {avg_train_loss:.4f}")
            print(f"  验证Loss: {avg_val_loss:.4f}")
            
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                model.save(model_path)
                print("  ✓ 模型已更新！")
                counter = 0
            else:
                counter += 1
                print(f"  ⚠️ 验证Loss未下降 ({counter}/{patience})")
                
                if counter >= patience:
                    print("  ✋ 早停触发，停止训练")
                    break
        
        print()
    
    print("训练完成！")
    print()
    
    print("4. 测试生成效果...")
    test_inputs = [
        ("你好", "你好！"),
        ("你是谁", "我是"),
        ("谢谢", "不客气"),
        ("再见", "再见"),
        ("hello", "Hi"),
        ("how are you", "I'm"),
        ("今天好开心", "开心"),
        ("我想学习编程", "编程"),
        ("推荐一部电影", "推荐"),
        ("心情不好", "别难过"),
        ("工作好累", "休息"),
        ("周末愉快", "周末"),
    ]
    
    model.eval()
    for input_text, expected_keyword in test_inputs:
        generated = model.generate(input_text, max_len=30, temperature=0.6, top_k=3)
        match = "✓" if expected_keyword in generated else "✗"
        print(f"{match} 输入: {input_text}")
        print(f"   输出: {generated}")
        print()
    
    model.train()


if __name__ == "__main__":
    main()