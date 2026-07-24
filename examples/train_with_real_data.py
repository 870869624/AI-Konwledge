import torch
import sys
import os
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.chat_model import ChatModel, ChatModelTrainer
from src.data import ChatDataset


def main():
    vocab_size = 500
    num_epochs = 50
    batch_size = 8
    learning_rate = 1e-3
    
    print("=" * 50)
    print("      使用真实数据训练聊天模型")
    print("=" * 50)
    print()
    
    print("1. 初始化模型...")
    model = ChatModel(
        vocab_size=vocab_size,
        num_layers=4,
        d_model=128,
        num_heads=4,
        dff=512,
        dropout_rate=0.1
    )
    print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
    print()
    
    print("2. 创建数据集...")
    dataset = ChatDataset(model.tokenizer)
    print(f"数据集大小: {len(dataset)} 条对话")
    print()
    
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda x: ChatDataset.collate_fn(x, model.pad_token_id)
    )
    
    print("3. 开始训练...")
    trainer = ChatModelTrainer(model, learning_rate=learning_rate)
    
    for epoch in range(num_epochs):
        loss = trainer.train_epoch(dataloader)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{num_epochs} - Loss: {loss:.4f}")
    
    print("训练完成！")
    print()
    
    model_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, 'chat_model.pth')
    
    print(f"4. 保存模型到: {model_path}")
    model.save(model_path)
    print("模型保存成功！")
    print()
    
    print("5. 测试生成...")
    test_inputs = ["你好", "你是谁", "谢谢", "再见", "hello", "how are you"]
    
    for test_input in test_inputs:
        generated = model.generate(test_input, max_len=30, temperature=0.8, top_k=3)
        print(f"输入: {test_input}")
        print(f"输出: {generated}")
        print()


if __name__ == "__main__":
    main()