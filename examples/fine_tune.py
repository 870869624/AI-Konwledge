import torch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.chat_model import ChatModel, ChatModelTrainer
from src.data import ChatDataset


def main():
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'chat_model.pth')
    new_data = [
        ("今天好开心", "开心就好！保持好心情！"),
        ("今天好开心", "太好了！分享一下开心的事吧！"),
        ("我想学习编程", "编程很有趣！可以从Python开始。"),
        ("我想学习编程", "学习编程需要耐心和练习，加油！"),
        ("推荐一部电影", "推荐《肖申克的救赎》，很经典！"),
        ("推荐一部电影", "《阿甘正传》很不错，值得一看！"),
        ("我想减肥", "减肥需要健康饮食和运动，加油！"),
        ("我想减肥", "坚持就是胜利！祝你成功！"),
        ("心情不好", "别难过，找朋友聊聊吧。"),
        ("心情不好", "一切都会好起来的，抱抱你！"),
        ("工作好累", "休息一下吧，身体最重要。"),
        ("工作好累", "劳逸结合，别太累了！"),
        ("周末愉快", "周末愉快！好好享受！"),
        ("周末愉快", "祝你周末过得开心！"),
        ("祝你好运", "谢谢！也祝你好运！"),
        ("祝你好运", "谢谢！借你吉言！"),
    ]
    
    print("=" * 50)
    print("      模型微调")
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
    
    print("2. 准备微调数据...")
    print(f"新增 {len(new_data)} 条对话数据")
    
    dataset = ChatDataset(model.tokenizer)
    for input_text, target_text in new_data:
        dataset.data.append((model.tokenizer.encode(input_text), model.tokenizer.encode(target_text)))
    
    print(f"总数据集大小: {len(dataset)} 条对话")
    print()
    
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=lambda x: ChatDataset.collate_fn(x, model.pad_token_id)
    )
    
    print("3. 开始微调...")
    print("使用较小的学习率进行微调...")
    
    trainer = ChatModelTrainer(model, learning_rate=1e-4)
    
    num_epochs = 30
    for epoch in range(num_epochs):
        loss = trainer.train_epoch(dataloader)
        
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{num_epochs} - Loss: {loss:.4f}")
    
    print("微调完成！")
    print()
    
    print("4. 保存微调后的模型...")
    model.save(model_path)
    print(f"模型已保存到: {model_path}")
    print()
    
    print("5. 测试微调效果...")
    test_inputs = [
        "今天好开心", "我想学习编程", "推荐一部电影", 
        "心情不好", "工作好累", "周末愉快"
    ]
    
    for test_input in test_inputs:
        generated = model.generate(test_input, max_len=30, temperature=0.7, top_k=3)
        print(f"输入: {test_input}")
        print(f"输出: {generated}")
        print()


if __name__ == "__main__":
    main()