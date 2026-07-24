import torch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.chat_model import ChatModel


def main():
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'chat_model.pth')
    
    print("=" * 50)
    print("      ChatBot - 交互式聊天界面")
    print("=" * 50)
    print()
    
    if os.path.exists(model_path):
        print(f"正在加载模型: {model_path}")
        model = ChatModel.load(model_path)
        print("模型加载成功！")
    else:
        print("未找到预训练模型，使用新模型")
        model = ChatModel(vocab_size=500)
    
    print()
    print("提示: 输入 'exit' 或 'quit' 退出聊天")
    print("输入 'clear' 清空对话")
    print()
    
    conversation_history = []
    
    while True:
        user_input = input("你: ")
        
        if user_input.lower() in ['exit', 'quit']:
            print("ChatBot: 再见！祝你一切顺利！")
            break
        
        if user_input.lower() == 'clear':
            conversation_history = []
            print("对话已清空")
            print()
            continue
        
        if not user_input.strip():
            continue
        
        conversation_history.append(f"你: {user_input}")
        
        response = model.generate(user_input, max_len=30, temperature=0.8, top_k=3)
        
        conversation_history.append(f"ChatBot: {response}")
        
        print(f"ChatBot: {response}")
        print()
    
    print("\n对话结束")


if __name__ == "__main__":
    main()