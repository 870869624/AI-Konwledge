import torch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.chat_model import ChatModel
from src.utils import Tokenizer


def main():
    vocab_size = 100
    
    tokenizer = Tokenizer(vocab_size)
    
    print("=== 创建聊天模型 ===")
    model = ChatModel(vocab_size=vocab_size)
    print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
    
    print("\n=== 测试模型生成 ===")
    test_input = "hello world"
    generated = model.generate(test_input)
    print(f"输入: {test_input}")
    print(f"输出: {generated}")
    
    print("\n=== 测试Tokenizer ===")
    text = "hello world this is a test"
    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)
    print(f"原始文本: {text}")
    print(f"编码后: {encoded}")
    print(f"解码后: {decoded}")


if __name__ == "__main__":
    main()