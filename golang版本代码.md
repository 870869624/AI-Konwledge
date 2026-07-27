```python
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
```

```go
package main

import "fmt"

type Tokenizer struct {
	vocabSize     int
	specialTokens map[string]int
	tokenToID     map[string]int
	idToToken     map[int]string
}

// NewTokenizer 创建一个新的 Tokenizer 实例
func NewTokenizer(vocabSize int) *Tokenizer {
	t := &Tokenizer{
		vocabSize: vocabSize,
		specialTokens: map[string]int{
			"<PAD>":   0,
			"<START>": 1,
			"<END>":   2,
			"<UNK>":   3,
		},
		tokenToID: make(map[string]int),
		idToToken: make(map[int]string),
	}

	// 添加普通词（ID 从 4 到 vocabSize-1）
	for i := 4; i < vocabSize; i++ {
		token := fmt.Sprintf("word_%d", i)
		t.tokenToID[token] = i
		t.idToToken[i] = token
	}

	// 添加特殊 token（覆盖或插入，确保它们存在）
	for token, idx := range t.specialTokens {
		t.tokenToID[token] = idx
		t.idToToken[idx] = token
	}

	return t
}
```