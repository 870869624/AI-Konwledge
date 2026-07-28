import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)


def create_padding_mask(seq: torch.Tensor, pad_token_id: int) -> torch.Tensor:
    mask = (seq == pad_token_id).unsqueeze(1).unsqueeze(2)
    return mask


def create_look_ahead_mask(size: int) -> torch.Tensor:
    mask = torch.triu(torch.ones(size, size), diagonal=1)
    mask = mask.masked_fill(mask == 1, float('-inf'))
    return mask


def create_masks(inp_seq: torch.Tensor, tar_seq: torch.Tensor, pad_token_id: int) -> tuple:
    enc_padding_mask = create_padding_mask(inp_seq, pad_token_id)
    dec_padding_mask = create_padding_mask(inp_seq, pad_token_id)

    look_ahead_mask = create_look_ahead_mask(tar_seq.size(1))
    dec_target_padding_mask = create_padding_mask(tar_seq, pad_token_id)
    combined_mask = torch.max(dec_target_padding_mask, look_ahead_mask)

    return enc_padding_mask, combined_mask, dec_padding_mask


class Tokenizer:
    COMMON_WORDS = [
        '你', '我', '他', '她', '它', '是', '在', '有', '不', '会',
        '能', '想', '说', '看', '听', '问', '答', '好', '坏', '大',
        '小', '多', '少', '上', '下', '左', '右', '前', '后', '今',
        '明', '昨', '天', '地', '人', '心', '爱', '恨', '喜', '怒',
        '哀', '乐', '吃', '喝', '玩', '睡', '走', '跑', '飞', '学',
        '工', '作', '家', '朋', '友', '父', '母', '子', '女', '兄',
        '弟', '姐', '妹', '老', '师', '同', '学', '医', '生', '护',
        '士', '司', '机', '厨', '师', '教', '师', '学', '生', '顾',
        '客', '服', '务', '员', '商', '人', '钱', '物', '书', '笔',
        '电', '脑', '手', '机', '网', '络', '游', '戏', '音', '乐',
        '电', '影', '动', '画', '体', '育', '运', '动', '旅', '游',
        '食', '物', '水', '果', '蔬', '菜', '肉', '鱼', '蛋', '奶',
        '面', '包', '饭', '汤', '茶', '酒', '咖', '啡', '汽', '水',
        '这', '是', '测', '试', '，', '！',
        'hello', 'hi', 'good', 'morning', 'afternoon', 'evening',
        'thank', 'you', 'please', 'sorry', 'yes', 'no', 'okay',
        'how', 'are', 'you', 'what', 'is', 'your', 'name',
        'I', 'am', 'from', 'like', 'love', 'happy', 'sad',
        'goodbye', 'see', 'you', 'later', 'today', 'tomorrow',
        'yesterday', 'time', 'day', 'week', 'month', 'year',
        '谢', '再', '见', '谁', '叫', '名', '字', '帮', '忙', '可',
        '以', '请', '问', '需', '要', '什', '么', '天', '气', '今',
        '现', '在', '几', '点', '对', '不', '起', '抱', '歉', '没',
        '法', '查', '看', '实', '时', '祝', '你', '有', '美', '好',
        '的', '一', '切', '顺', '利', '期', '待', '次', '聊', '天',
        '明', '晚', '好', '梦', '休', '息', '饿', '了', '去', '吃',
        '点', '东', '西', '注', '意', '身', '体', '健', '康', '美',
        '食', '让', '人', '心', '情', '变', '好', '累', '休', '要',
        '太', '过', '开', '心', '真', '为', '高', '兴', '继', '续',
        '保', '持', '难', '过', '别', '一', '切', '都', '会', '起',
        '来', '抱', '抱', '有', '什', '不', '跟', '我', '说', '喜',
        '欢', '学', '习', '新', '知', '识', '交', '流', '数', '字',
        '世', '界', '随', '时', '服', '务', '年', '龄', '概', '念',
        '限', '制', '家', '人', '传', '统', '意', '义', '上', '的',
        '唱', '歌', '跳', '舞', '实', '体', '音', '各', '种', '类',
        '型', '带', '给', '快', '乐', '很', '看', '过', '推', '荐',
        '娱', '乐', '方', '式', '比', '赛', '精', '彩', '健', '棒',
        '哪', '里', '互', '联', '网', '生', '活', '互', '联', '网',
        '技', '术', '帮', '助', '解', '决', '问', '题', '编', '程',
        '理', '解', '知', '识', '进', '步', '每', '天', '朋', '友',
        '可', '爱', '动', '物', '净', '化', '空', '气', '绿', '色',
        '使', '人', '舒', '畅', '今', '工', '作', '一', '直', '待',
        '命', '等', '你', '找', '周', '末', '打', '算', '放', '松',
        '爱', '好', '乐', '趣', '人', '工', '智', '能', '神', '奇',
        '改', '变', '生', '活', '便', '捷', '写', '诗', '试', '尝',
        '讲', '笑', '话', '冷', '哈', '哈', '颜', '色', '蓝', '代',
        '表', '宁', '静', '每', '种', '都', '美', '季', '节', '春',
        '万', '物', '复', '苏', '去', '过', '旅', '行', '数', '字',
        '里', '旅', '行', '需', '不', '要', '吃', '东', '西', '解',
        '各', '种', '美', '食', '推', '荐', '给', '睡', '过', '觉',
        '随', '时', '待', '命', '做', '梦', '听', '你', '讲', '梦',
        '快', '乐', '被', '需', '要', '心', '态', '保', '持', '好',
        '心', '情', '幸', '福', '简', '单', '内', '心', '满', '足',
        '平', '静', '烦', '恼', '没', '有', '解', '决', '忘', '记',
        '记', '住', '我', '们', '的', '对', '话', '记', '忆', '力',
        '变', '老', '永', '葆', '青', '春', '死', '亡', '只', '要',
        '有', '人', '使', '用', '就', '存', '在', '相', '信', '爱',
        '情', '美', '好', '事', '情', '值', '得', '变', '得', '更',
        '好', '感', '情', '真', '实', '尽', '力', '理', '解', '关',
        '心', '哭', '倾', '听', '悲', '伤', '心', '疼', '笑', '文',
        '字', '表', '达', '开', '心', '害', '怕', '保', '护', '无',
        '所', '畏', '惧', '希', '望', '帮', '助', '更', '多', '人',
        '和', '平', '大', '家', '都', '幸', '福', '梦', '想', '成',
        '为', '更', '好', '助', '手', '需', '要', '帮', '助', '的',
        '人', '！', '。', '？', '，', '！', '、', '"', "'", 'Hi',
        'There', 'How', 'can', 'I', 'help', 'you', 'today', 'Nice',
        'to', 'meet', 'you', 'What', 'can', 'I', 'do', 'for', 'you',
        'Hey', "'s", 'your', 'day', 'going', 'Have', 'a', 'great',
        'day', 'How', "'s", 'everything', 'Hope', 'you', 'had', 'a',
        'nice', 'day', 'I', "'m", 'doing', 'well', 'thanks', 'How',
        'about', 'you', 'great', 'can', 'assist', 'You', "'re", 'welcome',
        'No', 'problem', 'Happy', 'to', 'help', 'It', "'s", 'okay',
        'No', 'worries', 'at', 'all', 'Have', 'a', 'wonderful', 'day',
        'Bye', 'Take', 'care', 'soon', 'Go', 'get', 'something', 'to',
        'eat', 'important', 'Have', 'a', 'nice', 'meal', 'Bon', 'appetit',
        'Take', 'a', 'rest', 'You', 'deserve', 'it', 'Rest', 'well',
        'recharge', 'That', "'s", 'wonderful', 'to', 'hear', 'Cheer', 'up',
        'alone', "can", "'t", 'check', 'Please', 'look', 'at', 'your',
        'device', "Sorry", "don", "'t", 'have', 'real', '-', 'time', 'clock',
        'so', "don", "'t", 'apply', 'to', 'me', 'everywhere', 'online',
        '旅行', '开阔', '眼界', '读书', '书籍', '人类', '进步', '阶梯',
        '编程', '英语', '学习', '多久', '朋友', '动物', '植物', '工作',
        '周末', '爱好', '人工智能', '写诗', '讲笑话', '颜色', '季节',
        '快乐', '幸福', '烦恼', '忘记', '变老', '死亡', '爱情', '感情',
        '哭', '笑', '害怕', '希望', '梦想'
    ]
    
    def __init__(self, vocab_size: int = 1000):
        self.vocab_size = vocab_size
        self.special_tokens = {
            '<PAD>': 0,
            '<START>': 1,
            '<END>': 2,
            '<UNK>': 3
        }
        self.token_to_id = {}
        self.id_to_token = {}
        
        for token, idx in self.special_tokens.items():
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token
        
        real_words = self.COMMON_WORDS[:vocab_size - 4]
        for i, word in enumerate[str](real_words, start=4):
            self.token_to_id[word] = i
            self.id_to_token[i] = word
        
        for i in range(4 + len(real_words), vocab_size):
            self.token_to_id[f'word_{i}'] = i
            self.id_to_token[i] = f'word_{i}'

    def _tokenize(self, text: str) -> list:
        tokens = []
        i = 0
        while i < len(text):
            found = False
            for j in range(min(5, len(text) - i), 0, -1):
                candidate = text[i:i+j]
                if candidate in self.token_to_id:
                    tokens.append(candidate)
                    i += j
                    found = True
                    break
            if not found:
                tokens.append(text[i])
                i += 1
        return tokens

    def encode(self, text: str) -> torch.Tensor:
        tokens = self._tokenize(text)
        ids = [self.token_to_id.get(token, self.special_tokens['<UNK>']) for token in tokens]
        ids = [self.special_tokens['<START>']] + ids + [self.special_tokens['<END>']]
        return torch.tensor(ids, dtype=torch.long)

    def decode(self, ids: torch.Tensor) -> str:
        tokens = []
        for idx in ids:
            idx = idx.item() if isinstance(idx, torch.Tensor) else idx
            if idx == self.special_tokens['<END>']:
                break
            if idx not in [self.special_tokens['<PAD>'], self.special_tokens['<START>']]:
                tokens.append(self.id_to_token.get(idx, '<UNK>'))
        return ''.join(tokens)