import torch
import numpy as np
from model import GPT, GPTConfig
import json

# 加载数据
data = np.load('train_data.npz', allow_pickle=True)
sequences = data['sequences']

with open('meta.json', 'r') as f:
    tag_vocab = json.load(f)

# 计算 vocab_size
vocab_size = 256 + len(tag_vocab)  # 0~255 颜色 + 标签

# 计算 max_tag_len 和 block_size
max_tag_len = 0
for seq in sequences:
    tag_len = 0
    for v in seq:
        if v <= 255:  # 像素值范围
            break
        tag_len += 1
    max_tag_len = max(max_tag_len, tag_len)

block_size = max_tag_len + 256  # 标签 + 256 个像素

# 填充序列到统一长度
train_data = []
for seq in sequences:
    if len(seq) < block_size:
        seq = list(seq) + [256] * (block_size - len(seq))  # [PAD] id = 256
    else:
        seq = list(seq[:block_size])
    train_data.append(seq)

train_data = torch.tensor(train_data, dtype=torch.long)
n = len(train_data)

# 模型配置
config = GPTConfig(
    vocab_size=vocab_size,
    block_size=block_size,
    n_embd=128,
    n_head=4,
    n_layer=4,
    dropout=0.1,
    bias=True
)
model = GPT(config)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

batch_size = 32
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

print(f"设备: {device}, 样本数: {n}, vocab_size: {vocab_size}, block_size: {block_size}")

for step in range(30000):
    ix = torch.randint(0, n, (batch_size,))
    x = train_data[ix, :-1].to(device)
    y = train_data[ix, 1:].to(device)
    logits, loss = model(x, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 10 == 0:
        print(f"step {step}, loss {loss.item():.4f}", end='\r')

torch.save(model.state_dict(), 'pixel_gpt.pt')
print("\n训练完成，模型已保存！")