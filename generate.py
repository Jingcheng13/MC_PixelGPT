import torch
import numpy as np
from PIL import Image
from model import GPT, GPTConfig
import json

# 加载标签映射
with open('meta.json', 'r') as f:
    tag_vocab = json.load(f)

# 加载全局调色板
global_palette = np.load('global_palette.npy')   # shape (255, 3)

# 计算 max_tag_len
data = np.load('train_data.npz', allow_pickle=True)
sequences = data['sequences']
max_tag_len = 0
for seq in sequences:
    tag_len = 0
    for v in seq:
        if v <= 255:
            break
        tag_len += 1
    max_tag_len = max(max_tag_len, tag_len)

vocab_size = 256 + len(tag_vocab)
block_size = max_tag_len + 256

config = GPTConfig(
    vocab_size=vocab_size,
    block_size=block_size,
    n_embd=128,
    n_head=4,
    n_layer=4,
    dropout=0.0,
    bias=True
)
model = GPT(config)
model.load_state_dict(torch.load('pixel_gpt.pt'))
model.eval()

# ── 输入你想生成的标签（改成你数据里实际有的标签） ──
# 这里示例中应该使用 'item'，不是 'items'，否则模型会看到一个未在训练中出现的标签组合
input_tags = ['minecraft', 'item', 'baked_potato']  
tag_ids = []
unknown_tags = []
for t in input_tags:
    if t not in tag_vocab:
        unknown_tags.append(t)
    tid = tag_vocab.get(t, tag_vocab['[UNK]'])
    tag_ids.append(tid)

if unknown_tags:
    print('⚠️ 发现未知标签:', unknown_tags)
    print('请检查 meta.json 中可用的标签，或改成训练数据中出现的标签组合。')

# 填充标签至 max_tag_len
while len(tag_ids) < max_tag_len:
    tag_ids.append(tag_vocab['[PAD]'])

x = torch.tensor([tag_ids], dtype=torch.long)
output = model.generate(x, max_new_tokens=256, temperature=0.8)
pixels = output[0, max_tag_len:].tolist()

# ── 用调色板还原颜色 ──
img = Image.new('RGBA', (16, 16))
for idx, p in enumerate(pixels):
    y, x_coord = divmod(idx, 16)
    if p == 255:                     # 透明
        img.putpixel((x_coord, y), (0, 0, 0, 0))
    else:
        # 有可能模型生成了不在 0~254 的非法值，做一次 clamp
        p = min(max(p, 0), 254)
        r, g, b = global_palette[p]
        img.putpixel((x_coord, y), (int(r), int(g), int(b), 255))

img.save('generated.png')
print("🎉 生成完成！图片已保存为 generated.png")
# 打印原始像素矩阵（数字版）
print("像素索引矩阵 (16x16):")
for row in range(16):
    row_pixels = pixels[row*16 : (row+1)*16]
    # 格式化每个数字占3位，方便对齐
    print(' '.join(f"{p:3d}" for p in row_pixels))