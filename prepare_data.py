import os
import numpy as np
from PIL import Image
import json
from sklearn.cluster import KMeans
from scipy.spatial import cKDTree

IMAGE_DIR = "./mc_textures"
OUTPUT_META = "meta.json"
TRANSPARENT = 255          # 透明像素的索引
NUM_COLORS = 255           # 0~254 留给真实颜色

# ── 第一遍：收集所有不透明像素的 RGB 颜色 ──
print("🔎 正在收集所有图片的颜色...")
all_colors = []
file_list = []

for root, dirs, files in os.walk(IMAGE_DIR):
    for f in files:
        if not f.lower().endswith('.png'):
            continue
        path = os.path.join(root, f)
        try:
            img = Image.open(path).convert("RGBA")
            if img.size != (16, 16):
                img = img.resize((16, 16), Image.NEAREST)
        except:
            continue
        file_list.append(path)
        for y in range(16):
            for x in range(16):
                r, g, b, a = img.getpixel((x, y))
                if a >= 128:
                    all_colors.append([r, g, b])

all_colors = np.array(all_colors, dtype=np.float32)
print(f"  收集到 {len(all_colors)} 个颜色像素，来自 {len(file_list)} 张图片")

# ── 生成全局调色板（255 种颜色） ──
print("🎨 正在生成全局调色板...")
if len(all_colors) >= NUM_COLORS:
    kmeans = KMeans(n_clusters=NUM_COLORS, random_state=42, n_init=10)
    kmeans.fit(all_colors)
    global_palette = kmeans.cluster_centers_.astype(np.uint8)
else:
    # 如果颜色数不足 255，用已有颜色填充
    global_palette = np.zeros((NUM_COLORS, 3), dtype=np.uint8)
    global_palette[:len(all_colors)] = all_colors[:NUM_COLORS]

np.save('global_palette.npy', global_palette)
print(f"  全局调色板已保存，形状: {global_palette.shape}")

# 建立快速查询树
tree = cKDTree(global_palette)

# ── 第二遍：将每张图转为带标签 + 颜色索引的序列 ──
print("📦 正在转换图片为训练序列...")
tag_vocab = {"[PAD]": 256, "[UNK]": 257}
next_tag_id = 258
max_tag_len = 0
all_sequences = []

for path in file_list:
    try:
        img = Image.open(path).convert("RGBA")
        img = img.resize((16, 16), Image.NEAREST)
    except:
        continue

    # 提取标签（最后三级路径 + 文件名去掉后缀）
    rel_path = os.path.relpath(path, IMAGE_DIR)
    parts = rel_path.replace('\\', '/').split('/')
    tags = parts[-3:] if len(parts) >= 3 else parts
    tags = [t.lower() for t in tags]
    if '.' in tags[-1]:
        tags[-1] = tags[-1].rsplit('.', 1)[0]   # 去掉 .png

    tag_ids = []
    for t in tags:
        if t not in tag_vocab:
            tag_vocab[t] = next_tag_id
            next_tag_id += 1
        tag_ids.append(tag_vocab[t])
    max_tag_len = max(max_tag_len, len(tag_ids))

    # 像素 → 调色板索引
    pixels = []
    for y in range(16):
        for x in range(16):
            r, g, b, a = img.getpixel((x, y))
            if a < 128:
                pixels.append(TRANSPARENT)
            else:
                _, idx = tree.query([r, g, b])
                pixels.append(int(idx))

    seq = tag_ids + pixels
    all_sequences.append(seq)

print(f"  最大标签长度: {max_tag_len}")
print(f"  标签词汇量: {next_tag_id}")
print(f"  总样本数: {len(all_sequences)}")

# 保存
with open(OUTPUT_META, 'w') as f:
    json.dump(tag_vocab, f)

sequences_array = np.array(all_sequences, dtype=object)
np.savez_compressed('train_data.npz', sequences=sequences_array, allow_pickle=True)
print("✅ 数据准备完成！已保存 train_data.npz、meta.json 和 global_palette.npy")