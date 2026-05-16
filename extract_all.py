import os
import zipfile
from PIL import Image
import io

# ====== 配置 ======
JARS_DIR = "./jars"          # 存放所有 jar / jar.disabled 文件
OUTPUT_DIR = "./mc_textures" # 输出目录
# ==================

os.makedirs(OUTPUT_DIR, exist_ok=True)

image_count = 0
mod_count = 0

def extract_textures_from_jar(jar_path):
    global image_count, mod_count
    jar_filename = os.path.basename(jar_path)
    print(f"正在处理: {jar_filename}")
    total = 0
    try:
        with zipfile.ZipFile(jar_path, 'r') as z:
            # 遍历 jar 内所有文件
            for file_info in z.infolist():
                path = file_info.filename
                if not path.endswith('.png'):
                    continue
                # 只处理符合 assets/<命名空间>/textures/... 的路径
                parts = path.split('/')
                if len(parts) < 4 or parts[0] != 'assets' or parts[2] != 'textures':
                    continue
                
                namespace = parts[1]  # 这就是模组/原版的命名空间
                # textures 之后的相对路径，例如 items/tomato.png
                texture_path = '/'.join(parts[3:])

                # 读取图片
                img_data = z.read(file_info)
                try:
                    img = Image.open(io.BytesIO(img_data))
                except:
                    continue

                # 只要 16x16 的图
                if img.size == (16, 16):
                    # 保存到 mc_textures/<命名空间>/<texture_path>
                    save_path = os.path.join(OUTPUT_DIR, namespace, texture_path)
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)

                    img = img.convert("RGBA")
                    img.save(save_path)
                    total += 1

        if total > 0:
            image_count += total
            mod_count += 1
            print(f"  ✅ 提取了 {total} 张 16x16 图片")
    except Exception as e:
        print(f"  ❌ 处理失败: {e}")

# 遍历 jars 文件夹，处理 .jar 和 .jar.disabled
for root, dirs, files in os.walk(JARS_DIR):
    for file in files:
        if file.lower().endswith('.jar') or file.lower().endswith('.jar.disabled'):
            jar_path = os.path.join(root, file)
            extract_textures_from_jar(jar_path)

print(f"\n🎉 全部提取完成！图片已保存到 {OUTPUT_DIR}，共 {mod_count} 个模组，{image_count} 张图片")