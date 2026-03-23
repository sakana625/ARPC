import os
from PIL import Image

input_dir = "/code/ARPC-main/pic/0805"
output_dir = "/code/ARPC-main/pic/0805"

os.makedirs(output_dir, exist_ok=True)

for filename in os.listdir(input_dir):
    if filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
        img_path = os.path.join(input_dir, filename)
        save_path = os.path.join(output_dir, filename)

        try:
            with Image.open(img_path) as img:
                img = img.convert("RGB")  # 防止有些图片模式不一致
                img_resized = img.resize((256, 256), Image.BICUBIC)
                img_resized.save(save_path)
                print(f"Processed: {filename}")
        except Exception as e:
            print(f"Failed: {filename}, Error: {e}")