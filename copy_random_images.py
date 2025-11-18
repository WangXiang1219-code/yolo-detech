import os
import shutil
import random
from pathlib import Path

def copy_random_images(source_dir, target_dir, num_images=10):
    """
    从源目录中随机抽取指定数量的图片复制到目标目录
    
    Args:
        source_dir (str): 源目录路径
        target_dir (str): 目标目录路径
        num_images (int): 抽取的图片数量，默认10张
    """
    # 创建目标目录
    Path(target_dir).mkdir(parents=True, exist_ok=True)
    
    # 获取源目录中所有图片文件
    source_path = Path(source_dir)
    image_files = list(source_path.glob("*.jpg")) + list(source_path.glob("*.png")) + list(source_path.glob("*.jpeg"))
    
    # 检查图片数量是否足够
    if len(image_files) < num_images:
        print(f"警告: 源目录中只有 {len(image_files)} 张图片，少于所需的 {num_images} 张")
        num_images = len(image_files)
    
    # 随机抽取指定数量的图片
    selected_images = random.sample(image_files, num_images)
    
    # 复制图片到目标目录
    for img_file in selected_images:
        target_file = Path(target_dir) / img_file.name
        shutil.copy2(img_file, target_file)
        print(f"已复制: {img_file.name}")
    
    print(f"成功复制 {len(selected_images)} 张图片到 {target_dir}")

if __name__ == "__main__":
    # 设置源目录和目标目录
    source_directory = "./IP102_YOLOv5/images/val"
    target_directory = "./test_images"
    
    # 随机抽取10张图片
    copy_random_images(source_directory, target_directory, 10)