import torch
from ultralytics import YOLO
import os
import shutil

def train_ip102():
    """
    使用YOLOv11训练IP102昆虫数据集
    """
    # 检查CUDA是否可用
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA不可用，无法使用GPU进行训练")
    
    # 加载预训练的YOLOv11n模型
    # YOLOv11模型会自动从Ultralytics下载
    model = YOLO('yolo11n.pt')
    
    # 数据集配置文件路径
    data_yaml = './IP102_YOLOv5/ip102.yaml'
    
    # 训练参数配置
    training_params = {
        'data': data_yaml,           # 数据集配置文件
        'epochs': 100,               # 训练轮数
        'imgsz': 640,                # 输入图像大小
        'batch': 16,                 # 批次大小
        'project': './result',       # 训练结果保存路径
        'name': 'ip102_yolo11',     # 实验名称
        'device': '0',  # 强制使用GPU设备0
        'patience': 10  # 早停机制：如果验证指标在10个epoch内没有改善，则停止训练
    }
    
    print("开始训练YOLOv11模型...")
    print(f"使用的设备: GPU (CUDA)")
    print(f"训练参数: {training_params}")
    
    # 开始训练
    results = model.train(**training_params)
    
    print("训练完成!")
    
    # 复制最佳模型到result文件夹根目录并重命名为best.pt
    best_model_src = './result/ip102_yolo11/weights/best.pt'
    best_model_dst = './result/best.pt'
    
    if os.path.exists(best_model_src):
        shutil.copy2(best_model_src, best_model_dst)
        print(f"最佳模型已保存至: {best_model_dst}")
        
        # 删除除了best.pt之外的其他权重文件以节省空间
        shutil.rmtree('./result/ip102_yolo11/weights')
        os.makedirs('./result/ip102_yolo11/weights')
        shutil.move(best_model_dst, './result/ip102_yolo11/weights/best.pt')
        
        # 保留训练图表等重要指标图像
        print("训练图表和指标已保存至: ./result/ip102_yolo11/")
    else:
        print("正在保存模型...")
        model.save('./result/best.pt')
        print("模型已保存至: ./result/best.pt")

if __name__ == '__main__':
    train_ip102()