import pandas as pd
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端避免FigureCanvasInterAgg错误
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def analyze_model_fitting(csv_path):
    """
    分析模型拟合情况，判断是否存在过拟合
    """
    # 读取训练结果CSV文件
    df = pd.read_csv(csv_path)
    
    # 创建图表
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('模型训练过程分析', fontsize=16)
    
    # 1. 训练损失和验证损失对比
    axes[0, 0].plot(df['epoch'], df['train/box_loss'], label='Train Box Loss')
    axes[0, 0].plot(df['epoch'], df['val/box_loss'], label='Val Box Loss')
    axes[0, 0].set_title('Box Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # 2. 分类损失
    axes[0, 1].plot(df['epoch'], df['train/cls_loss'], label='Train Class Loss')
    axes[0, 1].plot(df['epoch'], df['val/cls_loss'], label='Val Class Loss')
    axes[0, 1].set_title('Classification Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # 3. mAP指标
    axes[1, 0].plot(df['epoch'], df['metrics/mAP50(B)'], label='mAP@0.5')
    axes[1, 0].plot(df['epoch'], df['metrics/mAP50-95(B)'], label='mAP@0.5:0.95')
    axes[1, 0].set_title('mAP Metrics')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('mAP')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # 4. 精度和召回率
    axes[1, 1].plot(df['epoch'], df['metrics/precision(B)'], label='Precision')
    axes[1, 1].plot(df['epoch'], df['metrics/recall(B)'], label='Recall')
    axes[1, 1].set_title('Precision and Recall')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Score')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('./result/ip102_yolov88/training_analysis.png')
    plt.close()  # 关闭图表以释放内存
    
    # 打印最终几个epoch的指标，分析是否存在过拟合
    print("最后5个epoch的指标:")
    print(df.tail(5)[['epoch', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)', 'train/box_loss', 'val/box_loss']])
    
    # 计算最后几个epoch的指标变化趋势
    last_5_epochs = df.tail(5)
    
    # mAP趋势
    map50_trend = np.polyfit(last_5_epochs['epoch'], last_5_epochs['metrics/mAP50(B)'], 1)[0]
    map50_95_trend = np.polyfit(last_5_epochs['epoch'], last_5_epochs['metrics/mAP50-95(B)'], 1)[0]
    
    print(f"\nmAP趋势分析:")
    print(f"mAP@0.5 趋势: {'上升' if map50_trend > 0 else '下降'} ({map50_trend:.6f})")
    print(f"mAP@0.5:0.95 趋势: {'上升' if map50_95_trend > 0 else '下降'} ({map50_95_trend:.6f})")
    
    # 损失趋势
    train_loss_trend = np.polyfit(last_5_epochs['epoch'], last_5_epochs['train/box_loss'], 1)[0]
    val_loss_trend = np.polyfit(last_5_epochs['epoch'], last_5_epochs['val/box_loss'], 1)[0]
    
    print(f"\n损失趋势分析:")
    print(f"训练损失趋势: {'上升' if train_loss_trend > 0 else '下降'} ({train_loss_trend:.6f})")
    print(f"验证损失趋势: {'上升' if val_loss_trend > 0 else '下降'} ({val_loss_trend:.6f})")
    
    # 判断是否存在过拟合
    if val_loss_trend > 0 and train_loss_trend < 0:
        print("\n结论: 存在过拟合现象")
    elif map50_trend < 0 or map50_95_trend < 0:
        print("\n结论: 模型性能开始下降，可能存在问题")
    else:
        print("\n结论: 模型训练正常，未发现明显过拟合")

if __name__ == "__main__":
    # 分析训练结果
    csv_path = "./result/ip102_yolov88/results.csv"
    analyze_model_fitting(csv_path)