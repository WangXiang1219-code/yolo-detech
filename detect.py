import torch
from ultralytics import YOLO
import cv2
import os
from pathlib import Path

# IP102数据集中昆虫类别中英文映射字典
CLASS_NAME_MAPPING = {
    'rice leaf roller': '稻纵卷叶螟',
    'rice leaf caterpillar': '稻叶毛虫',
    'paddy stem maggot': '稻飞虱',
    'asiatic rice borer': '二化螟',
    'yellow rice borer': '三化螟',
    'rice gall midge': '稻瘿蚊',
    'Rice Stemfly': '稻茎蝇',
    'brown plant hopper': '褐飞虱',
    'white backed plant hopper': '白背飞虱',
    'small brown plant hopper': '灰飞虱',
    'rice water weevil': '稻水象甲',
    'rice leafhopper': '稻叶蝉',
    'grain spreader thrips': '稻蓟马',
    'rice shell pest': '稻壳虫',
    'grub': '蛴螬',
    'mole cricket': '蝼蛄',
    'wireworm': '金针虫',
    'white margined moth': '白边蛾',
    'black cutworm': '黑切根虫',
    'large cutworm': '大切根虫',
    'yellow cutworm': '黄切根虫',
    'red spider': '红蜘蛛',
    'corn borer': '玉米螟',
    'army worm': '粘虫',
    'aphids': '蚜虫',
    'Potosiabre vitarsis': '紫缘天牛',
    'peach borer': '桃蛀螟',
    'english grain aphid': '麦长管蚜',
    'green bug': '绿盲蝽',
    'bird cherry-oataphid': '麦二叉蚜',
    'wheat blossom midge': '小麦花瘿蚊',
    'penthaleus major': '麦圆叶爪螨',
    'longlegged spider mite': '长足蜘蛛螨',
    'wheat phloeothrips': '小麦皮蓟马',
    'wheat sawfly': '小麦叶蜂',
    'cerodonta denticornis': '麦秆蝇',
    'beet fly': '甜菜潜叶蝇',
    'flea beetle': '跳甲',
    'cabbage army worm': '菜青虫',
    'beet army worm': '甜菜夜蛾',
    'Beet spot flies': '甜菜斑蝇',
    'meadow moth': '草地螟',
    'beet weevil': '甜菜象甲',
    'sericaorient alismots chulsky': '东方金龟子',
    'alfalfa weevil': '苜蓿象甲',
    'flax budworm': '亚麻蕾跳甲',
    'alfalfa plant bug': '苜蓿盲蝽',
    'tarnished plant bug': '牧草盲蝽',
    'Locustoidea': '蝗总科',
    'lytta polita': '芫菁',
    'legume blister beetle': '豆类 blister beetle',
    'blister beetle': '斑蝥',
    'therioaphis maculata Buckton': '大豆蚜',
    'odontothrips loti': '豆蓟马',
    'Thrips': '蓟马',
    'alfalfa seed chalcid': '苜蓿籽蜂',
    'Pieris canidia': '菜粉蝶',
    'Apolygus lucorum': '三点盲蝽',
    'Limacodidae': '刺蛾科',
    'Viteus vitifoliae': '葡萄根瘤蚜',
    'Colomerus vitis': '葡萄叶蝉',
    'Brevipoalpus lewisi McGregor': '勒维斯短须螨',
    'oides decempunctata': '十点叶蝉',
    'Polyphagotars onemus latus': '广胸网蝽',
    'Pseudococcus comstocki Kuwana': '康氏粉蚧',
    'parathrene regalis': '松透翅蛾',
    'Ampelophaga': '葡萄天蛾',
    'Lycorma delicatula': '斑衣蜡蝉',
    'Xylotrechus': '天牛属',
    'Cicadella viridis': '大青叶蝉',
    'Miridae': '盲蝽科',
    'Trialeurodes vaporariorum': '温室白粉虱',
    'Erythroneura apicalis': '葡萄斑叶蝉',
    'Papilio xuthus': '柑橘凤蝶',
    'Panonchus citri McGregor': '柑橘始叶螨',
    'Phyllocoptes oleiverus ashmead': '橄榄瘿螨',
    'Icerya purchasi Maskell': '吹绵蚧',
    'Unaspis yanonensis': '矢尖蚧',
    'Ceroplastes rubens': '红蜡蚧',
    'Chrysomphalus aonidum': '圆蚧',
    'Parlatoria zizyphus Lucus': '枣球蚧',
    'Nipaecoccus vastalor': '橘腺绒蚧',
    'Aleurocanthus spiniferus': '黑刺粉虱',
    'Tetradacus c Bactrocera minax ': '橘小实蝇',
    'Dacus dorsalis(Hendel)': '桔大实蝇',
    'Bactrocera tsuneonis': '瓜实蝇',
    'Prodenia litura': '斜纹夜蛾',
    'Adristyrannus': '阿迪斯暴蝇',
    'Phyllocnistis citrella Stainton': '柑橘潜叶蛾',
    'Toxoptera citricidus': '桔蚜',
    'Toxoptera aurantii': '茶蚜',
    'Aphis citricola Vander Goot': '桔长蚜',
    'Scirtothrips dorsalis Hood': '橘硬蓟马',
    'Dasineura sp': '瘿蚊属',
    'Lawana imitata Melichar': '拟白斑叶蝉',
    'Salurnis marginella Guerr': '茶角盲蝽',
    'Deporaus marginatus Pascoe': '茶角象',
    'Chlumetia transversa': '茶黄毒蛾',
    'Mango flat beak leafhopper': '杧果平头叶蝉',
    'Rhytidodera bowrinii white': '杧果白条叶蝉',
    'Sternochetus frigidus': '杧果果核象甲',
    'Cicadellidae': '叶蝉科'
}

def detect_with_model_defaults(model_path, source_dir, output_dir="./results/detection"):
    """
    使用训练好的YOLOv8模型对图像进行检测，使用模型默认设置

    Args:
        model_path (str): 模型路径（如 ./result/best.pt）
        source_dir (str): 待检测图像所在目录
        output_dir (str): 输出结果目录
    """
    # 创建输出目录
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # 加载模型
    model = YOLO(model_path)
    
    # 获取类别名称（从ip102.yaml中读取）
    with open('./IP102_YOLOv5/ip102.yaml', 'r', encoding='utf-8') as f:
        import yaml
        data = yaml.safe_load(f)
        class_names = data['names']

    print(f"模型加载成功")
    print(f"支持的类别数量: {len(class_names)}")

    # 遍历源目录中的所有图片（支持jpg/jpeg和png格式）
    image_extensions = ["*.jpg", "*.jpeg", "*.png"]
    image_files = []
    source_path = Path(source_dir)
    
    for ext in image_extensions:
        image_files.extend(source_path.glob(ext))
    
    if not image_files:
        print(f"在 {source_dir} 目录中未找到图片文件")
        return
    
    print(f"找到 {len(image_files)} 个图片文件")
    
    for img_path in image_files:
        print(f"\n正在处理: {img_path.name}")

        # 读取图像
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"无法读取图像: {img_path}")
            continue

        # 获取图像尺寸
        height, width = image.shape[:2]
        print(f"图像尺寸: {width}x{height}")

        # 执行推理，使用模型默认设置
        results = model(image, save=False)  # 不自动保存，手动处理

        # 获取检测结果
        result = results[0]  # 第一个结果
        
        # 输出检测到的对象数量
        num_detections = len(result.boxes)
        print(f"检测到 {num_detections} 个对象")

        # 绘制检测框和标签
        detection_count = 0
        for box in result.boxes:
            # 获取边界框坐标（x1, y1, x2, y2）
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            
            # 获取类别索引和置信度
            cls_id = int(box.cls[0].cpu().numpy())
            conf = float(box.conf[0].cpu().numpy())

            # 获取英文类别名称
            english_name = class_names[cls_id]
            
            # 获取中文类别名称
            chinese_name = CLASS_NAME_MAPPING.get(english_name, english_name)

            # 在终端输出检测结果
            print(f"  检测到: {chinese_name} (置信度: {conf:.3f})")
            detection_count += 1

            # 在图像上绘制矩形框和标签
            color = (0, 255, 0)  # 绿色
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            label = f"{english_name} ({conf:.2f})"
            cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        if detection_count == 0:
            print(f"  未检测到任何对象")

        # 保存结果图像
        output_path = Path(output_dir) / img_path.name
        cv2.imwrite(str(output_path), image)
        print(f"检测结果已保存至: {output_path}")

    print("\n所有图像检测完成！")


if __name__ == "__main__":
    # 设置参数
    model_path = "best(wen_yolov8).pt"
    source_dir = "./test_images"  # 替换为你的测试图像目录
    output_dir = "./results/detection"

    detect_with_model_defaults(model_path, source_dir, output_dir)

    #已完成的模型v8性能好于v11