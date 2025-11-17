"""生成包含测试集指标的最终完整报告。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# 自动添加项目根目录到 Python 路径
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))


def format_value(value, precision=4):
    """格式化数值。"""
    if isinstance(value, (int, float)):
        if value < 0:
            return "N/A"
        return f"{value:.{precision}f}"
    return str(value)


def main() -> None:
    summary_path = _project_root / "experiments" / "all_metrics_summary.json"
    
    if not summary_path.exists():
        print("❌ 请先运行 scripts/extract_all_metrics.py 和 scripts/update_metrics_with_test_results.py")
        return
    
    with summary_path.open("r", encoding="utf-8") as f:
        all_metrics = json.load(f)
    
    print("\n" + "="*100)
    print("📊 AgroPest-12 检测项目 - 最终完整指标报告（测试集）")
    print("="*100)
    
    # 1. 检测指标对比表
    print("\n🧩 1. 检测指标对比 (Object Detection Metrics - Test Set)")
    print("-"*100)
    print(f"{'模型':<20} {'mAP@0.5':<12} {'mAP@0.5:0.95':<15} {'Precision':<12} {'Recall':<12} {'F1 Score':<12}")
    print("-"*100)
    
    for model_name in ["YOLOv8", "RT-DETR", "Faster_R-CNN", "EfficientDet", "HOG_SVM"]:
        data = all_metrics.get(model_name, {})
        test_metrics = data.get("test_metrics", {})
        
        if not test_metrics or not data.get("test_available", False):
            print(f"{model_name:<20} {'⚠️ 未评估':<12} {'⚠️ 未评估':<15} {'⚠️ 未评估':<12} {'⚠️ 未评估':<12} {'⚠️ 未评估':<12}")
            continue
        
        detection = test_metrics.get("detection", {})
        map50 = detection.get("metrics/mAP50(B)", detection.get("mAP_50", detection.get("mAP50", detection.get("mAP", 0))))
        map50_95 = detection.get("metrics/mAP50-95(B)", detection.get("mAP50-95", detection.get("mAP", 0)))
        precision = detection.get("metrics/precision(B)", detection.get("precision", "N/A"))
        recall = detection.get("metrics/recall(B)", detection.get("recall", "N/A"))
        
        # 计算 F1
        if isinstance(precision, (int, float)) and isinstance(recall, (int, float)):
            if precision + recall > 0:
                f1 = 2 * (precision * recall) / (precision + recall)
            else:
                f1 = 0.0
        else:
            f1 = "N/A"
        
        print(f"{model_name:<20} {format_value(map50):<12} {format_value(map50_95):<15} {format_value(precision):<12} {format_value(recall):<12} {format_value(f1):<12}")
    
    # 2. 分类指标对比表
    print("\n🧩 2. 分类指标对比 (Classification Metrics - Test Set)")
    print("-"*100)
    print(f"{'模型':<20} {'Precision':<12} {'Recall':<12} {'F1 Score':<12} {'Accuracy':<12}")
    print("-"*100)
    
    for model_name in ["YOLOv8", "RT-DETR", "Faster_R-CNN", "EfficientDet", "HOG_SVM"]:
        data = all_metrics.get(model_name, {})
        test_metrics = data.get("test_metrics", {})
        
        if not test_metrics or not data.get("test_available", False):
            print(f"{model_name:<20} {'⚠️ 未评估':<12} {'⚠️ 未评估':<12} {'⚠️ 未评估':<12} {'⚠️ 未评估':<12}")
            continue
        
        classification = test_metrics.get("classification", {})
        precision = classification.get("precision", "N/A")
        recall = classification.get("recall", "N/A")
        f1 = classification.get("f1", "N/A")
        accuracy = classification.get("accuracy", "N/A")
        
        print(f"{model_name:<20} {format_value(precision):<12} {format_value(recall):<12} {format_value(f1):<12} {format_value(accuracy):<12}")
    
    # 3. 详细指标（每个模型）
    print("\n🧩 3. 详细指标 (Detailed Metrics)")
    print("-"*100)
    
    for model_name in ["YOLOv8", "RT-DETR", "Faster_R-CNN", "EfficientDet", "HOG_SVM"]:
        data = all_metrics.get(model_name, {})
        test_metrics = data.get("test_metrics", {})
        
        if not test_metrics or not data.get("test_available", False):
            print(f"\n{model_name}: ⚠️ 未评估或评估未完成")
            continue
        
        print(f"\n{model_name}:")
        detection = test_metrics.get("detection", {})
        classification = test_metrics.get("classification", {})
        
        print("  检测指标:")
        for key, value in detection.items():
            if key != "note" and isinstance(value, (int, float)) and value >= 0:
                print(f"    {key}: {format_value(value)}")
            elif key == "note":
                print(f"    {key}: {value}")
        
        print("  分类指标:")
        for key, value in classification.items():
            if isinstance(value, (int, float)) and value >= 0:
                print(f"    {key}: {format_value(value)}")
    
    # 4. 模型排名
    print("\n🧩 4. 模型性能排名 (Model Rankings)")
    print("-"*100)
    
    rankings = []
    for model_name in ["YOLOv8", "RT-DETR", "Faster_R-CNN"]:
        data = all_metrics.get(model_name, {})
        test_metrics = data.get("test_metrics", {})
        
        if not test_metrics or not data.get("test_available", False):
            continue
        
        detection = test_metrics.get("detection", {})
        map50 = detection.get("metrics/mAP50(B)", detection.get("mAP_50", detection.get("mAP50", detection.get("mAP", 0))))
        
        if isinstance(map50, (int, float)) and map50 > 0:
            rankings.append((model_name, map50))
    
    rankings.sort(key=lambda x: x[1], reverse=True)
    
    print("按 mAP@0.5 排名:")
    for i, (model_name, map50) in enumerate(rankings, 1):
        print(f"  {i}. {model_name}: {format_value(map50)}")
    
    print("\n" + "="*100)
    print("💡 提示:")
    print("  - 所有指标来自测试集评估")
    print("  - EfficientDet 评估脚本需要完善实现")
    print("  - HOG+SVM 模型文件未找到")
    print("  - 完整数据保存在: experiments/all_metrics_summary.json")
    print("="*100 + "\n")


if __name__ == "__main__":
    main()

