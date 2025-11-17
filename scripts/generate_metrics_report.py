"""生成完整的模型指标报告，包含检测和分类指标。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# 自动添加项目根目录到 Python 路径
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))


def main() -> None:
    summary_path = _project_root / "experiments" / "all_metrics_summary.json"
    
    if not summary_path.exists():
        print("❌ 请先运行 scripts/extract_all_metrics.py 生成指标汇总")
        return
    
    with summary_path.open("r", encoding="utf-8") as f:
        all_metrics = json.load(f)
    
    print("\n" + "="*100)
    print("📊 AgroPest-12 检测项目 - 模型指标完整报告")
    print("="*100)
    
    # 1. 检测指标 (Object Detection Metrics)
    print("\n🧩 1. 检测指标 (Object Detection Metrics)")
    print("-"*100)
    print(f"{'模型':<20} {'Epoch':<8} {'mAP@0.5':<12} {'mAP@0.5:0.95':<15} {'Precision':<12} {'Recall':<12} {'mAP@0.75':<12}")
    print("-"*100)
    
    for model_name, data in all_metrics.items():
        metrics = data.get("metrics", {})
        
        if "status" in metrics:
            print(f"{model_name:<20} {'-':<8} {'需要评估':<12} {'需要评估':<15} {'需要评估':<12} {'需要评估':<12} {'需要评估':<12}")
            continue
        
        epoch = metrics.get("epoch", "N/A")
        map50 = metrics.get("mAP50", metrics.get("mAP", "N/A"))
        map50_95 = metrics.get("mAP50-95", metrics.get("mAP", "N/A"))
        precision = metrics.get("precision", "N/A")
        recall = metrics.get("recall", "N/A")
        map75 = metrics.get("mAP75", "N/A")
        
        # 格式化数值
        if isinstance(map50, (int, float)):
            map50 = f"{map50:.4f}"
        if isinstance(map50_95, (int, float)):
            map50_95 = f"{map50_95:.4f}"
        if isinstance(precision, (int, float)):
            precision = f"{precision:.4f}"
        if isinstance(recall, (int, float)):
            recall = f"{recall:.4f}"
        if isinstance(map75, (int, float)):
            map75 = f"{map75:.4f}"
        
        print(f"{model_name:<20} {str(epoch):<8} {str(map50):<12} {str(map50_95):<15} {str(precision):<12} {str(recall):<12} {str(map75):<12}")
    
    # 2. 分类指标 (Classification Metrics)
    print("\n🧩 2. 分类指标 (Classification Metrics)")
    print("-"*100)
    print(f"{'模型':<20} {'Precision':<12} {'Recall':<12} {'F1 Score':<12} {'Accuracy':<12}")
    print("-"*100)
    
    for model_name, data in all_metrics.items():
        metrics = data.get("metrics", {})
        
        if "status" in metrics:
            print(f"{model_name:<20} {'需要评估':<12} {'需要评估':<12} {'需要评估':<12} {'需要评估':<12}")
            continue
        
        cls_precision = metrics.get("classification_precision", "N/A")
        cls_recall = metrics.get("classification_recall", "N/A")
        cls_f1 = metrics.get("classification_f1", "N/A")
        cls_acc = metrics.get("classification_accuracy", "N/A")
        
        # 格式化数值
        if isinstance(cls_precision, (int, float)):
            cls_precision = f"{cls_precision:.4f}"
        if isinstance(cls_recall, (int, float)):
            cls_recall = f"{cls_recall:.4f}"
        if isinstance(cls_f1, (int, float)):
            cls_f1 = f"{cls_f1:.4f}"
        if isinstance(cls_acc, (int, float)):
            cls_acc = f"{cls_acc:.4f}"
        
        print(f"{model_name:<20} {str(cls_precision):<12} {str(cls_recall):<12} {str(cls_f1):<12} {str(cls_acc):<12}")
    
    # 3. 训练损失 (Training Loss)
    print("\n🧩 3. 训练损失 (Training Loss)")
    print("-"*100)
    
    for model_name, data in all_metrics.items():
        metrics = data.get("metrics", {})
        
        if "status" in metrics:
            print(f"{model_name:<20}: {metrics.get('status', 'N/A')}")
            continue
        
        train_loss = metrics.get("train_loss", metrics.get("train_box_loss", metrics.get("train_giou_loss", "N/A")))
        val_loss = metrics.get("val_box_loss", metrics.get("val_giou_loss", "N/A"))
        
        if isinstance(train_loss, (int, float)):
            train_loss = f"{train_loss:.4f}"
        if isinstance(val_loss, (int, float)):
            val_loss = f"{val_loss:.4f}"
        
        print(f"{model_name:<20}: Train Loss = {train_loss}, Val Loss = {val_loss}")
    
    # 4. 状态总结
    print("\n🧩 4. 模型状态总结")
    print("-"*100)
    
    for model_name, data in all_metrics.items():
        source = data.get("source", "unknown")
        metrics = data.get("metrics", {})
        
        if source == "training_results":
            epoch = metrics.get("epoch", "N/A")
            print(f"✓ {model_name:<20}: 训练完成 (Epoch {epoch}), 验证集指标可用")
        elif source == "training_complete":
            print(f"⚠ {model_name:<20}: 训练完成，但需要运行评估脚本生成指标")
        elif source == "not_evaluated":
            print(f"❌ {model_name:<20}: 模型存在但未评估")
        else:
            print(f"❓ {model_name:<20}: 状态未知")
    
    # 5. 下一步建议
    print("\n🧩 5. 下一步建议")
    print("-"*100)
    print("要获得完整的测试集指标，请运行以下评估脚本：")
    print()
    
    eval_commands = [
        ("YOLOv8", "python scripts/evaluate_yolov8.py --weights experiments/yolov8/agropest_finetune/weights/best.pt --data agropest.yaml --split test --save-json experiments/yolov8/test_metrics.json"),
        ("RT-DETR", "python scripts/evaluate_rt_detr.py --weights experiments/rt_detr/agropest_rtdetr/weights/best.pt --data agropest.yaml --split test --save-json experiments/rt_detr/test_metrics.json"),
        ("Faster R-CNN", "python scripts/evaluate_faster_rcnn.py --checkpoint experiments/faster_rcnn/faster_rcnn_best.pth --split test --save-json experiments/faster_rcnn/test_metrics.json"),
        ("EfficientDet", "python scripts/evaluate_efficientdet.py --checkpoint experiments/efficientdet/efficientdet_best.pth --split test --save-json experiments/efficientdet/test_metrics.json"),
        ("HOG+SVM", "python scripts/evaluate_hog_svm.py --model experiments/hog_svm/hog_svm_model.pkl --split test --save-json experiments/hog_svm/test_metrics.json"),
    ]
    
    for model_name, cmd in eval_commands:
        if model_name in all_metrics:
            print(f"  {model_name}:")
            print(f"    {cmd}")
            print()
    
    print("="*100)
    print("\n💡 提示:")
    print("  - 当前显示的指标来自训练/验证集")
    print("  - 测试集指标需要通过评估脚本生成")
    print("  - 所有指标已保存到: experiments/all_metrics_summary.json")
    print()


if __name__ == "__main__":
    main()

