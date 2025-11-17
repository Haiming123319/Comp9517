"""更新指标汇总，包含测试集结果。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# 自动添加项目根目录到 Python 路径
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))


def load_test_metrics(metrics_path: Path) -> dict:
    """加载测试集指标。"""
    if not metrics_path.exists():
        return {}
    
    try:
        with metrics_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"⚠️  无法读取 {metrics_path}: {e}")
        return {}


def main() -> None:
    experiments_dir = _project_root / "experiments"
    
    # 加载现有的汇总
    summary_path = experiments_dir / "all_metrics_summary.json"
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as f:
            all_metrics = json.load(f)
    else:
        all_metrics = {}
    
    # 测试集指标文件路径
    test_metrics_files = {
        "YOLOv8": experiments_dir / "yolov8" / "test_metrics.json",
        "RT-DETR": experiments_dir / "rt_detr" / "test_metrics.json",
        "Faster_R-CNN": experiments_dir / "faster_rcnn" / "test_metrics.json",
        "EfficientDet": experiments_dir / "efficientdet" / "test_metrics.json",
        "HOG_SVM": experiments_dir / "hog_svm" / "test_metrics.json",
    }
    
    # 更新每个模型的测试集指标
    updated = False
    for model_name, test_path in test_metrics_files.items():
        test_data = load_test_metrics(test_path)
        if test_data:
            if model_name not in all_metrics:
                all_metrics[model_name] = {}
            
            if "test_metrics" not in all_metrics[model_name]:
                all_metrics[model_name]["test_metrics"] = {}
            
            all_metrics[model_name]["test_metrics"] = test_data
            all_metrics[model_name]["test_available"] = True
            updated = True
            print(f"✓ 更新 {model_name} 的测试集指标")
        else:
            if model_name in all_metrics:
                all_metrics[model_name]["test_available"] = False
    
    if updated:
        # 保存更新后的汇总
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(all_metrics, f, indent=2)
        print(f"\n✓ 指标汇总已更新: {summary_path}")
    else:
        print("\n⚠️  没有找到新的测试集指标文件")
    
    # 生成更新后的报告
    print("\n" + "="*80)
    print("📊 测试集指标汇总")
    print("="*80)
    
    for model_name, test_path in test_metrics_files.items():
        test_data = load_test_metrics(test_path)
        if test_data:
            print(f"\n{model_name}:")
            if "detection" in test_data:
                det = test_data["detection"]
                map50 = det.get("metrics/mAP50(B)", det.get("mAP50", det.get("mAP", "N/A")))
                map50_95 = det.get("metrics/mAP50-95(B)", det.get("mAP50-95", det.get("mAP", "N/A")))
                precision = det.get("metrics/precision(B)", det.get("precision", "N/A"))
                recall = det.get("metrics/recall(B)", det.get("recall", "N/A"))
                print(f"  检测指标:")
                print(f"    mAP@0.5: {map50}")
                print(f"    mAP@0.5:0.95: {map50_95}")
                print(f"    Precision: {precision}")
                print(f"    Recall: {recall}")
            
            if "classification" in test_data:
                cls = test_data["classification"]
                print(f"  分类指标:")
                print(f"    Precision: {cls.get('precision', 'N/A')}")
                print(f"    Recall: {cls.get('recall', 'N/A')}")
                print(f"    F1: {cls.get('f1', 'N/A')}")
                print(f"    Accuracy: {cls.get('accuracy', 'N/A')}")
        else:
            print(f"\n{model_name}: ⏳ 等待评估...")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    main()

