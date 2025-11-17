"""提取并汇总所有模型的训练和验证指标。"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict

# 自动添加项目根目录到 Python 路径
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))


def extract_yolov8_metrics(csv_path: Path) -> Dict[str, Any]:
    """从 YOLOv8 results.csv 提取最后一行指标。"""
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        if not rows:
            return {}
        last_row = rows[-1]
    
    return {
        "epoch": int(last_row["epoch"]),
        "precision": float(last_row["metrics/precision(B)"]),
        "recall": float(last_row["metrics/recall(B)"]),
        "mAP50": float(last_row["metrics/mAP50(B)"]),
        "mAP50-95": float(last_row["metrics/mAP50-95(B)"]),
        "train_box_loss": float(last_row["train/box_loss"]),
        "train_cls_loss": float(last_row["train/cls_loss"]),
        "val_box_loss": float(last_row["val/box_loss"]),
        "val_cls_loss": float(last_row["val/cls_loss"]),
    }


def extract_rt_detr_metrics(csv_path: Path) -> Dict[str, Any]:
    """从 RT-DETR results.csv 提取最后一行指标。"""
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        if not rows:
            return {}
        last_row = rows[-1]
    
    return {
        "epoch": int(last_row["epoch"]),
        "precision": float(last_row["metrics/precision(B)"]),
        "recall": float(last_row["metrics/recall(B)"]),
        "mAP50": float(last_row["metrics/mAP50(B)"]),
        "mAP50-95": float(last_row["metrics/mAP50-95(B)"]),
        "train_giou_loss": float(last_row["train/giou_loss"]),
        "train_cls_loss": float(last_row["train/cls_loss"]),
        "val_giou_loss": float(last_row["val/giou_loss"]),
        "val_cls_loss": float(last_row["val/cls_loss"]),
    }


def extract_faster_rcnn_metrics(json_path: Path) -> Dict[str, Any]:
    """从 Faster R-CNN training_history.json 提取最后一条记录。"""
    with json_path.open("r", encoding="utf-8") as f:
        history = json.load(f)
        if not history:
            return {}
        last_record = history[-1]
    
    # 查找所有可能的字段名
    precision = (
        last_record.get("detection_precision") or
        last_record.get("precision") or
        0.0
    )
    recall = (
        last_record.get("detection_recall") or
        last_record.get("recall") or
        0.0
    )
    
    return {
        "epoch": last_record.get("epoch", 0),
        "precision": precision,
        "recall": recall,
        "mAP": last_record.get("detection_mAP", 0.0),
        "mAP50": last_record.get("detection_mAP_50", 0.0),
        "mAP75": last_record.get("detection_mAP_75", 0.0),
        "mAP50-95": last_record.get("detection_mAP", 0.0),  # 使用 mAP 作为近似
        "classification_precision": last_record.get("classification_precision", 0.0),
        "classification_recall": last_record.get("classification_recall", 0.0),
        "classification_f1": last_record.get("classification_f1", 0.0),
        "classification_accuracy": last_record.get("classification_accuracy", 0.0),
        "train_loss": last_record.get("train_loss", 0.0),
    }


def main() -> None:
    experiments_dir = _project_root / "experiments"
    all_metrics = {}
    
    # YOLOv8
    yolov8_csv = experiments_dir / "yolov8" / "agropest_finetune" / "results.csv"
    if yolov8_csv.exists():
        all_metrics["YOLOv8"] = {
            "source": "training_results",
            "metrics": extract_yolov8_metrics(yolov8_csv),
        }
        print(f"✓ Extracted YOLOv8 metrics from {yolov8_csv}")
    
    # RT-DETR
    rt_detr_csv = experiments_dir / "rt_detr" / "agropest_rtdetr" / "results.csv"
    if rt_detr_csv.exists():
        all_metrics["RT-DETR"] = {
            "source": "training_results",
            "metrics": extract_rt_detr_metrics(rt_detr_csv),
        }
        print(f"✓ Extracted RT-DETR metrics from {rt_detr_csv}")
    
    # Faster R-CNN
    frcnn_json = experiments_dir / "faster_rcnn" / "training_history.json"
    if frcnn_json.exists():
        all_metrics["Faster_R-CNN"] = {
            "source": "training_results",
            "metrics": extract_faster_rcnn_metrics(frcnn_json),
        }
        print(f"✓ Extracted Faster R-CNN metrics from {frcnn_json}")
    
    # EfficientDet - 检查是否有评估结果
    efficientdet_dir = experiments_dir / "efficientdet"
    if efficientdet_dir.exists():
        # 检查是否有评估结果文件
        eval_files = list(efficientdet_dir.glob("*_metrics.json"))
        if eval_files:
            with eval_files[0].open("r", encoding="utf-8") as f:
                eval_data = json.load(f)
                all_metrics["EfficientDet"] = {
                    "source": "evaluation_results",
                    "metrics": eval_data,
                }
                print(f"✓ Extracted EfficientDet metrics from {eval_files[0]}")
        else:
            all_metrics["EfficientDet"] = {
                "source": "training_complete",
                "metrics": {
                    "status": "Training completed (50 epochs), evaluation needed",
                    "checkpoint": "efficientdet_best.pth",
                },
            }
            print("⚠ EfficientDet training complete, but no evaluation results found")
    
    # HOG+SVM - 检查是否有评估结果
    hog_svm_dir = experiments_dir / "hog_svm"
    if hog_svm_dir.exists():
        eval_files = list(hog_svm_dir.glob("*_metrics.json"))
        if eval_files:
            with eval_files[0].open("r", encoding="utf-8") as f:
                eval_data = json.load(f)
                all_metrics["HOG_SVM"] = {
                    "source": "evaluation_results",
                    "metrics": eval_data,
                }
                print(f"✓ Extracted HOG+SVM metrics from {eval_files[0]}")
        else:
            all_metrics["HOG_SVM"] = {
                "source": "not_evaluated",
                "metrics": {
                    "status": "Model exists but not evaluated",
                },
            }
            print("⚠ HOG+SVM model exists but no evaluation results found")
    
    # 保存汇总结果
    output_path = experiments_dir / "all_metrics_summary.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"✓ All metrics saved to {output_path}")
    print(f"{'='*60}\n")
    
    # 打印汇总表格
    print("\n📊 模型指标汇总 (Training/Validation):")
    print("=" * 100)
    print(f"{'模型':<20} {'Epoch':<8} {'mAP@0.5':<12} {'mAP@0.5:0.95':<15} {'Precision':<12} {'Recall':<12}")
    print("-" * 100)
    
    for model_name, data in all_metrics.items():
        metrics = data.get("metrics", {})
        epoch = metrics.get("epoch", metrics.get("status", "N/A"))
        map50 = metrics.get("mAP50", metrics.get("mAP", "N/A"))
        map50_95 = metrics.get("mAP50-95", "N/A")
        precision = metrics.get("precision", metrics.get("detection_precision", "N/A"))
        recall = metrics.get("recall", metrics.get("detection_recall", "N/A"))
        
        if isinstance(map50, (int, float)):
            map50 = f"{map50:.4f}"
        if isinstance(map50_95, (int, float)):
            map50_95 = f"{map50_95:.4f}"
        if isinstance(precision, (int, float)):
            precision = f"{precision:.4f}"
        if isinstance(recall, (int, float)):
            recall = f"{recall:.4f}"
        
        print(f"{model_name:<20} {str(epoch):<8} {str(map50):<12} {str(map50_95):<15} {str(precision):<12} {str(recall):<12}")
    
    print("=" * 100)
    print("\n💡 注意:")
    print("  - 这些指标来自训练/验证集，不是测试集")
    print("  - 要获得测试集指标，需要运行评估脚本:")
    print("    python scripts/evaluate_*.py --split test --save-json experiments/<model>/test_metrics.json")
    print()


if __name__ == "__main__":
    main()

