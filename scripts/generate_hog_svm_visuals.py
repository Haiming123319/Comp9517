"""为 HOG+SVM 生成可视化图像（混淆矩阵、PR 曲线等）。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 自动添加项目根目录到 Python 路径
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_curve
import yaml

from src.datasets.agropest import AgroPestDataset
from src.evaluation.matching import greedy_match_iou
from src.models.hog_svm import HOGSVMDetector
import cv2
import torch


def load_class_names(data_root: Path) -> list[str]:
    """从 data.yaml 或 agropest.yaml 加载类别名称。"""
    yaml_path = data_root / "data.yaml"
    if not yaml_path.exists():
        yaml_path = Path("agropest.yaml")
    
    if yaml_path.exists():
        with yaml_path.open("r", encoding="utf-8") as f:
            data_cfg = yaml.safe_load(f)
        return data_cfg.get("names", [])
    return []


def plot_confusion_matrix(y_true: list[int], y_pred: list[int], class_names: list[str], output_path: Path) -> None:
    """绘制混淆矩阵。"""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Count"},
    )
    plt.xlabel("Predicted", fontsize=12)
    plt.ylabel("True", fontsize=12)
    plt.title("HOG+SVM Confusion Matrix", fontsize=14, fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✓ Confusion matrix saved to {output_path}")


def plot_detection_metrics(metrics: dict, output_path: Path) -> None:
    """绘制检测指标柱状图。"""
    precision = metrics.get("precision", 0.0)
    recall = metrics.get("recall", 0.0)
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    metrics_dict = {
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
    }
    
    plt.figure(figsize=(8, 5))
    bars = plt.bar(metrics_dict.keys(), metrics_dict.values(), color="#4C72B0")
    plt.ylim(0, max(metrics_dict.values()) * 1.2 if metrics_dict.values() else 1)
    plt.ylabel("Score", fontsize=12)
    plt.title("HOG+SVM Detection Metrics", fontsize=14, fontweight="bold")
    for bar, value in zip(bars, metrics_dict.values()):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✓ Detection metrics saved to {output_path}")


def plot_classification_metrics(metrics: dict, output_path: Path) -> None:
    """绘制分类指标柱状图。"""
    precision = metrics.get("precision", 0.0)
    recall = metrics.get("recall", 0.0)
    f1 = metrics.get("f1", 0.0)
    accuracy = metrics.get("accuracy", 0.0)
    
    metrics_dict = {
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Accuracy": accuracy,
    }
    
    plt.figure(figsize=(8, 5))
    bars = plt.bar(metrics_dict.keys(), metrics_dict.values(), color="#55A868")
    plt.ylim(0, max(metrics_dict.values()) * 1.2 if metrics_dict.values() else 1)
    plt.ylabel("Score", fontsize=12)
    plt.title("HOG+SVM Classification Metrics", fontsize=14, fontweight="bold")
    for bar, value in zip(bars, metrics_dict.values()):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✓ Classification metrics saved to {output_path}")


def generate_visualizations_from_evaluation(
    model_path: Path,
    metrics_json_path: Path,
    data_root: Path,
    split: str,
    output_dir: Path,
    class_names: list[str],
    score_threshold: float = 0.0,
) -> None:
    """从评估结果生成可视化图像。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载评估结果
    with metrics_json_path.open("r", encoding="utf-8") as f:
        metrics = json.load(f)
    
    # 绘制检测指标
    detection_metrics = metrics.get("detection", {})
    plot_detection_metrics(detection_metrics, output_dir / "detection_metrics.png")
    
    # 绘制分类指标
    classification_metrics = metrics.get("classification", {})
    plot_classification_metrics(classification_metrics, output_dir / "classification_metrics.png")
    
    # 如果需要混淆矩阵，需要重新评估收集 y_true 和 y_pred
    # 这里我们尝试从评估结果中提取，如果没有则重新评估
    print("\n生成混淆矩阵需要重新评估以收集预测结果...")
    detector = HOGSVMDetector.load(model_path)
    dataset = AgroPestDataset(data_root=data_root, split=split)
    
    y_true = []
    y_pred = []
    
    print("收集预测结果用于混淆矩阵...")
    from tqdm import tqdm
    for idx in tqdm(range(len(dataset)), desc="Collecting predictions"):
        image, target = dataset[idx]
        
        # 转换为 numpy 数组（BGR 格式）
        if isinstance(image, torch.Tensor):
            img_array = image.permute(1, 2, 0).numpy()
            if img_array.max() <= 1.0:
                img_array = (img_array * 255).astype(np.uint8)
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        elif isinstance(image, np.ndarray):
            img_array = image.copy()
            if len(img_array.shape) == 3 and img_array.shape[0] == 3:
                img_array = np.transpose(img_array, (1, 2, 0))
            if img_array.max() <= 1.0:
                img_array = (img_array * 255).astype(np.uint8)
            if len(img_array.shape) == 3 and img_array.shape[2] == 3:
                img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        else:
            img_array = np.array(image)
            if img_array.max() <= 1.0:
                img_array = (img_array * 255).astype(np.uint8)
            if len(img_array.shape) == 3 and img_array.shape[2] == 3:
                img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        
        # 检测
        detections = detector.detect(img_array, score_threshold=score_threshold)
        
        # 匹配预测和真值
        gt_boxes = target["boxes"].numpy()
        gt_labels = target["labels"].numpy()
        
        if len(detections) > 0 and len(gt_boxes) > 0:
            pred_boxes = np.array([[d[0], d[1], d[0] + d[2], d[1] + d[3]] for d in detections])
            pred_labels = np.array([d[5] for d in detections])
            
            matches = greedy_match_iou(
                torch.from_numpy(gt_boxes),
                torch.from_numpy(pred_boxes),
                iou_threshold=0.5,
            )
            
            for gt_idx, pred_idx in matches:
                y_true.append(int(gt_labels[gt_idx]))
                y_pred.append(int(pred_labels[pred_idx]))
    
    # 绘制混淆矩阵
    if y_true and y_pred:
        plot_confusion_matrix(y_true, y_pred, class_names, output_dir / "confusion_matrix.png")
    else:
        print("⚠️  没有匹配的预测结果，跳过混淆矩阵生成")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate visualizations for HOG+SVM evaluation results.")
    parser.add_argument("--model", type=str, required=True, help="Path to HOG+SVM model.")
    parser.add_argument("--metrics-json", type=str, required=True, help="Path to evaluation metrics JSON.")
    parser.add_argument("--data-root", type=str, default="data", help="Dataset root directory.")
    parser.add_argument("--split", type=str, default="test", choices=["train", "valid", "test"], help="Dataset split.")
    parser.add_argument("--output-dir", type=str, default="experiments/hog_svm/figures", help="Output directory for figures.")
    parser.add_argument("--score-threshold", type=float, default=0.0, help="Detection score threshold.")
    
    args = parser.parse_args()
    
    # 加载类别名称
    class_names = load_class_names(Path(args.data_root))
    if not class_names:
        raise ValueError(f"Could not load class names from {args.data_root}")
    
    print(f"Loaded {len(class_names)} classes: {class_names}")
    
    # 生成可视化
    generate_visualizations_from_evaluation(
        model_path=Path(args.model),
        metrics_json_path=Path(args.metrics_json),
        data_root=Path(args.data_root),
        split=args.split,
        output_dir=Path(args.output_dir),
        class_names=class_names,
        score_threshold=args.score_threshold,
    )
    
    print(f"\n✓ All visualizations saved to {args.output_dir}")


if __name__ == "__main__":
    main()



