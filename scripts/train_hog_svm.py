"""训练 HOG+SVM 基线模型。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 自动添加项目根目录到 Python 路径
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import cv2
import numpy as np
import torch
from tqdm import tqdm

from src.datasets.agropest import AgroPestDataset
from src.models.hog_svm import HOGSVMDetector


def _to_bgr_uint8(image) -> np.ndarray:
    """将输入(PIL/np/tensor)统一成 OpenCV BGR uint8 HxWx3"""
    if isinstance(image, np.ndarray):
        img = image
    elif torch.is_tensor(image):
        arr = image.detach().cpu().numpy()
        # 若是 CHW -> HWC
        if arr.ndim == 3 and arr.shape[0] in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))
        img = arr
    else:
        # PIL Image
        img = np.array(image)

    # 归一化到 uint8
    if img.dtype != np.uint8:
        if img.max() <= 1.0:
            img = (img * 255.0).clip(0, 255).astype(np.uint8)
        else:
            img = img.astype(np.uint8)

    # 灰度 -> BGR
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 3:
        # RGB -> BGR
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    else:
        # 极端情况，强制成3通道
        img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return img


def _boxes_labels_to_numpy(target):
    """安全地将 boxes 和 labels 转换为 numpy 数组"""
    boxes = target["boxes"]
    labels = target["labels"]
    if torch.is_tensor(boxes):
        boxes = boxes.detach().cpu().numpy()
    if torch.is_tensor(labels):
        labels = labels.detach().cpu().numpy()
    return boxes, labels


def _valid_crop(x1, y1, x2, y2, w, h, min_side=6) -> bool:
    """检查裁剪区域是否有效"""
    if x2 <= x1 or y2 <= y1:
        return False
    if (x2 - x1) < min_side or (y2 - y1) < min_side:
        return False
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        return False
    return True


def _iou_rect(ax1, ay1, ax2, ay2, bx1, by1, bx2, by2) -> float:
    """计算两个矩形的 IoU"""
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    iw = max(0, inter_x2 - inter_x1)
    ih = max(0, inter_y2 - inter_y1)
    inter = iw * ih
    a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = a + b - inter
    return inter / union if union > 0 else 0.0


def extract_training_samples(
    dataset: AgroPestDataset,
    window_size: tuple[int, int] = (64, 64),
    min_neg_per_image: int = 4,
    max_iou_for_neg: float = 0.1,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    从数据集中提取训练样本。
    
    Args:
        dataset: AgroPest 数据集
        window_size: 窗口大小
        min_neg_per_image: 每张图的最小负样本数（即使没有标注框）
        max_iou_for_neg: 负样本与GT的最大IoU阈值
    
    Returns:
        (positive_samples, negative_samples) 正负样本列表（灰度图）
    """
    positive_samples = []
    negative_samples = []
    
    print("Extracting training samples from dataset...")
    for idx in tqdm(range(len(dataset)), desc="Processing images"):
        image, target = dataset[idx]
        img = _to_bgr_uint8(image)
        h, w = img.shape[:2]

        boxes, labels = _boxes_labels_to_numpy(target)
        boxes = boxes.astype(int)

        # 提取正样本
        for box in boxes:
            x1, y1, x2, y2 = box.tolist()
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if not _valid_crop(x1, y1, x2, y2, w, h):
                continue
            roi = img[y1:y2, x1:x2]
            roi_resized = cv2.resize(roi, window_size, interpolation=cv2.INTER_LINEAR)
            # HOG 一般用灰度，直接存储灰度图节省内存
            roi_gray = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2GRAY)
            positive_samples.append(roi_gray)

        # 提取负样本
        target_neg = max(len(boxes) * 2, min_neg_per_image)
        trials = 0
        got = 0
        while got < target_neg and trials < target_neg * 10:
            trials += 1
            x = np.random.randint(0, max(1, w - window_size[0]))
            y = np.random.randint(0, max(1, h - window_size[1]))
            x1, y1 = x, y
            x2, y2 = x + window_size[0], y + window_size[1]

            # IoU 检查
            ok = True
            for bx1, by1, bx2, by2 in boxes:
                if _iou_rect(x1, y1, x2, y2, bx1, by1, bx2, by2) > max_iou_for_neg:
                    ok = False
                    break
            if not ok:
                continue

            roi = img[y1:y2, x1:x2]
            if roi.shape[0] != window_size[1] or roi.shape[1] != window_size[0]:
                continue
            roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            negative_samples.append(roi_gray)
            got += 1

    return positive_samples, negative_samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HOG+SVM baseline model.")
    parser.add_argument(
        "--data-root",
        type=str,
        default="data",
        help="Dataset root directory.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Dataset split to use for training.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="experiments/hog_svm/hog_svm_model.pkl",
        help="Output path for trained model.",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        nargs=2,
        default=[64, 64],
        help="Detection window size (width height).",
    )
    parser.add_argument(
        "--min-neg-per-image",
        type=int,
        default=4,
        help="Minimum negative samples per image (even if no boxes).",
    )
    parser.add_argument(
        "--max-iou-for-neg",
        type=float,
        default=0.1,
        help="Maximum IoU threshold for negative samples with GT boxes.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    
    args = parser.parse_args()
    
    # 设置随机种子
    np.random.seed(args.seed)
    
    # 创建数据集
    dataset = AgroPestDataset(data_root=args.data_root, split=args.split)
    
    # 提取训练样本
    positive_samples, negative_samples = extract_training_samples(
        dataset,
        window_size=tuple(args.window_size),
        min_neg_per_image=args.min_neg_per_image,
        max_iou_for_neg=args.max_iou_for_neg,
    )
    
    print(f"\nExtracted {len(positive_samples)} positive samples and {len(negative_samples)} negative samples.")
    
    if len(positive_samples) == 0:
        raise ValueError("No positive samples extracted. Check dataset and annotations.")
    
    # 创建检测器
    detector = HOGSVMDetector(window_size=tuple(args.window_size))
    
    # 训练
    detector.train(
        positive_samples=positive_samples,
        negative_samples=negative_samples,
        class_names=dataset.class_names,
        max_samples=10000,  # 限制最大样本数以加速训练
        verbose=True,
    )
    
    # 保存模型
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    detector.save(output_path)

    print(f"\n✓ Model saved to {output_path}")


if __name__ == "__main__":
    main()
