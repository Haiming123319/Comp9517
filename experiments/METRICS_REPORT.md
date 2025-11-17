# AgroPest-12 检测项目 - 模型指标完整报告

> 生成时间: 2025-01-XX  
> 数据来源: 训练/验证集结果

---

## 📊 1. 检测指标 (Object Detection Metrics)

用于评估模型定位（bounding box）的准确性。

| 模型 | Epoch | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | mAP@0.75 |
|------|-------|---------|--------------|-----------|--------|----------|
| **YOLOv8** | 100 | **0.7616** | **0.4464** | **0.8294** | **0.7163** | - |
| **RT-DETR** | 79 | **0.7567** | **0.4500** | **0.8560** | **0.7393** | - |
| **Faster R-CNN** | 15 | **0.7046** | **0.4070** | - | - | **0.4277** |
| **EfficientDet** | 50 | ⚠️ 需要评估 | ⚠️ 需要评估 | ⚠️ 需要评估 | ⚠️ 需要评估 | ⚠️ 需要评估 |
| **HOG+SVM** | - | ⚠️ 需要评估 | ⚠️ 需要评估 | ⚠️ 需要评估 | ⚠️ 需要评估 | ⚠️ 需要评估 |

### 指标说明
- **mAP@0.5**: mean Average Precision at IoU 0.5（最常用指标）
- **mAP@0.5:0.95**: COCO style mAP（IoU 从 0.5 到 0.95 每 0.05 步求平均，更严格）
- **Precision**: 精确率（检测框的准确度）
- **Recall**: 召回率（检测框的覆盖率）
- **mAP@0.75**: mean Average Precision at IoU 0.75

---

## 📊 2. 分类指标 (Classification Metrics)

每个检测框的类别预测是否正确。

| 模型 | Precision | Recall | F1 Score | Accuracy |
|------|-----------|--------|----------|----------|
| **YOLOv8** | ⚠️ 需要评估 | ⚠️ 需要评估 | ⚠️ 需要评估 | ⚠️ 需要评估 |
| **RT-DETR** | ⚠️ 需要评估 | ⚠️ 需要评估 | ⚠️ 需要评估 | ⚠️ 需要评估 |
| **Faster R-CNN** | **0.7706** | **0.7958** | **0.7814** | **0.8470** |
| **EfficientDet** | ⚠️ 需要评估 | ⚠️ 需要评估 | ⚠️ 需要评估 | ⚠️ 需要评估 |
| **HOG+SVM** | ⚠️ 需要评估 | ⚠️ 需要评估 | ⚠️ 需要评估 | ⚠️ 需要评估 |

### 指标说明
- **Precision**: 精确率（预测为正例中真正为正例的比例）
- **Recall**: 召回率（真正例中被正确预测的比例）
- **F1 Score**: 精确率和召回率的调和平均数
- **Accuracy**: 准确率（所有预测中正确的比例）

---

## 📊 3. 训练损失 (Training Loss)

| 模型 | Train Loss | Val Loss | 说明 |
|------|------------|----------|------|
| **YOLOv8** | 0.8480 (box) | 1.5660 (box) | 包含 box_loss, cls_loss, dfl_loss |
| **RT-DETR** | 0.1963 (giou) | 0.5153 (giou) | 包含 giou_loss, cls_loss, l1_loss |
| **Faster R-CNN** | 0.0372 | - | 总损失 |
| **EfficientDet** | - | - | 训练完成，需要评估 |
| **HOG+SVM** | - | - | 模型存在但未评估 |

---

## 📊 4. 模型状态总结

| 模型 | 状态 | 说明 |
|------|------|------|
| ✅ **YOLOv8** | 训练完成 | Epoch 100/100，验证集指标可用 |
| ✅ **RT-DETR** | 训练完成 | Epoch 79/100（被终止），验证集指标可用 |
| ✅ **Faster R-CNN** | 训练完成 | Epoch 15/25（早停），验证集指标可用 |
| ⚠️ **EfficientDet** | 训练完成 | Epoch 50/50，需要运行评估脚本生成指标 |
| ❌ **HOG+SVM** | 未评估 | 模型存在但未评估 |

---

## 📊 5. 详细指标数据

### YOLOv8 (Epoch 100)
```json
{
  "epoch": 100,
  "precision": 0.82944,
  "recall": 0.7163,
  "mAP50": 0.76156,
  "mAP50-95": 0.44636,
  "train_box_loss": 0.84801,
  "train_cls_loss": 0.48444,
  "val_box_loss": 1.56599,
  "val_cls_loss": 1.07533
}
```

### RT-DETR (Epoch 79)
```json
{
  "epoch": 79,
  "precision": 0.856,
  "recall": 0.73927,
  "mAP50": 0.75671,
  "mAP50-95": 0.44996,
  "train_giou_loss": 0.19632,
  "train_cls_loss": 0.36717,
  "val_giou_loss": 0.51533,
  "val_cls_loss": 0.62821
}
```

### Faster R-CNN (Epoch 15, Early Stopping)
```json
{
  "epoch": 15,
  "mAP": 0.4070136633557723,
  "mAP50": 0.7045757838996356,
  "mAP75": 0.42773542702366285,
  "classification_precision": 0.7706293471488471,
  "classification_recall": 0.7958492816066712,
  "classification_f1": 0.7814054275174093,
  "classification_accuracy": 0.8469891411648569,
  "train_loss": 0.03723452197839875
}
```

---

## 🚀 6. 下一步操作

要获得完整的**测试集指标**，请运行以下评估脚本：

### YOLOv8
```bash
python scripts/evaluate_yolov8.py \
  --weights experiments/yolov8/agropest_finetune/weights/best.pt \
  --data agropest.yaml \
  --split test \
  --save-json experiments/yolov8/test_metrics.json
```

### RT-DETR
```bash
python scripts/evaluate_rt_detr.py \
  --weights experiments/rt_detr/agropest_rtdetr/weights/best.pt \
  --data agropest.yaml \
  --split test \
  --save-json experiments/rt_detr/test_metrics.json
```

### Faster R-CNN
```bash
python scripts/evaluate_faster_rcnn.py \
  --checkpoint experiments/faster_rcnn/faster_rcnn_best.pth \
  --split test \
  --save-json experiments/faster_rcnn/test_metrics.json
```

### EfficientDet
```bash
python scripts/evaluate_efficientdet.py \
  --checkpoint experiments/efficientdet/efficientdet_best.pth \
  --split test \
  --save-json experiments/efficientdet/test_metrics.json
```

### HOG+SVM
```bash
python scripts/evaluate_hog_svm.py \
  --model experiments/hog_svm/hog_svm_model.pkl \
  --split test \
  --save-json experiments/hog_svm/test_metrics.json
```

---

## 📝 7. 指标文件位置

- **汇总文件**: `experiments/all_metrics_summary.json`
- **本报告**: `experiments/METRICS_REPORT.md`
- **各模型结果**:
  - YOLOv8: `experiments/yolov8/agropest_finetune/results.csv`
  - RT-DETR: `experiments/rt_detr/agropest_rtdetr/results.csv`
  - Faster R-CNN: `experiments/faster_rcnn/training_history.json`
  - EfficientDet: `experiments/efficientdet/efficientdet_best.pth` (需要评估)
  - HOG+SVM: `experiments/hog_svm/hog_svm_model.pkl` (需要评估)

---

## ⚠️ 重要提示

1. **当前指标来源**: 所有显示的指标来自**训练/验证集**，不是测试集
2. **测试集评估**: 要获得测试集指标，必须运行上述评估脚本
3. **完整指标**: 测试集评估将生成包含以下内容的 JSON 文件：
   - 检测指标（mAP@0.5, mAP@0.5:0.95, Precision, Recall）
   - 分类指标（Precision, Recall, F1, Accuracy）
   - 每类 AP（Per-class AP）
   - 混淆矩阵数据

---

## 📚 参考

根据课程评分标准，最终需要输出的指标包括：

1. **检测指标**: mAP@0.5, mAP@0.5:0.95, Precision, Recall, F1 Score, Per-class AP
2. **分类指标**: Precision, Recall, F1 Score, Accuracy, Confusion Matrix
3. **鲁棒性指标**: ΔmAP under corruption（高分档要求）
4. **效率指标**: FPS, Inference Time, Params, GFLOPs

---

*报告生成脚本: `scripts/generate_metrics_report.py`*  
*指标提取脚本: `scripts/extract_all_metrics.py`*

