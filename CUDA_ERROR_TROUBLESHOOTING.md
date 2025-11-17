# CUDA错误诊断与修复指南

## 问题描述
训练在第86个epoch时遇到 `CUDA error: unknown error`，训练中断。

## 快速诊断步骤

### 1. 运行诊断脚本
```bash
bash diagnose_cuda_error.sh
```

这会检查：
- PyTorch/CUDA版本和GPU信息
- 数据标签类别范围
- 损坏的图像文件
- 标签文件格式
- 清理ADS残留文件

### 2. 安全模式训练（最小复现）
```bash
qsub submit_yolov8_safe.pbs
```

这个脚本会：
- 设置 `CUDA_LAUNCH_BLOCKING=1` 和 `TORCH_SHOW_CPP_STACKTRACES=1`
- 使用最小参数：`--workers 0`, `--batch 8`, `--cache ram`
- 只训练5个epoch用于测试

### 3. 恢复训练（安全模式）
```bash
qsub submit_yolov8_resume_safe.pbs
```

这会从最新的检查点恢复，使用安全参数继续训练。

## 常见CUDA错误类型及修复

### A) Out of Memory (OOM)
**症状**: `CUBLAS_STATUS_ALLOC_FAILED`, `CUDNN_STATUS_ALLOC_FAILED`

**修复**:
- 减小 `--batch` (16→8→4→2)
- 减小 `--imgsz` (640→512→416)
- 检查其他进程占用GPU: `nvidia-smi`

### B) Device-side Assert / Illegal Memory Access
**症状**: `device-side assert triggered`, `illegal memory access`

**可能原因**:
1. **类别索引越界**: 检查标签中的类别ID是否在 `[0, num_classes-1]` 范围内
   ```bash
   awk '{print $1}' data/train/labels/*.txt | sort -n | tail -1
   ```
   应该小于 `agropest.yaml` 中的类别数量

2. **空标注框**: 确保每行有5列 `cls xc yc w h`，且 `w,h>0`

3. **损坏的图像**: 使用 `--cache ram` 会在加载时暴露问题

### C) CUDNN执行失败
**症状**: `CUDNN_STATUS_EXECUTION_FAILED`

**修复**:
- 先运行安全模式（`--workers 0`, 无AMP）
- 已自动设置 `torch.backends.cudnn.benchmark = False`
- 逐项恢复参数直到复现错误

### D) 版本不匹配
**症状**: `no kernel image is available`

**检查**:
```bash
python -c "import torch; print(torch.__version__, torch.version.cuda)"
nvidia-smi
```

确保PyTorch的CUDA版本与驱动兼容。

## 推荐的训练流程

### 阶段1: 诊断
```bash
bash diagnose_cuda_error.sh > diagnosis.log 2>&1
```

### 阶段2: 安全模式测试
```bash
qsub submit_yolov8_safe.pbs
```

如果成功，继续下一步。

### 阶段3: 恢复训练
```bash
qsub submit_yolov8_resume_safe.pbs
```

### 阶段4: 逐步恢复参数
如果安全模式成功，可以逐步恢复：
1. 先恢复 `--batch 16`
2. 再恢复 `--workers 4`
3. 最后恢复 AMP（如果需要）

## 检查训练日志

```bash
# 查看最新日志
tail -f experiments/logs/yolov8_resume_safe_*.log

# 查看CUDA错误详情
grep -A 20 "CUDA error\|Traceback\|AssertionError" experiments/logs/*.log
```

## 如果问题持续

1. **查看完整错误栈**: 检查日志中的完整traceback
2. **检查数据**: 运行诊断脚本，特别关注类别范围和损坏图像
3. **尝试更小的batch**: 如果OOM，继续减小batch size
4. **联系管理员**: 如果是GPU硬件或驱动问题，联系集群管理员

## 文件说明

- `diagnose_cuda_error.sh`: 诊断脚本
- `submit_yolov8_safe.pbs`: 安全模式训练（5 epochs测试）
- `submit_yolov8_resume_safe.pbs`: 安全模式恢复训练
- `submit_yolov8_train.pbs`: 正常训练脚本（已更新）








