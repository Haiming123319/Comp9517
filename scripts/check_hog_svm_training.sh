#!/bin/bash
# 监控 HOG+SVM 训练进度

JOB_ID=$(qstat -u $USER | grep hog_svm_train | awk '{print $1}' | cut -d. -f1)

if [ -z "$JOB_ID" ]; then
    echo "❌ 未找到运行中的 HOG+SVM 训练作业"
    echo "检查最近的日志文件:"
    ls -lt experiments/logs/hog_svm_train_*.log 2>/dev/null | head -1
    exit 1
fi

echo "📊 HOG+SVM 训练作业状态: Job ID $JOB_ID"
echo ""

# 检查作业状态
qstat -f $JOB_ID 2>/dev/null | grep -E "Job_Name|Job_State|exec_host|resources_used"

echo ""
echo "📝 最新日志 (最后 30 行):"
echo "----------------------------------------"
LOG_FILE=$(ls -t experiments/logs/hog_svm_train_${JOB_ID}*.log 2>/dev/null | head -1)
if [ -n "$LOG_FILE" ] && [ -f "$LOG_FILE" ]; then
    tail -30 "$LOG_FILE"
else
    echo "日志文件尚未生成（作业可能还在排队）"
fi

echo ""
echo "📁 检查模型文件:"
if [ -f "experiments/hog_svm/hog_svm_model.pkl" ]; then
    echo "✅ 模型文件已存在: experiments/hog_svm/hog_svm_model.pkl"
    ls -lh experiments/hog_svm/hog_svm_model.pkl
else
    echo "⏳ 模型文件尚未生成"
fi

echo ""




