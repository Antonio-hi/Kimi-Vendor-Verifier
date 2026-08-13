#!/bin/bash
# ==============================================================================
# Kimi-K2.6 KVV (Kimi Vendor Verifier) 全套权威评测自动化大礼包
# 覆盖原厂 5 大核心基准矩阵 (8001 端口服务)
# ==============================================================================

set -e

export KIMI_BASE_URL="http://127.0.0.1:8001/v1"
export KIMI_API_KEY="EMPTY"
export MODEL_NAME="moonshotai/Kimi-K2.6"
export HF_ENDPOINT="https://hf-mirror.com"
export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"

cd /home/lk/Kimi-Vendor-Verifier

PYTHON_BIN="/root/miniconda3/envs/opencompass/bin/python"

echo "=========================================================="
echo "🚀 开始针对 Kimi-K2.6 执行 KVV 全套权威基准评测矩阵..."
echo " 服务 Base URL: ${KIMI_BASE_URL}"
echo " 模型名称: ${MODEL_NAME}"
echo " HF 镜像站: ${HF_ENDPOINT}"
echo "=========================================================="

echo ""
echo "----------------------------------------------------------"
echo "📌 [任务 1/5] OCRBench (Non-Think 极速模式)"
echo "----------------------------------------------------------"
$PYTHON_BIN eval.py ocrbench \
  --model kimi/moonshotai/Kimi-K2.6 \
  --max-tokens 8192 \
  --think-mode opensource \
  --temperature 0.6 \
  --top-p 0.95

echo ""
echo "----------------------------------------------------------"
echo "📌 [任务 2/5] OCRBench (Thinking 深度思考模式, 对齐 91.0% 标杆)"
echo "----------------------------------------------------------"
$PYTHON_BIN eval.py ocrbench \
  --model kimi/moonshotai/Kimi-K2.6 \
  --max-tokens 16384 \
  --thinking \
  --think-mode opensource \
  --temperature 1.0 \
  --top-p 0.95

echo ""
echo "----------------------------------------------------------"
echo "📌 [任务 3/5] MMMU Pro (Non-Think 极速模式)"
echo "----------------------------------------------------------"
$PYTHON_BIN eval.py mmmu \
  --model kimi/moonshotai/Kimi-K2.6 \
  --max-tokens 8192 \
  --think-mode opensource \
  --temperature 0.6 \
  --top-p 0.95

echo ""
echo "----------------------------------------------------------"
echo "📌 [任务 4/5] MMMU Pro (Thinking 深度思考模式 64K, 对齐 78.8% 标杆)"
echo "----------------------------------------------------------"
$PYTHON_BIN eval.py mmmu \
  --model kimi/moonshotai/Kimi-K2.6 \
  --max-tokens 65536 \
  --thinking \
  --think-mode opensource \
  --temperature 1.0 \
  --top-p 0.95

echo ""
echo "----------------------------------------------------------"
echo "📌 [任务 5/5] AIME 2025 (Thinking 极高数学推导 98K, 对齐 98.4% 标杆)"
echo "----------------------------------------------------------"
$PYTHON_BIN eval.py aime2025 \
  --model kimi/moonshotai/Kimi-K2.6 \
  --max-tokens 98304 \
  --thinking \
  --think-mode opensource \
  --temperature 1.0 \
  --top-p 0.95

echo ""
echo "=========================================================="
echo "🎉 恭喜！Kimi-K2.6 全套 KVV 权威评测已全部顺利完成！"
echo "=========================================================="
