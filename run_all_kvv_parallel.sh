#!/bin/bash
# ==============================================================================
# Kimi-K2.6 KVV 5 大基准多进程并行压测脚本
# 每个实验单独占用一个后台 Python 进程，独立日志输出
# ==============================================================================

export KIMI_BASE_URL="http://127.0.0.1:8001/v1"
export KIMI_API_KEY="EMPTY"
export MODEL_NAME="moonshotai/Kimi-K2.6"
export HF_ENDPOINT="https://hf-mirror.com"
export http_proxy="http://172.18.27.19:7897"
export https_proxy="http://172.18.27.19:7897"
export HTTP_PROXY="http://172.18.27.19:7897"
export HTTPS_PROXY="http://172.18.27.19:7897"
export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"

cd /home/lk/Kimi-Vendor-Verifier
mkdir -p logs/kvv_parallel

PYTHON_BIN="/root/miniconda3/envs/opencompass/bin/python"

echo "=========================================================="
echo "🚀 开始并发启动 KVV 原厂 5 大测试进程..."
echo " 服务 Base URL: ${KIMI_BASE_URL}"
echo " 模型名称: ${MODEL_NAME}"
echo " 日志输出目录: /home/lk/Kimi-Vendor-Verifier/logs/kvv_parallel/"
echo "=========================================================="

# 进程 1: OCRBench Non-Think
$PYTHON_BIN eval.py ocrbench \
  --model kimi/moonshotai/Kimi-K2.6 \
  --max-tokens 8192 \
  --max-connections 8 \
  --think-mode opensource \
  --temperature 0.6 \
  --top-p 0.95 > logs/kvv_parallel/ocrbench_non_think.log 2>&1 &
PID1=$!
echo "✅ [进程 1] OCRBench (Non-Think) 已后台启动 PID: $PID1"

# 进程 2: OCRBench Thinking
$PYTHON_BIN eval.py ocrbench \
  --model kimi/moonshotai/Kimi-K2.6 \
  --max-tokens 16384 \
  --max-connections 8 \
  --thinking \
  --think-mode opensource \
  --temperature 1.0 \
  --top-p 0.95 > logs/kvv_parallel/ocrbench_think.log 2>&1 &
PID2=$!
echo "✅ [进程 2] OCRBench (Thinking) 已后台启动 PID: $PID2"

# 进程 3: MMMU Pro Non-Think
$PYTHON_BIN eval.py mmmu \
  --model kimi/moonshotai/Kimi-K2.6 \
  --max-tokens 8192 \
  --max-connections 8 \
  --think-mode opensource \
  --temperature 0.6 \
  --top-p 0.95 > logs/kvv_parallel/mmmu_non_think.log 2>&1 &
PID3=$!
echo "✅ [进程 3] MMMU Pro (Non-Think) 已后台启动 PID: $PID3"

# 进程 4: MMMU Pro Thinking
$PYTHON_BIN eval.py mmmu \
  --model kimi/moonshotai/Kimi-K2.6 \
  --max-tokens 65536 \
  --max-connections 8 \
  --thinking \
  --think-mode opensource \
  --temperature 1.0 \
  --top-p 0.95 > logs/kvv_parallel/mmmu_think.log 2>&1 &
PID4=$!
echo "✅ [进程 4] MMMU Pro (Thinking 64K) 已后台启动 PID: $PID4"

# 进程 5: AIME 2025 Thinking
$PYTHON_BIN eval.py aime2025 \
  --model kimi/moonshotai/Kimi-K2.6 \
  --max-tokens 98304 \
  --max-connections 8 \
  --thinking \
  --think-mode opensource \
  --temperature 1.0 \
  --top-p 0.95 > logs/kvv_parallel/aime2025_think.log 2>&1 &
PID5=$!
echo "✅ [进程 5] AIME 2025 (Thinking 98K) 已后台启动 PID: $PID5"

echo "=========================================================="
echo "🔥 5 个评测进程均已成功在后台多进程并发运行！"
echo "您可以通过以下命令实时查看各个任务的实时日志："
echo "  tail -f logs/kvv_parallel/ocrbench_non_think.log"
echo "  tail -f logs/kvv_parallel/ocrbench_think.log"
echo "  tail -f logs/kvv_parallel/mmmu_non_think.log"
echo "  tail -f logs/kvv_parallel/mmmu_think.log"
echo "  tail -f logs/kvv_parallel/aime2025_think.log"
echo "=========================================================="
