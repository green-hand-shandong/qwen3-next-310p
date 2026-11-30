#!/bin/bash
# Qwen3-Next-80B-A3B W8A8 双实例生产配置（2026-11-30 最终版）
# 4x Atlas 300I Duo (8 chips), TP4 x 2 instances, FULL_DECODE_ONLY graph
#
# 性能（实测）:
#   单请求(每实例): 34.9 tok/s
#   4并发(每实例):  89.7 tok/s
#   8并发(双实例):  192.9 tok/s
#   64并发(1K输入): 42.8 tok/s 聚合, 0 失败
#
# 依赖: W8A8 权重 vllm-ascend/Qwen3-Next-80B-A3B-Instruct-W8A8 (ModelSlim)
#       quant_model_description.json 由 vllm-ascend 自动识别

docker start qwen3next-310p 2>/dev/null
sleep 8

COMMON="--tensor-parallel-size 4 --dtype float16 --max-model-len 8192 \
  --max-num-seqs 32 --max-num-batched-tokens 1024 --gpu-memory-utilization 0.90 \
  --trust-remote-code \
  --compilation-config {\"cudagraph_mode\": \"FULL_DECODE_ONLY\", \"cudagraph_capture_sizes\": [1,2,4]}"

W8A8=/models/Qwen3-Next-80B-A3B-Instruct-W8A8

# 实例1: chips 8-11 → port 8321
docker exec -d qwen3next-310p bash -c "source /usr/local/Ascend/ascend-toolkit/set_env.sh; \
  ASCEND_RT_VISIBLE_DEVICES=8,9,10,11 nohup vllm serve $W8A8 \
  --served-model-name qwen3-next-80b --host 0.0.0.0 --port 8321 $COMMON \
  > /workspace/serve_inst1.log 2>&1 &"

# 实例1 就绪后再启动实例2（避免 HCCL 通道争抢导致 profile_run 超时）
sleep 300

# 实例2: chips 12-15 → port 8322
docker exec -d qwen3next-310p bash -c "source /usr/local/Ascend/ascend-toolkit/set_env.sh; \
  ASCEND_RT_VISIBLE_DEVICES=12,13,14,15 nohup vllm serve $W8A8 \
  --served-model-name qwen3-next-80b --host 0.0.0.0 --port 8322 $COMMON \
  > /workspace/serve_inst2.log 2>&1 &"

echo "双实例启动中: inst1(port 8321) 立即, inst2(port 8322) 5分钟后错峰启动"
echo "就绪检查: curl localhost:8321/v1/models && curl localhost:8322/v1/models"
