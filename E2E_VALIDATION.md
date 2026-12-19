# 310P compressed-tensors Qwen3-32B-W8A8 e2e 验证记录

## 环境
- 硬件: Atlas 300I Duo (310P3), 2 chips, TP2
- CANN: 9.3.0.P253
- vLLM: 0.35.0 (source, empty device)
- torch: 2.13.0+cpu, torch_npu: 2.13.0.post1+dev20261216
- Python: 3.12.13
- 模型: ramblingpolymath/Qwen3-32B-W8A8 (compressed-tensors, W8A8 int-quantized)

## 命令
离线:
    LLM(model=..., quantization="compressed-tensors", tensor_parallel_size=2,
        dtype="float16", enforce_eager=True, max_model_len=4096)
服务化:
    vllm serve --model ... --quantization compressed-tensors \
        --tensor-parallel-size 2 --dtype float16 --max-model-len 4096 --enforce-eager

## 性能
- 离线: 约 10 tok/s (TP2, enforce_eager)
- 服务化: 7.1 tok/s (TP2, enforce_eager, 单流 5 请求 x 64 tokens, 延迟 9.0s/req)
- HBM: 约 13.7 GB/卡

## 精度
- 基础正确性验证通过: "1+1=2", "Paris", 分步数学推理正确
- 小样本数学题 (8 题) 人工核对: 模型分步推理全部正确
  (自动化粗提取受截断/格式影响, 非模型错误)

## 注意事项
- 需 dtype=float16: 310P 上 aclnnInplaceOne 不支持 BF16
- 需 enforce_eager: NPU graph (CUDA graph) 捕获在 310P + CANN 9.3.0.P253 失败
- 完整 gsm8k lm-eval 精度评测待跑 (310P 吞吐约 7 tok/s, 全量较慢)
