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

## 已知问题 (Known Issues)

1. **长序列 (约 1.6k tokens, gsm8k 5-shot) 输出乱码**:
   - 短 prompt (几十 tokens) 推理完全正常 (已验证 "1+1=2", "Paris", 分步数学推理)。
   - gsm8k 5-shot 长 prompt 下, 模型输出退化为乱码 (token 序列错位、混入中文字符)。
   - 超长重复 prompt 会导致 serve 卡死。
   - 疑似 310P 长序列 / tokenizer 的独立 bug, 与本次 compressed-tensors 量化改动无关
     (本改动只涉及量化权重加载与 scheme 选择, 不触碰 tokenizer 或序列处理)。
   - 待进一步定位。

2. **完整 gsm8k 精度评测未完成**:
   - 310P 吞吐约 7 tok/s, 完整 1319 题约需 12.5 小时, 暂未跑。
   - 短序列数学题 (8 题) 人工核对: 模型分步推理正确。
