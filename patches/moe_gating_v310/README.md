# moe_gating_top_k_softmax_v310 — 自研 AscendC gating 算子（最终版）

## 内容
- op_kernel_moe_gating_top_k_softmax_v310.h — 向量化 Sort+Gather kernel（最终版）
- grouped_topk_router_310p_w8a8.py — W8A8 路径的 router（torch fallback，E=512 安全）
- triton_utils_310p_fallback.py — 310P 无 triton-ascend 时的设备属性兜底

## 关键发现
1. 310P Sort dst 布局与 910B 相反：sortedScore[0..E) 是 index（降序），
   [E..2E) 是 score。GatherMask 内置 pattern 在 310P 不可靠。
2. UB 布局陷阱三连：maskU8/maxDup 重叠、xInQueue_ 尺寸减半、alloc 不平衡
   —— 全部修复后多核死锁解除。
3. kernel 级 3-3.5x 加速，但 graph 模式 E2E 无差异（gating 非瓶颈，
   瓶颈是调度器同步 + TP8 通信）。

## 状态
W8A8 生产路径使用 torch fallback（无需本算子）。本算子保留作为
E=512 gating 的 AscendC 参考实现。
