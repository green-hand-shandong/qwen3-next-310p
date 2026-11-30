#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
import torch
import torch_npu

from vllm_ascend.ops.fused_moe.router.grouped_topk_router import AscendGroupedTopKRouter


class AscendGroupedTopKRouter310(AscendGroupedTopKRouter):
    """310P router with chunked softmax top-k routing."""

    MAX_TOKENS_PER_GATING_CALL = 1024

    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.scoring_func != "softmax" or self.use_grouped_topk or self.e_score_correction_bias is not None:
            return super()._compute_routing(
                hidden_states=hidden_states,
                router_logits=router_logits,
                indices_type=indices_type,
                input_ids=input_ids,
            )

        # Fallback gate paths may still produce FP32 logits.
        # npu_moe_gating_top_k_softmax requires FP16 ND input. This adjusts
        # dtype only; the default FP16 gate path needs no dtype conversion.
        router_logits = router_logits.to(torch.float16)

        # E=512 fix: npu_moe_gating_top_k_softmax crashes (AICore OOB) for
        # num_experts=512. Prefer the custom fused softmax+topk kernel
        # (moe_gating_top_k_softmax_v310); fall back to torch softmax+topk.
        try:
            gating_op = torch.ops._C_ascend.moe_gating_top_k_softmax_v310
        except (AttributeError, RuntimeError):
            gating_op = None

        if gating_op is not None and 0 < router_logits.shape[0] <= 64:
            logits_in = router_logits
            if logits_in.dtype != torch.float16:
                logits_in = logits_in.to(torch.float16)
            if not logits_in.is_contiguous():
                logits_in = logits_in.contiguous()
            bias = self.e_score_correction_bias
            if bias is not None and bias.dtype != torch.float16:
                bias = bias.to(torch.float16)
            _, topk_ids, probs_out = gating_op(logits_in, bias, self.top_k)
            topk_ids = topk_ids[:, : self.top_k].contiguous()
            topk_weights = probs_out.gather(1, topk_ids.long()).contiguous()
            topk_weights = self._renormalize_topk_weights(topk_weights)
            topk_weights = topk_weights * self.routed_scaling_factor
            return topk_weights, topk_ids.to(torch.int32)

        if router_logits.shape[0] > self.MAX_TOKENS_PER_GATING_CALL:
            topk_results = [
                torch_npu.npu_moe_gating_top_k_softmax(router_logits_chunk, k=self.top_k)
                for router_logits_chunk in router_logits.split(self.MAX_TOKENS_PER_GATING_CALL, dim=0)
            ]
            topk_weights = torch.cat([result[0] for result in topk_results], dim=0)
            topk_ids = torch.cat([result[1] for result in topk_results], dim=0)
        else:
            # torch softmax+topk fallback (works for any num_experts, incl. 512)
            probs = torch.softmax(router_logits.float(), dim=-1)
            topk_weights, topk_ids = torch.topk(probs, self.top_k, dim=-1)

        topk_weights = self._renormalize_topk_weights(topk_weights)
        topk_weights = topk_weights * self.routed_scaling_factor
        return topk_weights, topk_ids.to(torch.int32)
