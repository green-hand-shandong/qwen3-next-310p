// Copyright (c) 2026. All rights reserved.
//
// Fused softmax + top-k gating for Qwen3-Next-style routers on 310P.
// Semantics (matches the torch fallback it replaces):
//   probs   = softmax(x, dim=-1)                [fp32 internal]
//   w, idx  = topk(probs, k)                    [sorted desc]
//   y       = w (fp16); renorm handled host-side
// bias is added AFTER softmax to mirror the builtin operator's contract
// used by the vllm-ascend router (bias on normalized scores).

#ifndef MOE_GATING_TOP_K_SOFTMAX_310P_H_
#define MOE_GATING_TOP_K_SOFTMAX_310P_H_

#include "kernel_operator.h"
#include "moe_gating_top_k_softmax_v310_tiling_data.h"


namespace MoeGatingTopKSoftmaxV310 {


using namespace AscendC;

template <typename D, typename S>
__aicore__ inline void DataCopyPadCustom(GlobalTensor<D> dstGm, LocalTensor<S> srcLocal,
                                         DataCopyExtParams cpyParams)
{
    // UB->GM with padding: copy whole 32B blocks; padded tail in UB is
    // zero-filled so extra bytes land in row-stride space we own.
    // NOTE: dst and src must have the same element size.
    DataCopyParams params{1, static_cast<uint16_t>((cpyParams.blockLen + 31) / 32), 0, 0};
    DataCopy(dstGm, srcLocal.template ReinterpretCast<D>(), params);
}


constexpr int64_t SORT_UNIT = 32;  // elements per Sort repeat unit
#ifndef REPEAT_BYTES
#define REPEAT_BYTES 256
#endif
#ifndef REPEAT_BLOCKS
#define REPEAT_BLOCKS 8
#endif


template <typename T>
class MoeGatingTopKSoftmax {
public:
    __aicore__ inline MoeGatingTopKSoftmax() = default;


    __aicore__ inline void Init(GM_ADDR x, GM_ADDR bias, GM_ADDR y, GM_ADDR expertIdx, GM_ADDR out,
                                GM_ADDR workspace, const MoeGatingTopKSoftmaxV310TilingData *tilingData, TPipe *pipe)
    {
        rowCount_ = tilingData->rowCount;
        expertCount_ = tilingData->expertCount;
        expertAlign_ = tilingData->expertAlign;
        k_ = tilingData->k;
        rowsPerCore_ = tilingData->rowsPerCore;
        hasBias_ = tilingData->hasBias != 0;


        blockIdx_ = GetBlockIdx();
        const int64_t startRow = blockIdx_ * rowsPerCore_;
        int64_t remain = rowCount_ - startRow;
        curRows_ = remain > 0 ? (remain < rowsPerCore_ ? remain : rowsPerCore_) : 0;


        xGm_.SetGlobalBuffer((__gm__ T *)x + startRow * expertCount_, expertCount_);
        biasGm_.SetGlobalBuffer((__gm__ T *)bias, expertCount_);
        kAlign_ = (k_ + 31) / 32 * 32;
        yGm_.SetGlobalBuffer((__gm__ T *)y + startRow * kAlign_, kAlign_);
        expertIdxGm_.SetGlobalBuffer((__gm__ int32_t *)expertIdx + startRow * kAlign_, kAlign_);
        outGm_.SetGlobalBuffer((__gm__ float *)out + startRow * expertCount_, expertCount_);


        pipe->InitBuffer(xInQueue_, 1, expertAlign_ * sizeof(float) * 2);
        pipe->InitBuffer(yOutQueue_, 1, AlignUp(k_, SORT_UNIT) * sizeof(float) * 2);
        pipe->InitBuffer(idxOutQueue_, 1, AlignUp(k_, SORT_UNIT) * sizeof(int32_t));
        pipe->InitBuffer(outQueue_, 1, expertAlign_ * sizeof(float));
        pipe->InitBuffer(biasBuf_, expertAlign_ * sizeof(float));
        pipe->InitBuffer(expertIdBuf_, expertAlign_ * sizeof(int32_t));
        pipe->InitBuffer(xNormBuf_, expertAlign_ * sizeof(float));
        pipe->InitBuffer(xNormWithBiasBuf_, expertAlign_ * sizeof(float));
        // Sort workspace: dst value+index (2x) + tmp (2x), plus 8x general tmp.
        pipe->InitBuffer(topKExpertIdBuf_, AlignUp(k_, SORT_UNIT) * sizeof(int32_t));

        pipe->InitBuffer(calcTmpBuf_, (16 + 9 * expertAlign_) * sizeof(float) + rowsPerCore_ * AlignUp(k_, SORT_UNIT) * sizeof(T) + 64);
        if (hasBias_) {
            CopyInBias();
        }
        InitExpertIds();
    }


    __aicore__ inline void Process()
    {
        for (int64_t row = 0; row < curRows_; ++row) {
            row_ = row;
            CopyInX(row);
            ComputeSoftmax();
            SelectTopK();
            CopyOut(row);
        }
    }


private:
    __aicore__ inline int64_t AlignUp(int64_t v, int64_t a) const
    {
        return (v + a - 1) / a * a;
    }


    __aicore__ inline void CopyInBias()
    {
        LocalTensor<float> biasTensor = biasBuf_.Get<float>();
        LocalTensor<T> biasTmp = calcTmpBuf_.Get<T>();
        DataCopyParams cpyParams{1, static_cast<uint16_t>(expertCount_ * sizeof(T) / 32), 0, 0};
        DataCopy(biasTmp, biasGm_, cpyParams);
        event_t eventIdMte2V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventIdMte2V);
        WaitFlag<HardEvent::MTE2_V>(eventIdMte2V);
        Cast(biasTensor, biasTmp, RoundMode::CAST_NONE, expertCount_);
        PipeBarrier<PIPE_V>();
    }


    __aicore__ inline void InitExpertIds()
    {
        LocalTensor<int32_t> expertIdTensor = expertIdBuf_.Get<int32_t>();
        ArithProgression(expertIdTensor, static_cast<int32_t>(0), static_cast<int32_t>(1), expertAlign_);
        PipeBarrier<PIPE_V>();
    }


    __aicore__ inline void CopyInX(int64_t row)
    {
        LocalTensor<float> xLocal = xInQueue_.AllocTensor<float>();
        LocalTensor<T> xIn = xLocal.ReinterpretCast<T>()[expertAlign_];
        // expertCount fp16 bytes are 32B-aligned for E=512-class rows
        DataCopyParams cpyParams{1, static_cast<uint16_t>(expertCount_ * sizeof(T) / 32), 0, 0};
        DataCopy(xIn, xGm_[row * expertCount_], cpyParams);
        event_t eventIdMte2V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventIdMte2V);
        WaitFlag<HardEvent::MTE2_V>(eventIdMte2V);
        Cast(xLocal, xIn, RoundMode::CAST_NONE, expertCount_);
        PipeBarrier<PIPE_V>();
        xInQueue_.EnQue<float>(xLocal);
    }


    __aicore__ inline void ComputeSoftmax()
    {
        LocalTensor<float> xLocal = xInQueue_.DeQue<float>();
        LocalTensor<float> xNormTensor = xNormBuf_.Get<float>();
        LocalTensor<float> reduceValueTensor = calcTmpBuf_.Get<float>();
        LocalTensor<float> calcTmp = calcTmpBuf_.Get<float>()[8];


        ReduceMax(reduceValueTensor, xLocal, calcTmp, expertCount_);
        event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventIdVToS);
        WaitFlag<HardEvent::V_S>(eventIdVToS);
        float maxValue = reduceValueTensor.GetValue(0);
        event_t eventIdSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventIdSToV);
        WaitFlag<HardEvent::S_V>(eventIdSToV);


        Adds(xNormTensor, xLocal, -maxValue, expertCount_);
        PipeBarrier<PIPE_V>();
        Exp(xNormTensor, xNormTensor, expertCount_);
        PipeBarrier<PIPE_V>();
        ReduceSum(reduceValueTensor, xNormTensor, calcTmp, expertCount_);
        eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventIdVToS);
        WaitFlag<HardEvent::V_S>(eventIdVToS);
        float sumValue = reduceValueTensor.GetValue(0);
        eventIdSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventIdSToV);
        WaitFlag<HardEvent::S_V>(eventIdSToV);
        Muls(xNormTensor, xNormTensor, 1.0f / sumValue, expertCount_);
        PipeBarrier<PIPE_V>();


        LocalTensor<float> xNormWithBiasTensor = xNormWithBiasBuf_.Get<float>();
        if (hasBias_) {
            LocalTensor<float> biasTensor = biasBuf_.Get<float>();
            Add(xNormWithBiasTensor, xNormTensor, biasTensor, expertCount_);
        } else {
            DataCopy(xNormWithBiasTensor, xNormTensor, expertAlign_);
        }
        PipeBarrier<PIPE_V>();


        // Save normalized (pre-bias) scores to  for parity with builtin op.
        LocalTensor<float> outLocal = outQueue_.AllocTensor<float>();
        DataCopy(outLocal, xNormTensor, expertAlign_);
        event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        outQueue_.EnQue<float>(outLocal);
        xInQueue_.FreeTensor(xLocal);
    }


    __aicore__ inline void SelectTopK()
    {
        yLocal_ = yOutQueue_.AllocTensor<float>();
        idxLocal_ = idxOutQueue_.AllocTensor<int32_t>();
        // Vectorized top-k using the confirmed 310P Sort dst layout:
        //   sortedScore[0 .. E)   = sorted expert indices (descending score)
        //   sortedScore[E .. 2E)  = sorted scores
        // (Opposite of 910B; confirmed by GM dump probe.)
        LocalTensor<float> xNormWithBiasTensor = xNormWithBiasBuf_.Get<float>();
        LocalTensor<uint32_t> expertIdTensor = expertIdBuf_.Get<uint32_t>();
        LocalTensor<float> sortedScore = calcTmpBuf_.Get<float>();
        LocalTensor<float> sortTmp = calcTmpBuf_.Get<float>()[expertAlign_ * 2];
        PipeBarrier<PIPE_ALL>();
        Sort<float, true>(sortedScore, xNormWithBiasTensor, expertIdTensor, sortTmp,
                          expertAlign_ / SORT_UNIT);
        PipeBarrier<PIPE_V>();

        // ids: first k ints of the index half are the top-k experts.
        // scores: gather from xNorm (probs) by those ids for exact fp32 values.
        LocalTensor<int32_t> topKIds = sortedScore.ReinterpretCast<int32_t>();
        LocalTensor<float> yLocal = yOutQueue_.AllocTensor<float>();
        LocalTensor<int32_t> idxLocal = idxOutQueue_.AllocTensor<int32_t>();
        DataCopy(idxLocal, topKIds, kAlign_);
        PipeBarrier<PIPE_V>();

        LocalTensor<int32_t> idsWithByte = calcTmpBuf_.Get<int32_t>()[expertAlign_ * 2];
        Muls(idsWithByte, topKIds, static_cast<int32_t>(sizeof(float)), kAlign_);
        PipeBarrier<PIPE_V>();
        Gather(yLocal, xNormWithBiasTensor, idsWithByte.ReinterpretCast<uint32_t>(),
               static_cast<uint32_t>(0), kAlign_);
        PipeBarrier<PIPE_V>();

        event_t evVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(evVToMte3);
        WaitFlag<HardEvent::V_MTE3>(evVToMte3);
        yOutQueue_.EnQue<float>(yLocal);
        idxOutQueue_.EnQue<int32_t>(idxLocal);
    }

        // Deterministic iterative top-k (k=8 rounds). Buffer plan (floats):
        //   calcTmp: [0,8) reduce val/tmp | [8,16) reduce tmp2
        //            [16,16+E) negOne
        //            [16+E,16+2E) mask (uint8 view, E bytes)
        //            [16+2E,16+3E) laneIdx int32
        //            [16+3E,16+4E) laneIdxF float
        //            [16+4E,16+5E) selBufF
        //            [16+5E,16+6E) maxIdxBufF
        // xNormWithBiasBuf_ holds scores; selected lane set to -inf each round.
        LocalTensor<float> xNormWithBiasTensor = xNormWithBiasBuf_.Get<float>();
        LocalTensor<float> reduceVal = calcTmpBuf_.Get<float>()[0];
        LocalTensor<float> reduceTmp = calcTmpBuf_.Get<float>()[8];
        LocalTensor<float> negOne = calcTmpBuf_.Get<float>()[16];
        LocalTensor<uint8_t> maskU8 = calcTmpBuf_.Get<uint8_t>()[16 * 4 + 8 * expertAlign_ * 4];
        LocalTensor<int32_t> laneIdx = calcTmpBuf_.Get<int32_t>()[16 + 2 * expertAlign_];
        LocalTensor<float> laneIdxF = calcTmpBuf_.Get<float>()[16 + 3 * expertAlign_];
        LocalTensor<float> selBufF = calcTmpBuf_.Get<float>()[16 + 4 * expertAlign_];
        LocalTensor<float> maxIdxF = calcTmpBuf_.Get<float>()[16 + 5 * expertAlign_];
        LocalTensor<float> maxDup = calcTmpBuf_.Get<float>()[16 + 6 * expertAlign_];
        yHalf_ = calcTmpBuf_.Get<T>()[16 + 7 * expertAlign_];

        ArithProgression(laneIdx, static_cast<int32_t>(0), static_cast<int32_t>(1), expertCount_);
        PipeBarrier<PIPE_V>();
        Cast(laneIdxF, laneIdx, RoundMode::CAST_NONE, expertCount_);
        PipeBarrier<PIPE_V>();

        for (int64_t j = 0; j < k_; ++j) {
            ReduceMax(reduceVal, xNormWithBiasTensor, reduceTmp, expertCount_);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
            WaitFlag<HardEvent::V_S>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
            float maxVal = reduceVal.GetValue(0);
            SetFlag<HardEvent::S_V>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
            WaitFlag<HardEvent::S_V>(GetTPipePtr()->FetchEventID(HardEvent::S_V));

            Duplicate(negOne, -1.0f, expertCount_);
            Duplicate(maxDup, maxVal, expertCount_);
            PipeBarrier<PIPE_V>();
            Compare(maskU8, xNormWithBiasTensor, maxDup, CMPMODE::EQ, expertCount_);
            PipeBarrier<PIPE_V>();
            Select(selBufF, maskU8, laneIdxF, negOne, SELMODE::VSEL_TENSOR_TENSOR_MODE, expertCount_);
            PipeBarrier<PIPE_V>();
            ReduceMax(maxIdxF, selBufF, reduceTmp, expertCount_);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
            WaitFlag<HardEvent::V_S>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
            int32_t maxIdx = static_cast<int32_t>(maxIdxF.GetValue(0));
            // NaN/Inf logits (padded dummy rows) break the EQ mask and yield
            // -1; clamp so downstream MoeInitRoutingV2 never sees an invalid
            // expert id.
            if (maxIdx < 0 || maxIdx >= expertCount_) {
                maxIdx = 0;
                maxVal = 0.0f;
            }
            SetFlag<HardEvent::S_V>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
            WaitFlag<HardEvent::S_V>(GetTPipePtr()->FetchEventID(HardEvent::S_V));

            yLocal_.SetValue(j, maxVal);
            idxLocal_.SetValue(j, maxIdx);
            xNormWithBiasTensor.SetValue(maxIdx, -3.4e38f);
            Adds(xNormWithBiasTensor, xNormWithBiasTensor, 0.0f, expertCount_);
            PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_V>();

        // Per-row output: enqueue this row's top-k, cast to fp16, write GM.
        // (Queues handle V->MTE3 sync on EnQue/DeQue; no manual flags needed.)
        yOutQueue_.EnQue<float>(yLocal_);
        idxOutQueue_.EnQue<int32_t>(idxLocal_);
        {
            LocalTensor<float> yRow = yOutQueue_.DeQue<float>();
            Cast(yHalf_, yRow, RoundMode::CAST_NONE, kAlign_);
            PipeBarrier<PIPE_V>();
            DataCopyExtParams cpyParams{1, static_cast<uint32_t>(kAlign_ * sizeof(T)), 0, 0, 0};
            DataCopyPadCustom(yGm_[row_ * kAlign_], yHalf_, cpyParams);
            yOutQueue_.FreeTensor(yRow);
        }
        {
            LocalTensor<int32_t> idxRow = idxOutQueue_.DeQue<int32_t>();
            DataCopyExtParams cpyParams{1, static_cast<uint32_t>(kAlign_ * sizeof(int32_t)), 0, 0, 0};
            DataCopyPadCustom(expertIdxGm_[row_ * kAlign_], idxRow, cpyParams);
            idxOutQueue_.FreeTensor(idxRow);
        }
    }

    __aicore__ inline void CopyOut(int64_t row)
    {
        {
            LocalTensor<float> outLocal = outQueue_.DeQue<float>();
            DataCopyParams cpyParams{1, static_cast<uint16_t>(expertCount_ * sizeof(float) / 32), 0, 0};
            DataCopy(outGm_[row * expertCount_], outLocal, cpyParams);
            event_t eventIdMte3V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
            SetFlag<HardEvent::MTE3_V>(eventIdMte3V);
            WaitFlag<HardEvent::MTE3_V>(eventIdMte3V);
            outQueue_.FreeTensor(outLocal);
        }
        {
            LocalTensor<float> yLocal = yOutQueue_.DeQue<float>();
            LocalTensor<T> yHalf = yHalf_;
            Cast(yHalf, yLocal, RoundMode::CAST_NONE, kAlign_);
            PipeBarrier<PIPE_V>();
            DataCopyExtParams cpyParams{1, static_cast<uint32_t>(kAlign_ * sizeof(T)), 0, 0, 0};
            DataCopyPadCustom(yGm_[row_ * kAlign_], yHalf, cpyParams);
            event_t eventIdMte3V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
            SetFlag<HardEvent::MTE3_V>(eventIdMte3V);
            WaitFlag<HardEvent::MTE3_V>(eventIdMte3V);
            yOutQueue_.FreeTensor(yLocal);
        }
        {
            LocalTensor<int32_t> idxLocal = idxOutQueue_.DeQue<int32_t>();
            DataCopyExtParams cpyParams{1, static_cast<uint32_t>(kAlign_ * sizeof(int32_t)), 0, 0, 0};
            DataCopyPadCustom(expertIdxGm_[row_ * kAlign_], idxLocal, cpyParams);
            event_t eventIdMte3V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
            SetFlag<HardEvent::MTE3_V>(eventIdMte3V);
            WaitFlag<HardEvent::MTE3_V>(eventIdMte3V);
            idxOutQueue_.FreeTensor(idxLocal);
        }
    }

private:
    TPipe *pipe_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> biasGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<int32_t> expertIdxGm_;
    GlobalTensor<float> outGm_;


    TQue<QuePosition::VECIN, 1> xInQueue_;
    TQue<QuePosition::VECOUT, 1> yOutQueue_;
    TQue<QuePosition::VECOUT, 1> idxOutQueue_;
    TQue<QuePosition::VECOUT, 1> outQueue_;
    TBuf<TPosition::VECCALC> biasBuf_;
    TBuf<TPosition::VECCALC> expertIdBuf_;
    TBuf<TPosition::VECCALC> xNormBuf_;
    TBuf<TPosition::VECCALC> xNormWithBiasBuf_;
    TBuf<TPosition::VECCALC> topKExpertIdBuf_;
    LocalTensor<float> yLocal_;
    LocalTensor<T> yHalf_;
    int64_t row_ = 0;
    LocalTensor<int32_t> idxLocal_;

    TBuf<TPosition::VECCALC> calcTmpBuf_;


    int64_t rowCount_ = 0;
    int64_t expertCount_ = 0;
    int64_t expertAlign_ = 0;
    int64_t k_ = 0;
    int64_t kAlign_ = 0;
    int64_t rowsPerCore_ = 0;
    int64_t curRows_ = 0;
    int64_t blockIdx_ = 0;
    bool hasBias_ = false;
};


}  // namespace MoeGatingTopKSoftmaxV310


#endif  // MOE_GATING_TOP_K_SOFTMAX_310P_H_
