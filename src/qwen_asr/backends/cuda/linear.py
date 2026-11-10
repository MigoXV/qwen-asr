"""A100 小批量 BF16 投影；形状选择留在算子内部以兼容动态编译。"""

import torch
import triton
import triton.language as tl
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

# 仅启用经过 A100 / 1.7B 微测的矩阵；大 gate/up 与词表投影保留 cuBLAS。
SUPPORTED_SHAPES = {(4096, 2048), (2048, 2048), (2048, 6144)}


@triton.jit
def _single_row(X, W, Y, N: tl.constexpr, K: tl.constexpr,
                BN: tl.constexpr, BK: tl.constexpr):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.full((BN,), 0, tl.float32)
    for start in range(tl.cdiv(K, BK)):
        kk = start * BK + k
        w = tl.load(W + n[:, None] * K + kk[None, :],
                    mask=(n[:, None] < N) & (kk[None, :] < K), other=0).to(tl.float32)
        x = tl.load(X + kk, mask=kk < K, other=0).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1)
    tl.store(Y + n, acc, mask=n < N)


@triton.jit
def _split_k(X, W, Partial, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
             BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr):
    tile, part = tl.program_id(0), tl.program_id(1)
    m = tl.arange(0, 16)
    n = tile * BN + tl.arange(0, BN)
    k = part * BK + tl.arange(0, BK)
    acc = tl.zeros((16, BN), tl.float32)
    for _ in range(tl.cdiv(K, BK * SPLIT)):
        x = tl.load(X + m[:, None] * K + k[None, :],
                    mask=(m[:, None] < M) & (k[None, :] < K), other=0)
        w = tl.load(W + n[None, :] * K + k[:, None],
                    mask=(n[None, :] < N) & (k[:, None] < K), other=0)
        acc += tl.dot(x, w)
        k += BK * SPLIT
    tl.store(Partial + part * M * N + m[:, None] * N + n[None, :], acc,
             mask=(m[:, None] < M) & (n[None, :] < N))


@triton.jit
def _sum_partials(Partial, Y, M: tl.constexpr, N: tl.constexpr,
                  SPLIT: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for part in tl.static_range(SPLIT):
        acc += tl.load(Partial + part * M * N + i, mask=i < M * N, other=0)
    tl.store(Y + i, acc, mask=i < M * N)


@torch.library.custom_op("qwen_asr_cuda::small_linear", mutates_args=(), device_types="cuda")
def small_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    n = weight.shape[0]
    # 不能把行数判断放在 quant_method.apply：vLLM 会以 prefill 形状追踪
    # 整个动态范围，否则解码快路径会在追踪阶段被裁掉。
    if not 1 <= m <= 8:
        return torch.nn.functional.linear(x, weight)
    output = x.new_empty((m, n))
    if m == 1:
        _single_row[(triton.cdiv(n, 4),)](
            x, weight, output, n, k, 4, 2048, num_warps=4, enable_fp_fusion=False)
    else:
        if k == 6144:
            bn, bk, split = 64, 128, 8
        elif n == 4096:
            bn, bk, split = 64, 64, 4
        else:
            bn, bk, split = 32, 128, 4
        partial = torch.empty((split, m, n), device=x.device, dtype=torch.float32)
        _split_k[(triton.cdiv(n, bn), split)](
            x, weight, partial, m, n, k, bn, bk, split, num_warps=4)
        _sum_partials[(triton.cdiv(m * n, 512),)](
            partial, output, m, n, split, 512, num_warps=4)
    return output


@small_linear.register_fake
def _small_linear_fake(x, weight):
    return x.new_empty((x.shape[0], weight.shape[0]))


class CUDASmallLinearMethod(UnquantizedLinearMethod):
    """只替换所属模型实例的无量化方法，保留权重加载和原参数名称。"""

    def apply(self, layer, x, bias=None):
        weight = layer.weight
        if (x.ndim == 2 and x.is_cuda and x.dtype == torch.bfloat16
                and weight.dtype == x.dtype and bias is None
                and x.is_contiguous() and weight.is_contiguous()
                and tuple(weight.shape) in SUPPORTED_SHAPES):
            return small_linear(x, weight)
        return super().apply(layer, x, bias)
