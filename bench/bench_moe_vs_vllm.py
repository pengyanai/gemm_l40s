"""This repo's grouped MoE GEMM against vLLM's Triton fused_moe kernel.

This is the comparison that decides whether the grouped kernel is worth shipping. The earlier
baseline -- index_select then one dense GEMM per expert -- is not what vLLM actually runs, so
beating it by 1.5-4.4x said nothing about the real alternative.

Two contract differences, kept rather than papered over:

  * vLLM's sorted_token_ids holds flat (token, k) indices in [0, M*topk) and marks padding with
    values >= M*topk; the kernel recovers the A row with // top_k. This repo's holds the token
    row directly and marks padding as negative. Both are built from one routing here.
  * vLLM writes C as (M, top_k, N), scattered through sorted_token_ids. This repo writes (P, N)
    in sorted order. vLLM therefore scatters at every GEMM while this repo scatters once at the
    end of the chain, so vLLM is doing slightly more work per launch -- worth remembering when
    reading the ratio.

vLLM ships no tuned MoE config for these shapes on the L40S (its three L40S files are
E=128,N=1856 / E=128,N=928 / E=8,N=3584), so this runs its default config, which is what the
card gets today.
"""
import os
import sys

os.environ["TORCH_CUDA_ARCH_LIST"] = os.environ.get("GEMM_ARCH") or "8.9"

import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from bench_common import timeit  # noqa: E402
from gemm_l40s import ops  # noqa: E402
from vllm_fused_moe_extracted import get_default_config, vllm_fused_moe_gemm  # noqa: E402

E, TOPK = 128, 8
SHAPES = [("gate_up", 1536, 2048), ("down", 2048, 768)]
TS = [16, 64, 256, 1024, 4096]
MY_BLOCKS = [32, 64, 128]


def routing(T):
    return torch.rand((T, E), device="cuda").topk(TOPK, dim=1).indices.int()


def align(topk_ids, block_m, vllm_style, T):
    """One routing, two conventions. vllm_style keeps flat topk indices and pads high."""
    flat = topk_ids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=E)
    pad_val = T * TOPK if vllm_style else -1
    slots, experts, pos = [], [], 0
    for e in range(E):
        c = int(counts[e])
        if c == 0:
            continue
        chunk = order[pos:pos + c].int()
        pos += c
        slots.append(chunk if vllm_style else (chunk // TOPK))
        pad = (-c) % block_m
        if pad:
            slots.append(torch.full((pad,), pad_val, dtype=torch.int32, device="cuda"))
        experts.append(torch.full(((c + pad) // block_m,), e, dtype=torch.int32, device="cuda"))
    return torch.cat(slots), torch.cat(experts)


def graph_time(fn, reps=5, iters=40):
    torch.cuda.synchronize()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    return timeit(g.replay, iters=iters, warmup=5) / reps


def main():
    print(f"[gpu] {torch.cuda.get_device_name(0)}   E={E} topk={TOPK}")
    print(f"\n{'shape':<9}{'T':>6} | {'vLLM cfg (M,N,K,g,w,s)':>26}{'vLLM':>9} | "
          f"{'ours blk':>9}{'ours':>9}{'speedup':>9}")
    for name, N, K in SHAPES:
        ws = torch.randn((E, N, K), device="cuda", dtype=torch.bfloat16) * 0.05
        b8 = torch.empty((E, N, K), device="cuda", dtype=torch.float8_e4m3fn)
        sbs = []
        for e in range(E):
            q, s = ops.quant_fp8_weight(ws[e])
            b8[e] = q
            sbs.append(s)
        sb = torch.stack(sbs).contiguous()
        del ws
        torch.cuda.empty_cache()
        for T in TS:
            x = torch.randn((T, K), device="cuda", dtype=torch.bfloat16)
            a8, sa = ops.quant_fp8_activation(x)
            del x
            ids = routing(T)

            cfg = get_default_config(T, E, N, K, TOPK, "fp8_w8a8", [128, 128])
            bm = cfg["BLOCK_SIZE_M"]
            vslots, vexperts = align(ids, bm, True, T)
            npp = torch.tensor([vslots.numel()], device="cuda", dtype=torch.int32)
            C = torch.empty((T, TOPK, N), device="cuda", dtype=torch.bfloat16)
            vllm = lambda: vllm_fused_moe_gemm(  # noqa: E731
                a8, b8, C, sa, sb, vslots, vexperts, npp, TOPK, cfg)
            try:
                t_v = graph_time(vllm)
            except Exception as exc:
                print(f"{name:<9}{T:>6} | vLLM FAILED {str(exc)[:60]}")
                continue

            best, best_blk = None, None
            for blk in MY_BLOCKS:
                if not any(b == blk and N % tn == 0 for b, tn in ops.moe_block_sizes()):
                    continue
                mslots, mexperts = align(ids, blk, False, T)
                out = torch.empty((mslots.numel(), N), device="cuda", dtype=torch.bfloat16)
                mine = lambda s=mslots, e=mexperts, o=out, b=blk: ops.moe_blockwise_gemm(  # noqa
                    a8, b8, sa, sb, s, e, b, out=o)
                t = graph_time(mine)
                if best is None or t < best:
                    best, best_blk = t, blk
                del out
                torch.cuda.empty_cache()
            sig = f"{bm},{cfg['BLOCK_SIZE_N']},{cfg['BLOCK_SIZE_K']},{cfg['GROUP_SIZE_M']}," \
                  f"{cfg['num_warps']},{cfg['num_stages']}"
            print(f"{name:<9}{T:>6} | {sig:>26}{t_v:>8.1f}u | {best_blk:>9}{best:>8.1f}u"
                  f"{t_v / best:>8.2f}x", flush=True)
            del a8, sa, C
            torch.cuda.empty_cache()
        del b8, sb
        torch.cuda.empty_cache()
    print("\nDONE", flush=True)


main()
