"""Is the grouped kernel worth shipping, and what does the alignment block cost?

Two questions in one setup, because they share it:

  1. Does grouped beat the alternative that needs no new kernel -- gather the rows with
     index_select, then run one dense GEMM per expert? The grouped kernel's whole claim is that
     it skips the gathered copy's round trip through memory. If it cannot beat gather+dense it
     is not worth the maintenance.
  2. moe_align_block_size pads every expert's run up to block_m, and that padding is arithmetic
     the GPU performs and throws away. A larger block wants fewer, wider launches; a smaller one
     wastes less. The crossover depends on how skewed the routing is.

Shapes are Qwen3-30B-A3B's expert GEMMs. Timing is under CUDA graph replay: eager numbers put
the same ~12us of launch path on both sides and squeeze the ratio toward 1
(docs/APPENDIX_PITFALLS.md).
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

E, TOPK, H = 128, 8, 2048
SHAPES = [("gate_up", 1536, 2048), ("down", 2048, 768)]
TS = [16, 64, 256, 1024, 4096]
BLOCKS = [32, 64, 128]


def route(T, skew):
    """top-k expert ids. skew=0 is uniform; larger values concentrate mass on a few experts."""
    if skew == 0:
        logits = torch.rand((T, E), device="cuda")
    else:
        bias = torch.linspace(skew, 0.0, E, device="cuda")
        logits = torch.rand((T, E), device="cuda") + bias
    return logits.topk(TOPK, dim=1).indices.int()


def align(topk_ids, block_m):
    flat = topk_ids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=E)
    slots, experts, pos = [], [], 0
    for e in range(E):
        c = int(counts[e])
        if c == 0:
            continue
        rows = (order[pos:pos + c] // TOPK).int()
        pos += c
        pad = (-c) % block_m
        slots.append(rows)
        if pad:
            slots.append(torch.full((pad,), -1, dtype=torch.int32, device=rows.device))
        experts.append(torch.full(((c + pad) // block_m,), e, dtype=torch.int32,
                                  device=rows.device))
    return torch.cat(slots), torch.cat(experts)


def graph_time(fn, reps=5, iters=50):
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
    print("\n=== padding cost of the alignment block (routing only, no GPU work) ===")
    print(f"{'T':>6}{'pairs':>8} | " + "".join(f"{'blk=' + str(b):>22}" for b in BLOCKS))
    print(f"{'':>6}{'':>8} | " + "".join(f"{'slots':>10}{'waste':>12}" for _ in BLOCKS))
    for skew in (0, 3):
        print(f"  -- skew={skew} ({'uniform' if skew == 0 else 'concentrated'}) --")
        for T in TS:
            ids = route(T, skew)
            row = ""
            for b in BLOCKS:
                slots, _ = align(ids, b)
                P, real = slots.numel(), T * TOPK
                row += f"{P:>10}{(P - real) / P * 100:>11.1f}%"
            print(f"{T:>6}{T * TOPK:>8} | {row}")

    print("\n=== grouped vs gather + per-expert dense (CUDA graph, us) ===")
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
        print(f"\n--- {name}: N={N} K={K} ---")
        print(f"{'T':>6}{'blk':>5}{'slots':>8}{'blocks':>8} | {'grouped':>9}{'gather+dense':>14}"
              f"{'speedup':>9} | {'of which gather':>17}")
        for T in TS:
            x = torch.randn((T, K), device="cuda", dtype=torch.bfloat16)
            a8, sa = ops.quant_fp8_activation(x)
            del x
            a8x = torch.cat([a8.view(torch.uint8),
                             torch.zeros((1, K), dtype=torch.uint8, device="cuda")]
                            ).view(torch.float8_e4m3fn)
            sax = torch.cat([sa, torch.zeros((1, sa.shape[1]), device="cuda")])
            for blk in BLOCKS:
                if N % 128 and N % 192:
                    continue
                slots, experts = align(route(T, 0), blk)
                P = slots.numel()
                out = torch.empty((P, N), device="cuda", dtype=torch.bfloat16)
                sid = slots.cpu()
                idx = torch.where(sid >= 0, sid.long(),
                                  torch.full_like(sid.long(), T)).to("cuda")
                ag = torch.empty((P, K), device="cuda", dtype=torch.float8_e4m3fn)
                sg = torch.empty((P, sa.shape[1]), device="cuda", dtype=torch.float32)
                eids = experts.cpu().tolist()

                grouped = lambda: ops.moe_blockwise_gemm(  # noqa: E731
                    a8, b8, sa, sb, slots, experts, blk, out=out)

                def baseline():
                    torch.index_select(a8x.view(torch.uint8), 0, idx,
                                       out=ag.view(torch.uint8))
                    torch.index_select(sax, 0, idx, out=sg)
                    for i, e in enumerate(eids):
                        lo, hi = i * blk, (i + 1) * blk
                        ops.matmul_fp8_blockwise(ag[lo:hi], b8[e], sg[lo:hi], sb[e],
                                                 out=out[lo:hi])

                def gather_only():
                    torch.index_select(a8x.view(torch.uint8), 0, idx,
                                       out=ag.view(torch.uint8))
                    torch.index_select(sax, 0, idx, out=sg)

                try:
                    tg = graph_time(grouped)
                    tb = graph_time(baseline)
                    tgo = graph_time(gather_only)
                except Exception as exc:
                    print(f"{T:>6}{blk:>5}{P:>8}{P // blk:>8} | FAILED {str(exc)[:50]}")
                    continue
                print(f"{T:>6}{blk:>5}{P:>8}{P // blk:>8} | {tg:>8.1f}u{tb:>13.1f}u"
                      f"{tb / tg:>8.2f}x | {tgo:>10.1f}u ({tgo / tb * 100:.0f}%)", flush=True)
                del out, ag, sg
                torch.cuda.empty_cache()
            del a8, sa, a8x, sax
            torch.cuda.empty_cache()
        del b8, sb
        torch.cuda.empty_cache()
    print("\nDONE", flush=True)


main()
