"""Full MoE chain: gate_up -> SwiGLU+quantise -> down, ours vs vLLM, CUDA-graph timed.

The single-GEMM comparison (bench_moe_vs_vllm.py) was parity (0.92-1.03x). This chain is the
second half of that question: the one structural difference that survives at parity is scatter
placement. vLLM writes C as (T, topk, N) scattered through sorted_token_ids *at every GEMM*;
this repo writes (P, N) in sorted order and scatters once, at the end. Only a full chain shows
what that difference is worth -- the middle and the down GEMM re-scatter under vLLM, and this
repo's down GEMM consumes the sorted-order output directly.

Contract notes, verified against vLLM's fused_moe.py and the extracted kernel:

  * vLLM's down GEMM is the SAME fused_moe_kernel called with top_k=1, over the SAME
    sorted_token_ids/expert_ids, consuming the slot-major fp8 activation directly
    (kernel: offs_token // 1 == offs_token). Its output is again (T, topk, H) scattered, and
    vLLM reduces the expert dimension with ops.moe_sum. The real stack therefore scatters at
    gate_up, re-scatters at down, and reduces once -- three layout passes past the GEMMs.
  * The middle step (silu + blockwise quantise) is shared: vLLM's gate_up output C1 is
    (T, topk, 2F) contiguous, and reshape(T*topk, 2F) is a zero-copy view with gate in
    [0,F) and up in [F,2F) -- exactly this repo's silu_mul_quant contract (M, 2I). vLLM in
    production runs its own Triton silu; using the fused kernel for both arms isolates the
    GEMM-chain scatter difference, which is what this benchmark is about. (The middle is
    bandwidth-bound either way, so it cannot reverse the chain conclusion.)
  * Both arms run the identical routing (same topk ids), identical quantised weights and
    activations, and the identical middle kernel. The only differences are where the GEMMs
    write (scattered vs sorted) and the final layout pass each needs to reach (T, H).

Per-stage timing uses one CUDA graph per stage (fixed shapes, no host sync anywhere -- the
scatter is torch.index_copy_ over fixed indices, graph-capturable), so the breakdown is launch-
free and each number is the real GPU work of that stage.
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
H = 2048          # hidden
F = 768           # moe_intermediate (gate_up N = 2F = 1536, down N = H = 2048)
SHAPES = [("gate_up", 1536, 2048), ("down", 2048, 768)]   # (label, N, K)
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


def quant_expert_weights(ws):
    """Per-expert blockwise quantise of (E, N, K) bf16 -> (E, N, K) e4m3 + (E, N/128, K/128) f32."""
    b8 = torch.empty_like(ws, dtype=torch.float8_e4m3fn)
    sbs = []
    for e in range(E):
        q, s = ops.quant_fp8_weight(ws[e])
        b8[e] = q
        sbs.append(s)
    return b8, torch.stack(sbs).contiguous()


def main():
    print(f"[gpu] {torch.cuda.get_device_name(0)}   E={E} topk={TOPK} H={H} F={F}")
    print("Full MoE chain, CUDA-graph timed. Stages: gate_up | middle(silu+quant) | down | final_layout")
    print("  ours:  gate_up -> silu_mul_quant -> down, all sorted-order; one final scatter to (T,H)")
    print("  vllm:  gate_up scatter -> silu_mul_quant -> down scatter (top_k=1) -> moe_sum to (T,H)")
    print()
    hdr = (f"{'T':>6} | {'ours blk':>8}{'gate_up':>9}{'middle':>9}{'down':>9}{'scatter':>9}"
           f"{'ours tot':>10} | {'vllm gate_up':>12}{'middle':>9}{'down':>9}{'sum':>9}"
           f"{'vllm tot':>10}{'ratio':>8}{'maxerr':>10}")
    print(hdr)

    # Shared per-shape state: quantised gate_up and down weights, one per shape, reused across T.
    w1 = torch.randn((E, 2 * F, 2048), device="cuda", dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((E, H, F), device="cuda", dtype=torch.bfloat16) * 0.05
    b8_w1, sb_w1 = quant_expert_weights(w1)      # (E, 2F, K1) -> (E, 2F, K1) + (E, 2F/128, K1/128)
    b8_w2, sb_w2 = quant_expert_weights(w2)      # (E, H, F)  -> (E, H, F) + (E, H/128, F/128)
    del w1, w2
    torch.cuda.empty_cache()

    for T in TS:
        x = torch.randn((T, 2048), device="cuda", dtype=torch.bfloat16)
        a8_in, sa_in = ops.quant_fp8_activation(x)   # (T, K1) e4m3, (T, K1/128) f32
        del x
        ids = routing(T)

        # ---- vLLM config, sorted_token_ids in vLLM convention, C buffers (T, topk, N) ----
        cfg1 = get_default_config(T, E, 2 * F, 2048, TOPK, "fp8_w8a8", [128, 128])
        bm1 = cfg1["BLOCK_SIZE_M"]
        vslots, vexperts = align(ids, bm1, True, T)
        npp = torch.tensor([vslots.numel()], device="cuda", dtype=torch.int32)
        C1 = torch.empty((T, TOPK, 2 * F), device="cuda", dtype=torch.bfloat16)
        # down GEMM reuses the SAME sorted_token_ids/expert_ids (vLLM's real behaviour) with
        # top_k=1; its config comes from the slot count T*TOPK, and BLOCK_SIZE_M is forced to the
        # shared alignment block so the grid's M-blocks line up with expert_ids (one entry per
        # bm1-block). Other tiles stay vLLM's defaults for the down shape.
        cfg2 = get_default_config(T * TOPK, E, H, F, 1, "fp8_w8a8", [128, 128])
        cfg2["BLOCK_SIZE_M"] = bm1
        npp2 = npp     # same padded slot array, same num_tokens_post_padded
        C2 = torch.empty((T, TOPK, H), device="cuda", dtype=torch.bfloat16)

        # ---- ours config, sorted_token_ids in this repo's convention, out buffers (P, N) ----
        mslots, mexperts = align(ids, MY_BLOCKS[0], False, T)
        best, best_blk = None, None
        for blk in MY_BLOCKS:
            if not any(b == blk and 2 * F % tn == 0 for b, tn in ops.moe_block_sizes()):
                continue
            s, e = align(ids, blk, False, T)
            out1 = torch.empty((s.numel(), 2 * F), device="cuda", dtype=torch.bfloat16)
            out2 = torch.empty((s.numel(), H), device="cuda", dtype=torch.bfloat16)
            f = lambda s=s, e=e, o=out1, b=blk: ops.moe_blockwise_gemm(  # noqa: E731
                a8_in, b8_w1, sa_in, sb_w1, s, e, b, out=o)
            t = graph_time(f)
            if best is None or t < best:
                best, best_blk = t, blk
            del out1, out2
            torch.cuda.empty_cache()
        blk = best_blk
        mslots, mexperts = align(ids, blk, False, T)
        P = mslots.numel()
        ours_out1 = torch.empty((P, 2 * F), device="cuda", dtype=torch.bfloat16)
        ours_out2 = torch.empty((P, H), device="cuda", dtype=torch.bfloat16)

        # ---- chain callables (one CUDA graph each; fixed shapes) ----
        gate_up_ours = lambda: ops.moe_blockwise_gemm(  # noqa: E731
            a8_in, b8_w1, sa_in, sb_w1, mslots, mexperts, blk, out=ours_out1)
        gate_up_vllm = lambda: vllm_fused_moe_gemm(  # noqa: E731
            a8_in, b8_w1, C1, sa_in, sb_w1, vslots, vexperts, npp, TOPK, cfg1)

        # The two GEMMs write in different orders, so the middle runs on different permutations:
        #   ours   -- ours_out1 is sorted (expert-major, our padding), P rows.
        #   vllm   -- C1 is (T,topk,2F); mid_view rows are the flat (token*topk+expert) slots in
        #             token-major order, exactly T*TOPK rows (vLLM's scatter, no padding here).
        # The middle kernel is the same; only the row count and permutation differ.
        mid_view = C1.view(T * TOPK, 2 * F)
        # Materialise each arm's middle output into fixed buffers for the down stage.
        # The middle is timed EAGERLY, not via CUDA graph: silu_mul_quant allocates fresh output
        # each call, and capturing an allocating op breaks the address linkage with the eager
        # buffers the down stage reads (measured: down read nan after the middle was graph-captured
        # -- the graph-private allocator served addresses that later got reused). Eager timing is
        # honest here anyway: the middle is bandwidth-bound and its ~10us launch cost is real.
        gate_up_ours()
        gate_up_vllm()
        ours_q, ours_scale = ops.silu_mul_quant(ours_out1)
        vllm_q, vllm_scale = ops.silu_mul_quant(mid_view)
        middle_ours = lambda: ops.silu_mul_quant(ours_out1)
        middle_vllm = lambda: ops.silu_mul_quant(mid_view)

        # Down GEMM input order matches each arm's down-GEMM convention:
        #   ours -- the sorted-order chain feeds slot-major activation with an IDENTITY mapping
        #           (sorted_token_ids = arange(P)); the kernel reads A[s] directly, no gather.
        #           Padding rows are physically present (silu on padded rows yields zeros).
        #   vllm -- vllm_q is flat token-major slot order, gathered by vslots (flat token*topk+k).
        identity_slots = torch.arange(P, device="cuda", dtype=torch.int32)
        down_ours = lambda: ops.moe_blockwise_gemm(  # noqa: E731
            ours_q, b8_w2, ours_scale, sb_w2, identity_slots, mexperts, blk, out=ours_out2)
        down_vllm = lambda: vllm_fused_moe_gemm(  # noqa: E731
            vllm_q, b8_w2, C2, vllm_scale, sb_w2, vslots, vexperts, npp2, 1, cfg2)

        # ours final scatter: (P,H) sorted -> (T,H) token-major. index_add_ is NOT graph-
        # capturable ("operation not permitted when stream is capturing"), so reduce the same
        # way vLLM does: gather each (token, expert) row via a fixed index tensor, then sum the
        # expert dimension. index_select is a plain gather kernel and captures fine.
        # Both aligns (vLLM's vslots and ours mslots) order the VALID slots identically
        # (stable argsort by expert, then token) -- only the padding differs, so map each
        # vLLM flat index (token*topk+k) to our sorted slot position via the valid slots.
        vllm_valid = vslots < T * TOPK
        inv = torch.empty(T * TOPK, device="cuda", dtype=torch.int32)
        inv[vslots[vllm_valid]] = torch.arange(P, device="cuda", dtype=torch.int32)[mslots >= 0]
        final_ours = torch.empty((T, H), device="cuda", dtype=torch.bfloat16)
        def scatter_ours():
            gathered = ours_out2.index_select(0, inv)          # (T*TOPK, H) in flat slot order
            final_ours.copy_(gathered.view(T, TOPK, H).sum(dim=1))
        # vLLM final: moe_sum over the expert dimension (router weight 1 in this chain).
        final_vllm = torch.empty_like(C2.sum(dim=1))
        def sum_vllm():
            final_vllm.copy_(C2.sum(dim=1))

        # ---- correctness gate FIRST, fully eager, in fresh buffers ----
        # (run before any graph capture: the caching-allocator/graph interaction can move shared
        # input buffers, so the gate must not share memory with the timed stages.)
        # Absolute error: per-slot down outputs agree to ~1e-4 across the whole T range (measured);
        # a structural indexing bug shows as maxerr near 1.
        g1 = torch.empty_like(ours_out1)
        g2 = torch.empty_like(ours_out2)
        ops.moe_blockwise_gemm(a8_in, b8_w1, sa_in, sb_w1, mslots, mexperts, blk, out=g1)
        gq, gsa = ops.silu_mul_quant(g1)
        ops.moe_blockwise_gemm(gq, b8_w2, gsa, sb_w2, identity_slots, mexperts, blk, out=g2)
        vC1 = torch.empty_like(C1)
        vC2 = torch.empty_like(C2)
        vllm_fused_moe_gemm(a8_in, b8_w1, vC1, sa_in, sb_w1, vslots, vexperts, npp, TOPK, cfg1)
        vq, vsa = ops.silu_mul_quant(vC1.view(T * TOPK, 2 * F))
        vllm_fused_moe_gemm(vq, b8_w2, vC2, vsa, sb_w2, vslots, vexperts, npp2, 1, cfg2)
        ours_final = g2.index_select(0, inv).view(T, TOPK, H).sum(dim=1)
        vllm_final = vC2.sum(dim=1)
        diff = (ours_final.float() - vllm_final.float()).abs()
        maxerr = diff.max().item()
        has_nan = torch.isnan(diff).any().item()
        has_inf = torch.isinf(diff).any().item()
        del g1, g2, gq, gsa, vC1, vC2, vq, vsa
        torch.cuda.empty_cache()

        # ---- timings ----
        # The middle allocates fresh output each call, so it is timed eagerly (its ~10us launch
        # is real; the kernel is bandwidth-bound so eager vs graph differ only by that overhead).
        # NOTE: capture the down graphs AFTER the middle buffers exist, and do NOT re-capture
        # anything after timing that could move the buffers the down graphs read.
        t_gate_ours = graph_time(gate_up_ours)
        t_gate_vllm = graph_time(gate_up_vllm)
        # Run the gate_up graphs so ours_out1/C1 are final, then materialise the middle from them.
        gate_up_ours()
        gate_up_vllm()
        ours_q, ours_scale = ops.silu_mul_quant(ours_out1)
        vllm_q, vllm_scale = ops.silu_mul_quant(mid_view)
        t_mid_ours = timeit(middle_ours, iters=40, warmup=10)
        t_mid_vllm = timeit(middle_vllm, iters=40, warmup=10)
        t_down_ours = graph_time(down_ours)
        t_down_vllm = graph_time(down_vllm)
        t_scatter_ours = graph_time(scatter_ours)
        t_sum_vllm = graph_time(sum_vllm)

        ours_tot = t_gate_ours + t_mid_ours + t_down_ours + t_scatter_ours
        vllm_tot = t_gate_vllm + t_mid_vllm + t_down_vllm + t_sum_vllm

        print(f"{T:>6} | {best_blk:>8}{t_gate_ours:>9.1f}{t_mid_ours:>9.1f}{t_down_ours:>9.1f}"
              f"{t_scatter_ours:>9.1f}{ours_tot:>10.1f} | {t_gate_vllm:>12.1f}{t_mid_vllm:>9.1f}"
              f"{t_down_vllm:>9.1f}{t_sum_vllm:>9.1f}{vllm_tot:>10.1f}{ours_tot / vllm_tot:>8.2f}x"
              f"{'NAN' if has_nan else (f'{maxerr:>9.1e}' if not has_inf else 'INF')}", flush=True)

        del a8_in, sa_in, C1, C2, ours_out1, ours_out2, ours_q, ours_scale, vllm_q, vllm_scale
        torch.cuda.empty_cache()
    del b8_w1, sb_w1, b8_w2, sb_w2
    print("\nDONE", flush=True)


main()
