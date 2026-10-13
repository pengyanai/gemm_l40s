import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import torch


def extension(path):
    spec = importlib.util.spec_from_file_location('gemm_l40s', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def graph(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(20):
            fn()
    return g


def measure_pair(a, b):
    results = [[], []]
    for round_index in range(12):
        for index in ([0, 1] if round_index % 2 == 0 else [1, 0]):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            (a, b)[index].replay()
            end.record()
            end.synchronize()
            results[index].append(start.elapsed_time(end) * 1000 / 20)
    medians = [statistics.median(x) for x in results]
    return {'a_us':medians[0], 'b_us':medians[1], 'a_over_b':medians[0]/medians[1],
            'paired_ratios':[x/y for x,y in zip(*results)], 'samples_us':results}


def run(a, b, stage):
    torch.manual_seed(7)
    cases=[]
    for grouped in [False, True]:
        m,n,k= (16384,2048,768) if grouped else (128,2048,3072)
        if grouped:
            slots=torch.arange(m,device='cuda',dtype=torch.int32) % 256
            slots[::17]=-1
            experts=torch.arange(m//128,device='cuda',dtype=torch.int32)
            x=torch.randn(256,k,device='cuda',dtype=torch.bfloat16)*.1
            w=torch.randn(128,n,k,device='cuda',dtype=torch.bfloat16)*.1
        else:
            x=torch.randn(m,k,device='cuda',dtype=torch.bfloat16)*.1
            w=torch.randn(n,k,device='cuda',dtype=torch.bfloat16)*.1
        def quant(x):
            groups=x.float().reshape(*x.shape[:-1],k//128,128)
            scale=groups.abs().amax(-1).clamp_min(1e-12)/torch.full_like(groups[...,0],448.)
            return (groups/scale.unsqueeze(-1)).to(torch.float8_e4m3fn).reshape_as(x),scale.contiguous()
        a8,sa=quant(x)
        def weight(w):
            blocks=w.float().reshape(n//128,128,k//128,128)
            scale=blocks.abs().amax((1,3)).clamp_min(1e-12)/448.
            return (blocks/scale[:,None,:,None]).to(torch.float8_e4m3fn).reshape_as(w),scale.contiguous()
        if grouped:
            weights=[weight(t) for t in w]
            w8=torch.stack([t[0] for t in weights]); sw=torch.stack([t[1] for t in weights])
        else:
            w8,sw=weight(w)
        outputs=[(torch.empty(m,n,device='cuda',dtype=torch.float8_e4m3fn),torch.empty(m,n//128,device='cuda')) for _ in range(2)]
        functions=[]
        for module,(q,s) in zip([a,b],outputs):
            if grouped:
                functions.append(lambda module=module,q=q,s=s: module.forward_fp8_moe_act(a8,w8,sa,sw,slots,experts,128,q,s))
            else:
                functions.append(lambda module=module,q=q,s=s: module.forward_fp8_act(a8,w8,sa,sw,q,s))
        for fn in functions: fn()
        torch.cuda.synchronize()
        byte_diff=int((outputs[0][0].view(torch.uint8)!=outputs[1][0].view(torch.uint8)).sum())
        scale_diff=int((outputs[0][1]!=outputs[1][1]).sum())
        assert byte_diff==0 and scale_diff==0,(stage,grouped,byte_diff,scale_diff)
        if grouped: assert torch.count_nonzero(outputs[1][0].float()[slots<0])==0
        timing=measure_pair(*[graph(fn) for fn in functions])
        record={'stage':stage,'grouped':grouped,'M':m,'N':n,'K':k,'byte_diffs':byte_diff,'scale_diffs':scale_diff,**timing}
        cases.append(record); print(json.dumps(record),flush=True)
    return cases


if __name__=='__main__':
    import sys
    paths=sys.argv[1:]
    if len(paths) < 2:
        raise SystemExit('Usage: python bench/cutlass_api_ab.py control.so candidate.so [next.so]')
    records=[]
    for a,b in zip(paths,paths[1:]):
        records.extend(run(extension(a),extension(b),Path(b).stem))
    Path('cutlass_ab_result.json').write_text(json.dumps(records,indent=2))
    metadata = {'gpu':torch.cuda.get_device_name(), 'capability':torch.cuda.get_device_capability(),
                'torch':torch.__version__, 'cuda':torch.version.cuda,
                'binaries':{str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}}
    Path('cutlass_ab_metadata.json').write_text(json.dumps(metadata,indent=2))
    print('CUTLASS_AB_DONE',flush=True)
