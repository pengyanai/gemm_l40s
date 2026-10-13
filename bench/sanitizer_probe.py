import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from gemm_l40s import ops

print("SANITIZER_EXTENSION=" + ops.gemm_l40s.__file__, flush=True)
torch.manual_seed(3)
for m,k in [(1,128),(3,384)]:
    x=torch.randn(m,k,device='cuda',dtype=torch.bfloat16)
    q,s=ops.quant_fp8_activation(x)
    assert torch.isfinite(s).all()
for m,n,k in [(1,128,64),(33,128,128)]:
    a=torch.ones(m,k,device='cuda',dtype=torch.float8_e4m3fn)
    b=torch.ones(n,k,device='cuda',dtype=torch.float8_e4m3fn)
    torch.testing.assert_close(ops.matmul_fp8(a,b).float(),torch.full((m,n),float(k),device='cuda'),rtol=0,atol=0)
a=torch.ones(3,128,device='cuda',dtype=torch.float8_e4m3fn)
b=torch.ones(2,128,128,device='cuda',dtype=torch.float8_e4m3fn)
sa=torch.ones(3,1,device='cuda'); sb=torch.ones(2,1,1,device='cuda')
for block in [64,128]:
    slots=torch.full((2*block,),-1,device='cuda',dtype=torch.int32)
    slots[0]=2; slots[block]=0
    experts=torch.tensor([1,0],device='cuda',dtype=torch.int32)
    q,s=ops.moe_blockwise_gemm_act(a,b,sa,sb,slots,experts,block)
    assert torch.count_nonzero(q.float()[slots<0])==0
    d=ops.moe_blockwise_gemm(a,b,sa,sb,slots,experts,block)
    assert torch.count_nonzero(d[slots<0])==0
q,s=ops.matmul_fp8_swiglu_act(a,torch.ones(256,128,device='cuda',dtype=torch.float8_e4m3fn),sa,torch.ones(2,1,device='cuda'))
for bias in [None,torch.zeros(192,device='cuda',dtype=torch.float16)]:
    d=ops.matmul(torch.ones(128,32,device='cuda',dtype=torch.float16),torch.ones(192,32,device='cuda',dtype=torch.float16),bias)
    assert torch.all(d==32)
torch.cuda.synchronize()
print('SANITIZER_PROBE_DONE',flush=True)
