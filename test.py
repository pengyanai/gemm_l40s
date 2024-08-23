import torch
from gemm_l40s.ops import matmul

torch.manual_seed(0)

M, N, K = 1024, 3072, 3072

scale = 1e-1
a = torch.randn((M, K), device='cuda', dtype=torch.float16) * scale
b = torch.randn((N, K), device='cuda', dtype=torch.float16) * scale
bias = torch.randn((N), device='cuda', dtype=torch.float16) * scale
for _ in range(10):
  o1 = a @ b.T
  o2 = matmul(a, b, bias=None)
print(torch.allclose(o1, o2, rtol=1e-01, atol=1e-01))