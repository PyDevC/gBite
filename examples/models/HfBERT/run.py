import time
import torch
from transformers import AutoTokenizer, AutoModel

from gBite import bite_compile_mlir

device = "rocm" if torch.version.hip else "cuda"
chipset = "gfx1101" if torch.version.hip else "sm_89"
blas_backend = "rocblas" if torch.version.hip else "cublas"

model = AutoModel.from_pretrained('bert-base-uncased')

for module in model.modules():
    module._non_persistent_buffers_set.clear()

dummy_input_ids = torch.randint(0, 1000, (1, 128), dtype=torch.long)
dummy_attention_mask = torch.ones((1, 128), dtype=torch.long)
example_inputs = [dummy_input_ids, dummy_attention_mask]

compiled = bite_compile_mlir(
    model,
    example_inputs,
    device=device,
    chipset=chipset,
    blas_backend=blas_backend
)

gpu_inputs = [t.to("cuda") for t in example_inputs]
t0 = time.time_ns()
compiled(*gpu_inputs)
t1 = time.time_ns()
torch.cuda.synchronize()

print((t1 - t0)/10e6)
