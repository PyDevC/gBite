import time
import torch
from bert_pytorch.model import BERT
from gBite import bite_compile_mlir


vocab_size = 30522
hidden_size = 768
n_layers = 12
attn_heads = 12
seq_len = 128
batch_size = 2

device = "rocm" if torch.version.hip else "cuda"
chipset = "gfx1101" if torch.version.hip else "sm_89"
blas_backend = "rocblas" if torch.version.hip else "cublas"

model = BERT(
    vocab_size=vocab_size,
    hidden=hidden_size,
    n_layers=n_layers,
    attn_heads=attn_heads,
    dropout=0.0,
).eval()

input_ids= torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.int64)
segment_info= torch.zeros((batch_size, seq_len), dtype=torch.int64)
example_inputs = [input_ids, segment_info]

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

print(f"{(t1 - t0) / 1e6:.3f} ms")
