import time
import torch
from bert_pytorch.model import BERT
from gBite import bite_compile_mlir


vocab_size = 30522
hidden_size = 768
n_layers = 12
attn_heads = 12
seq_len = 128
batch_size = 1

model = BERT(
    vocab_size=vocab_size,
    hidden=hidden_size,
    n_layers=n_layers,
    attn_heads=attn_heads,
    dropout=0.0,
).eval()

# 2. Create example inputs for MLIR tracing (CPU) and GPU inference (.cuda())
input_ids= torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.int64)
segment_info= torch.zeros((batch_size, seq_len), dtype=torch.int64)
example_inputs = [input_ids, segment_info]

t0 = time.perf_counter()
compiled = bite_compile_mlir(
    model,
    example_inputs,
    device="rocm",
    chipset="gfx1101",
)

gpu_inputs = [t.to("cuda") for t in example_inputs]
compiled(*gpu_inputs)
torch.cuda.synchronize()
