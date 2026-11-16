import torch
from gBite import bite_compile_mlir
from bert_pytorch import BERT

model = BERT(1000)
model.eval()

dummy_input_ids = torch.randint(0, 1000, (1, 128), dtype=torch.long)
dummy_segment_info = torch.zeros((1, 128), dtype=torch.long)
example_inputs = [dummy_input_ids, dummy_segment_info]

bite_compile_mlir(model, example_inputs, device="rocm", chipset="gfx1101")
