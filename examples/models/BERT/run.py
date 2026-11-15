import torch
from bert_pytorch import BERT

from gBite import bite_compile_mlir

model = BERT(1000)
model.eval()

dummy_input_ids = torch.randint(0, 1000, (1, 128), dtype=torch.long)
dummy_segment_info = torch.zeros((1, 128), dtype=torch.long)
compiled = bite_compile_mlir(model, [dummy_input_ids, dummy_segment_info], target="rocm", chip="gfx1101")
out = compiled(dummy_input_ids, dummy_segment_info)
print(out)
