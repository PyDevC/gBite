import torch
from gBite import bite_compile
from bert_pytorch import BERT
from gBite.frontend import compile_trace

from torch.fx import symbolic_trace

model = BERT(1000)
model.eval()

dummy_input_ids = torch.randint(0, 1000, (1, 128), dtype=torch.long)
dummy_segment_info = torch.zeros((1, 128), dtype=torch.long)
example_inputs = [dummy_input_ids, dummy_segment_info]

compile_model = torch.compile(model, backend=bite_compile)
compile_model(*example_inputs)
