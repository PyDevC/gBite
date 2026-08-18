import torch
from gBite import bite_compile

class BERT(torch.nn.Module):
    # Not BERT just test example
    def __init__(self):
        super().__init__()
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        return self.relu(x)

compile_model = torch.compile(BERT(), backend=bite_compile)
t = torch.tensor([1, 2, 3, -2, -3, 4])
out = compile_model(t)
print(out)
