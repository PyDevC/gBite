import torch
import torch.nn as nn
from gBite import bite_compile
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 32)
    def forward(self, x):
        return self.linear(x)

model = Net()
dummy = torch.randint(0, 1000, (8, ), dtype=torch.float32)
compiled = torch.compile(model, backend=bite_compile)
compiled(dummy)
