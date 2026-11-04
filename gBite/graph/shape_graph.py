from torch.fx import GraphModule

class ShapeGraph:
    def __init__(self, gm: GraphModule):
        self.gm = gm
