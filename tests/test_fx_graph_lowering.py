from unittest import TestCase

class TestFxGraphLowering(TestCase):
    def test_bert_lowering(self):
        import torch
        from bert_pytorch import BERT
        from gBite import bite_compile
        model = BERT(1000)
        model.eval()
        
        dummy_input_ids = torch.randint(0, 1000, (1, 128), dtype=torch.long)
        dummy_segment_info = torch.zeros((1, 128), dtype=torch.long)
        example_inputs = [dummy_input_ids, dummy_segment_info]
        compiled = torch.compile(model, backend=bite_compile)
        compiled(*example_inputs)
