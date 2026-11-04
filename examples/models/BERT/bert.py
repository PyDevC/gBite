import torch
from transformers import AutoTokenizer, AutoModel

from gBite import bite_compile

# Loading model from huggingface
online_tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
online_model = AutoModel.from_pretrained('bert-base-uncased')

dummy_input_ids = torch.randint(0, 1000, (1, 128), dtype=torch.long)
dummy_attention_mask = torch.ones((1, 128), dtype=torch.long)

compiled = torch.compile(online_model, backend=bite_compile)
print(compiled(dummy_input_ids, dummy_attention_mask))
