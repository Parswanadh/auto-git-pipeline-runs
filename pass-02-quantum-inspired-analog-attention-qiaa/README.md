import torch
import torch.nn as nn
from qiaa import QIAAAttention

class TransformerModel(nn.Module):
    def __init__(self):
        super(TransformerModel, self).__init__()
        self.attention = QIAAAttention(num_heads=8, hidden_size=512)

    def forward(self, input_ids, attention_mask):
        outputs = self.attention(input_ids, attention_mask)
        return outputs

model = TransformerModel()
input_ids = torch.randn(1, 10, 512)
attention_mask = torch.randn(1, 10)
outputs = model(input_ids, attention_mask)