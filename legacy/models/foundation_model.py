import torch
import torch.nn as nn
import math
from .positional_encoding import PositionalEncoding

class FoundationModel(nn.Module):
    def __init__(self, input_dim: int, model_dim: int, nhead: int, num_encoder_layers: int, dropout: float = 0.1):
        super().__init__()
        self.model_dim = model_dim
        self.input_projector = nn.Linear(input_dim, model_dim)
        self.pos_encoder = PositionalEncoding(model_dim, dropout)
        encoder_layer = nn.TransformerEncoderLayer(d_model=model_dim, nhead=nhead, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        src = self.input_projector(src) * math.sqrt(self.model_dim)
        src = self.pos_encoder(src)
        output = self.transformer_encoder(src)
        return output
