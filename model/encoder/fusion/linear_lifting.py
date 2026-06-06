import torch
import torch.nn as nn

class LinearLifting(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim, bias=True)
        self.norm = nn.LayerNorm(out_dim)
        self.act = nn.ReLU(inplace=True)

    def forward(self, q_raw):
        """
        q_raw: (N, in_dim)
        return: (N, out_dim)
        """
        q = self.proj(q_raw)
        q = self.norm(q)
        q = self.act(q)
        return q
