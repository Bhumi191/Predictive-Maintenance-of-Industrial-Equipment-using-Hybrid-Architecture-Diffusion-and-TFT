"""Encoder-based TFT adaptation for single-target capped RUL regression."""
import torch
from torch import nn


class GatedResidualNetwork(nn.Module):
    """Nonlinear transformation with a learned gate and residual shortcut."""
    def __init__(self, input_size, hidden_size, output_size, dropout):
        super().__init__()
        self.transform = nn.Sequential(nn.Linear(input_size, hidden_size),
                                       nn.ELU(), nn.Linear(hidden_size, output_size),
                                       nn.Dropout(dropout))
        self.gate = nn.Linear(output_size, 2 * output_size)
        self.skip = (nn.Identity() if input_size == output_size
                     else nn.Linear(input_size, output_size))
        self.norm = nn.LayerNorm(output_size)

    def forward(self, x):
        return self.norm(self.skip(x) + nn.functional.glu(self.gate(self.transform(x)), dim=-1))


class VariableSelectionNetwork(nn.Module):
    """Learn per-cycle sensor weights and combine sensor-specific representations."""
    def __init__(self, n_features, hidden_size, dropout):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Linear(1, hidden_size) for _ in range(n_features))
        self.transforms = nn.ModuleList(GatedResidualNetwork(hidden_size, hidden_size,
                                                          hidden_size, dropout)
                                        for _ in range(n_features))
        self.selection = GatedResidualNetwork(n_features * hidden_size, hidden_size,
                                                n_features, dropout)

    def forward(self, x):
        embeddings = [layer(x[..., i:i+1]) for i, layer in enumerate(self.embeddings)]
        weights = torch.softmax(self.selection(torch.cat(embeddings, dim=-1)), dim=-1)
        features = torch.stack([layer(embedding) for layer, embedding in
                                zip(self.transforms, embeddings)], dim=-2)
        selected = (features * weights.unsqueeze(-1)).sum(dim=-2)
        return selected, weights


class GateAddNorm(nn.Module):
    """Gate a learned update before adding the residual and normalising."""
    def __init__(self, hidden_size, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.gate = nn.Linear(hidden_size, 2 * hidden_size)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, update, residual):
        return self.norm(residual + nn.functional.glu(self.gate(self.dropout(update)), dim=-1))


class InterpretableAttention(nn.Module):
    """TFT-style shared value projection with averaged attention heads.

    The final observed time step queries all observed history; no future input is used.
    """
    def __init__(self, hidden_size, heads, dropout):
        super().__init__()
        if hidden_size % heads:
            raise ValueError('hidden_size must be divisible by heads')
        self.heads = heads
        self.head_size = hidden_size // heads
        self.query = nn.Linear(hidden_size, hidden_size, bias=False)
        self.key = nn.Linear(hidden_size, hidden_size, bias=False)
        self.value = nn.Linear(hidden_size, self.head_size, bias=False)
        self.output = nn.Linear(self.head_size, hidden_size, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch, length, _ = x.shape
        q = self.query(x[:, -1:]).reshape(batch, 1, self.heads, self.head_size).transpose(1, 2)
        k = self.key(x).reshape(batch, length, self.heads, self.head_size).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / (self.head_size ** 0.5)
        weights = torch.softmax(scores, dim=-1).squeeze(2)
        # Shared values make averaging head weights equivalent to averaging head outputs.
        mean_weights = weights.mean(dim=1)
        context = torch.bmm(self.dropout(mean_weights).unsqueeze(1), self.value(x)).squeeze(1)
        return self.output(context), mean_weights


class TFTRegressor(nn.Module):
    """Historical sensor windows -> one predicted RUL value (0–125 cycles)."""
    def __init__(self, window_length, n_features=14, hidden_size=32, heads=4,
                 dropout=0.1, rul_cap=125.0):
        super().__init__()
        if window_length not in (15, 30):
            raise ValueError('Expected 15 or 30 cycles')
        self.window_length = window_length
        self.n_features = n_features
        self.rul_cap = float(rul_cap)
        self.vsn = VariableSelectionNetwork(n_features, hidden_size, dropout)
        self.encoder = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.local_gate = GateAddNorm(hidden_size, dropout)
        self.enrichment = GatedResidualNetwork(hidden_size, hidden_size, hidden_size, dropout)
        self.attention = InterpretableAttention(hidden_size, heads, dropout)
        self.attention_gate = GateAddNorm(hidden_size, dropout)
        self.feed_forward = GatedResidualNetwork(hidden_size, hidden_size, hidden_size, dropout)
        self.final_gate = GateAddNorm(hidden_size, dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x, return_explanation=False):
        if x.ndim != 3 or x.shape[1:] != (self.window_length, self.n_features):
            raise ValueError(f'Expected [batch, {self.window_length}, {self.n_features}]')
        selected, sensor_weights = self.vsn(x)
        encoded, _ = self.encoder(selected)
        local = self.local_gate(encoded, selected)
        enriched = self.enrichment(local)
        attended, time_weights = self.attention(enriched)
        temporal = self.attention_gate(attended, enriched[:, -1])
        fused = self.final_gate(self.feed_forward(temporal), local[:, -1])
        rul = torch.sigmoid(self.head(fused).squeeze(-1)) * self.rul_cap
        if return_explanation:
            return rul, {'sensor_weights': sensor_weights, 'temporal_attention': time_weights}
        return rul


def main():
    # Random tensors test shapes only; these are not experimental results.
    for length in (15, 30):
        model = TFTRegressor(length).eval()
        with torch.no_grad():
            y, details = model(torch.zeros(4, length, 14), return_explanation=True)
        assert y.shape == (4,)
        assert details['sensor_weights'].shape == (4, length, 14)
        assert details['temporal_attention'].shape == (4, length)
        assert torch.allclose(details['sensor_weights'].sum(-1), torch.ones(4, length))
        assert torch.allclose(details['temporal_attention'].sum(-1), torch.ones(4))
        print(f'{length}-cycle TFT | input=(4, {length}, 14) | RUL={tuple(y.shape)} | shape test PASSED')


if __name__ == '__main__':
    main()
