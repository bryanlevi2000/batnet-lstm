import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class PulseLSTM(nn.Module):
    """LSTM with attention pooling and one linear head. Takes raw inputs and z-scores them.

    feature_mean and feature_std hold one value per input feature (config.FEATURE_COLUMNS).
    metric_mean and metric_std hold one value per head metric (config.HEAD_METRICS). The raw
    metrics are z-scored and appended to the pooled vector, so the head sees
    hidden_size + len(metric_mean) inputs. With no metrics the head sees hidden_size inputs.
    """

    def __init__(self, input_size, hidden_size, num_layers, n_classes, dropout, attention_dropout,
                 feature_mean, feature_std, metric_mean=(), metric_std=()):
        super().__init__()

        # Not persistent: the values live in model_args, so the state dict keys stay unchanged.
        self.register_buffer("feature_mean", torch.tensor(feature_mean, dtype=torch.float32), persistent=False)
        self.register_buffer("feature_std", torch.tensor(feature_std, dtype=torch.float32), persistent=False)
        self.register_buffer("metric_mean", torch.tensor(metric_mean, dtype=torch.float32), persistent=False)
        self.register_buffer("metric_std", torch.tensor(metric_std, dtype=torch.float32), persistent=False)

        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.attention = nn.Linear(hidden_size, 1)
        self.attention_dropout = nn.Dropout(attention_dropout)

        # One linear head with a logit per class. The loss and inference apply a softmax over the classes.
        self.heads = nn.Linear(hidden_size + len(metric_mean), n_classes)

    def forward(self, x, lengths, metrics, return_steps=False):
        """x: raw padded batch (B, T, F). lengths: int64 CPU tensor (B,). metrics: raw values (B, M)."""

        steps = x.size(1)

        # Padding becomes nonzero here, but packing skips it.
        x = (x - self.feature_mean) / self.feature_std

        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(packed)
        h, _ = pad_packed_sequence(h, batch_first=True, total_length=steps)
        h = self.dropout(self.norm(h))

        mask = torch.arange(steps, device=x.device)[None, :] < lengths.to(x.device)[:, None]
        scores = self.attention(h).squeeze(-1).masked_fill(~mask, float("-inf"))
        weights = self.attention_dropout(torch.softmax(scores, dim=1))

        metrics = ((metrics.to(h.device) - self.metric_mean) / self.metric_std).to(h.dtype)
        pooled = (weights.unsqueeze(-1) * h).sum(dim=1)
        pooled_logits = self.heads(torch.cat([pooled, metrics], dim=1))

        if return_steps:
            # The pulse metrics are repeated at every time step.
            step_input = torch.cat([h, metrics[:, None, :].expand(-1, steps, -1)], dim=2)
            return pooled_logits, self.heads(step_input)

        return pooled_logits
