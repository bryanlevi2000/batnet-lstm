import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class PulseLSTMDuration(nn.Module):
    """PulseLSTM with the normalized pulse duration appended before the classifier heads.

    Duration is (length - 1) * time_interval microseconds, where length is the number of
    time steps of the sample. It is z-scored with duration_mean and duration_std.
    The heads see hidden_size + 1 inputs.
    """

    def __init__(self, input_size, hidden_size, num_layers, n_classes, dropout, attention_dropout,
                 time_interval, duration_mean, duration_std):
        super().__init__()

        self.time_interval = time_interval
        self.duration_mean = duration_mean
        self.duration_std = duration_std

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
        self.heads = nn.Linear(hidden_size + 1, n_classes)

    def forward(self, x, lengths, return_steps=False):
        """x: (B, T, F) padded batch. lengths: int64 CPU tensor (B,)."""

        steps = x.size(1)

        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(packed)
        h, _ = pad_packed_sequence(h, batch_first=True, total_length=steps)
        h = self.dropout(self.norm(h))

        lengths = lengths.to(x.device)
        mask = torch.arange(steps, device=x.device)[None, :] < lengths[:, None]
        scores = self.attention(h).squeeze(-1).masked_fill(~mask, float("-inf"))
        weights = self.attention_dropout(torch.softmax(scores, dim=1))

        duration = ((lengths - 1) * self.time_interval - self.duration_mean) / self.duration_std
        duration = duration.to(h.dtype)[:, None]

        pooled = (weights.unsqueeze(-1) * h).sum(dim=1)
        pooled_logits = self.heads(torch.cat([pooled, duration], dim=1))

        if return_steps:
            # The pulse duration is repeated at every time step.
            step_input = torch.cat([h, duration[:, None, :].expand(-1, steps, -1)], dim=2)
            return pooled_logits, self.heads(step_input)

        return pooled_logits
