"""Multitask LSTM for joint TOC and DOC prediction, and its training loss."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultitaskLSTM(nn.Module):
    """Shared stacked LSTM followed by two task-specific fully connected heads (TOC, DOC).

    Each input sequence (batch, window, n_features) is mapped to the TOC and DOC values of its
    final day. Layer names are kept identical to those of the released checkpoints.
    """

    def __init__(self, input_size, lstm_neurons=128, fc_neurons=64, num_lstm_layers=2, dropout=0.2):
        super().__init__()
        self.lstm_neurons = lstm_neurons
        self.num_lstm_layers = num_lstm_layers
        self.lstm = nn.LSTM(input_size, lstm_neurons, num_lstm_layers, batch_first=True)
        self.dropout_layer = nn.Dropout(dropout)
        self.fc_x1 = nn.Linear(lstm_neurons, fc_neurons)   # TOC head
        self.out_x1 = nn.Linear(fc_neurons, 1)
        self.fc_x2 = nn.Linear(lstm_neurons, fc_neurons)   # DOC head
        self.out_x2 = nn.Linear(fc_neurons, 1)

    def forward(self, x):
        h0 = torch.zeros(self.num_lstm_layers, x.size(0), self.lstm_neurons, device=x.device)
        c0 = torch.zeros_like(h0)
        x, _ = self.lstm(x, (h0, c0))
        x = self.dropout_layer(x[:, -1, :])
        toc = self.out_x1(F.relu(self.fc_x1(x)))
        doc = self.out_x2(F.relu(self.fc_x2(x)))
        return toc, doc


def masked_rmse(pred, target):
    """RMSE over samples with an available target (missing targets are NaN)."""
    ok = ~torch.isnan(target) & ~torch.isnan(pred)
    if ok.sum() == 0:
        return torch.zeros((), device=pred.device, requires_grad=True)
    return torch.sqrt(F.mse_loss(pred[ok], target[ok]))


def multitask_loss(pred_toc, pred_doc, obs_toc, obs_doc, penalty_weight=1.0):
    """Masked RMSE of TOC and DOC plus a consistency penalty on predicted DOC exceeding TOC.

    All quantities are on the standardized log10(x + 1) scale shared by TOC and DOC, so the penalty
    is zero whenever predicted DOC does not exceed predicted TOC; the largest violation in the batch
    is penalized.
    """
    pred_toc, pred_doc = pred_toc.squeeze(1), pred_doc.squeeze(1)
    penalty = torch.clamp(pred_doc - pred_toc, min=0).max()
    return masked_rmse(pred_toc, obs_toc) + masked_rmse(pred_doc, obs_doc) + penalty_weight * penalty


def build_model(cfg, n_features):
    return MultitaskLSTM(input_size=n_features, **cfg.MODEL)
