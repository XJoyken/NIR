import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class AdditiveAttention(nn.Module):
    """
    Bahdanau-style Additive Self-Attention over sequence hidden states.
    Computes attention weights across non-padded tokens and returns
    the weighted context vector along with token-level attention weights.
    """
    def __init__(self, hidden_dim: int, attn_dim: int = 64):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, attn_dim)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(
        self,
        lstm_outputs: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # lstm_outputs: [Batch, SeqLen, HiddenDim]
        # mask: [Batch, SeqLen] (True/1 for real tokens, False/0 for PAD)
        scores = self.v(torch.tanh(self.proj(lstm_outputs))).squeeze(-1)  # [Batch, SeqLen]
        if mask is not None:
            bool_mask = mask.bool()
            # Ensure at least one valid token per row to prevent NaN in softmax
            all_masked = ~bool_mask.any(dim=-1, keepdim=True)
            if all_masked.any():
                bool_mask = bool_mask.clone()
                bool_mask[:, 0] = bool_mask[:, 0] | all_masked.squeeze(-1)
            scores = scores.masked_fill(~bool_mask, -1e9)
        weights = F.softmax(scores, dim=-1)  # [Batch, SeqLen]
        context = torch.bmm(weights.unsqueeze(1), lstm_outputs).squeeze(1)  # [Batch, HiddenDim]
        return context, weights


# Alias for convenience
Attention = AdditiveAttention


class FocalLoss(nn.Module):
    """
    Multi-class Focal Loss with optional class weights.
    L_Focal = - w_c * (1 - p_t)^gamma * log(p_t)
    """
    def __init__(
        self,
        weight: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.register_buffer("weight", weight if weight is not None else None)
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        targets_unsqueezed = targets.unsqueeze(-1)
        log_pt = log_probs.gather(dim=-1, index=targets_unsqueezed).squeeze(-1)
        pt = probs.gather(dim=-1, index=targets_unsqueezed).squeeze(-1)

        focal_term = (1.0 - pt).pow(self.gamma)
        loss = -focal_term * log_pt

        if self.weight is not None:
            w = self.weight[targets]
            loss = loss * w

        if self.reduction == "mean":
            if self.weight is not None:
                return loss.sum() / self.weight[targets].sum().clamp(min=1e-8)
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class MultiHeadTextModel(nn.Module):
    """
    Multi-head text classification model supporting both Intent (e.g. 8 classes)
    and Sentiment (e.g. 3 classes) predictions simultaneously.

    Supports:
      - Legacy Bi-LSTM (`encoder='lstm'`, `use_attention=False`) -> exact v1/v2 compatibility
      - Bi-LSTM + Additive Attention (`encoder='lstm'`, `use_attention=True` or `encoder='lstm_attn'`)
      - 1D CNN (`encoder='cnn'`)
    """
    def __init__(
        self,
        vocab_size: int,
        n_intent: int,
        n_sent: int,
        emb_dim: int = 300,
        hidden: int = 128,
        encoder: str = "lstm",
        pad_idx: int = 0,
        pretrained: Optional[torch.Tensor] = None,
        dropout: float = 0.3,
        use_attention: bool = False,
        attn_dim: int = 64,
    ):
        super().__init__()
        if encoder in ("lstm_attn", "bilstm_attn"):
            encoder = "lstm"
            use_attention = True

        self.encoder_type = encoder
        self.use_attention = bool(use_attention and encoder == "lstm")
        self.pad_idx = pad_idx
        self.emb_dim = emb_dim
        self.hidden = hidden
        self.last_attn_weights: Optional[torch.Tensor] = None

        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        if pretrained is not None:
            self.embedding.weight.data.copy_(pretrained)

        if encoder == "lstm":
            self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
            feat_dim = hidden * 2
            if self.use_attention:
                self.attention = AdditiveAttention(feat_dim, attn_dim=attn_dim)
        else:
            self.convs = nn.ModuleList([nn.Conv1d(emb_dim, 64, k) for k in (2, 3, 4)])
            feat_dim = 64 * 3

        self.dropout = nn.Dropout(dropout)
        self.intent_head = nn.Linear(feat_dim, n_intent)
        self.sent_head = nn.Linear(feat_dim, n_sent)

    def encode(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        e = self.dropout(self.embedding(x))
        if self.encoder_type == "lstm":
            max_len = x.size(1)
            safe_lengths = lengths.cpu().clamp(min=1, max=max_len)
            packed = pack_padded_sequence(e, safe_lengths, batch_first=True, enforce_sorted=False)
            if self.use_attention:
                packed_out, _ = self.lstm(packed)
                lstm_outputs, _ = pad_packed_sequence(
                    packed_out, batch_first=True, total_length=max_len
                )
                # Build boolean mask of valid tokens: [Batch, SeqLen]
                len_mask = torch.arange(max_len, device=x.device).unsqueeze(0) < safe_lengths.to(x.device).unsqueeze(1)
                non_pad_mask = (x != self.pad_idx) & len_mask
                row_empty = ~non_pad_mask.any(dim=-1, keepdim=True)
                if row_empty.any():
                    non_pad_mask = torch.where(row_empty, len_mask, non_pad_mask)
                context, attn_weights = self.attention(lstm_outputs, non_pad_mask)
                self.last_attn_weights = attn_weights
                masked_outputs = lstm_outputs.masked_fill(~non_pad_mask.unsqueeze(-1), -1e9)
                max_pooled = masked_outputs.max(dim=1).values
                return 0.5 * (context + max_pooled)

            else:
                _, (h_n, _) = self.lstm(packed)
                return torch.cat([h_n[-2], h_n[-1]], dim=1)
        e = e.transpose(1, 2)
        feats = [F.relu(c(e)).max(dim=2).values for c in self.convs]
        return torch.cat(feats, dim=1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.dropout(self.encode(x, lengths))
        return self.intent_head(h), self.sent_head(h)


