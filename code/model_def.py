import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence

class MultiHeadTextModel(nn.Module):
    """
    Multi-head text classification model supporting both Intent (e.g. 8 classes)
    and Sentiment (e.g. 3 classes) predictions simultaneously.
    """
    def __init__(self, vocab_size, n_intent, n_sent, emb_dim=300, hidden=128,
                 encoder="lstm", pad_idx=0, pretrained=None, dropout=0.3):
        super().__init__()
        self.encoder_type = encoder
        self.emb_dim = emb_dim
        self.hidden = hidden
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        if pretrained is not None:
            self.embedding.weight.data.copy_(pretrained)

        if encoder == "lstm":
            self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
            feat_dim = hidden * 2
        else:
            self.convs = nn.ModuleList([nn.Conv1d(emb_dim, 64, k) for k in (2, 3, 4)])
            feat_dim = 64 * 3

        self.dropout = nn.Dropout(dropout)
        self.intent_head = nn.Linear(feat_dim, n_intent)
        self.sent_head = nn.Linear(feat_dim, n_sent)

    def encode(self, x, lengths):
        e = self.dropout(self.embedding(x))
        if self.encoder_type == "lstm":
            packed = pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
            _, (h_n, _) = self.lstm(packed)
            return torch.cat([h_n[-2], h_n[-1]], dim=1)
        e = e.transpose(1, 2)
        feats = [F.relu(c(e)).max(dim=2).values for c in self.convs]
        return torch.cat(feats, dim=1)

    def forward(self, x, lengths):
        h = self.dropout(self.encode(x, lengths))
        return self.intent_head(h), self.sent_head(h)

