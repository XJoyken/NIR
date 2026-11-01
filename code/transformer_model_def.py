import os
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HF_CACHE = PROJECT_ROOT / ".hf_cache" / "hub"


def get_hf_cache_dir() -> str:
    """Returns the project-local Hugging Face cache directory."""
    DEFAULT_HF_CACHE.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".hf_cache"))
    return str(DEFAULT_HF_CACHE)


class MultiHeadTransformer(nn.Module):
    """
    Compact Transformer-based multi-head classifier for Intent and Sentiment.
    Supports RuBERT-tiny2 (RU) and all-MiniLM-L6-v2 (EN) backbones,
    and can be initialized either from pretrained weights or from a saved config dict
    for fast offline loading with load_state_dict().
    """
    def __init__(
        self,
        model_name: str = "cointegrated/rubert-tiny2",
        n_intent: int = 8,
        n_sent: int = 3,
        dropout: float = 0.2,
        pooling: str = "cls",
        hf_config: Optional[Dict[str, Any]] = None,
        from_pretrained: bool = True,
        cache_dir: Optional[str] = None,
    ):
        super().__init__()
        self.model_name = model_name
        self.pooling = pooling

        if cache_dir is None:
            cache_dir = get_hf_cache_dir()

        if hf_config is not None and not from_pretrained:
            cfg_copy = dict(hf_config)
            model_type = cfg_copy.pop("model_type", "bert")
            config = AutoConfig.for_model(model_type, **cfg_copy)
            self.encoder = AutoModel.from_config(config)
        else:

            try:
                self.encoder = AutoModel.from_pretrained(
                    model_name, cache_dir=cache_dir, local_files_only=True
                )
            except Exception:
                self.encoder = AutoModel.from_pretrained(
                    model_name, cache_dir=cache_dir
                )

        hidden_size = self.encoder.config.hidden_size
        self.pad_token_id = getattr(self.encoder.config, "pad_token_id", 0) or 0

        self.dropout = nn.Dropout(dropout)
        self.intent_head = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_intent),
        )
        self.sent_head = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_sent),
        )

    def pool(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.pooling == "mean":
            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
            sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)
            return sum_embeddings / sum_mask
        # Default: [CLS] token representation
        return last_hidden_state[:, 0, :]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        max_pos = int(getattr(self.encoder.config, "max_position_embeddings", 512) or 512)
        if input_ids.dim() == 2 and input_ids.size(1) > max_pos:
            input_ids = input_ids[:, :max_pos]
            if attention_mask is not None and attention_mask.dim() == 2:
                attention_mask = attention_mask[:, :max_pos]

        if attention_mask is None:
            attention_mask = (input_ids != self.pad_token_id).long()
        elif attention_mask.dim() == 1 and input_ids.dim() == 2:
            # Compatibility when called as model(x, lengths)
            max_len = input_ids.size(1)
            attention_mask = (
                torch.arange(max_len, device=input_ids.device).unsqueeze(0)
                < attention_mask.to(input_ids.device).unsqueeze(1)
            ).long()
        else:
            attention_mask = attention_mask.to(input_ids.device).long()

        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        rep = self.pool(outputs.last_hidden_state, attention_mask)
        h = self.dropout(rep)
        return self.intent_head(h), self.sent_head(h)


# Alias matching plan documentation
MultiHeadTransformerModel = MultiHeadTransformer

