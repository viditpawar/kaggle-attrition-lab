"""Class-conditional likelihoods for discrete tabular data."""

from __future__ import annotations

import math
from collections import defaultdict
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F

from attrition.models import Model

# The raw decimal fields keep their split even if a training slice contains only whole values.
_DECIMAL_FIELDS = {
    "salary_hike_pct", "years_at_company", "total_working_years", "years_since_promotion",
    "overtime_hours_per_week", "manager_support_score", "burnout_score", "engagement_score",
    "work_life_balance_score", "last_review_score", "perceived_ai_job_risk",
}
_INCOME_THRESHOLDS = 10 ** np.arange(3, 19, dtype=np.int64)


class _Tokenizer:
    def __init__(self, categorical: list[str]):
        self.categorical = set(categorical)
        self.fields: list[tuple[str, str, list[pd.Index]]] = []

    def _mode(self, name: str, values: pd.Series) -> str:
        if name in self.categorical or not pd.api.types.is_numeric_dtype(values):
            return "exact"
        if name == "monthly_income":
            return "income"
        if name in _DECIMAL_FIELDS:
            return "decimal"
        observed = values.to_numpy(dtype=np.float64, na_value=np.nan)
        observed = observed[np.isfinite(observed)]
        tenths = observed * 10
        if np.allclose(tenths, np.rint(tenths), rtol=0, atol=1e-4) and np.any(
            np.abs(observed - np.rint(observed)) > 1e-5
        ):
            return "decimal"
        return "exact"

    @staticmethod
    def _parts(values: pd.Series, mode: str) -> tuple[pd.Series, ...]:
        if mode == "exact":
            return (values,)
        numbers = values.to_numpy(dtype=np.float64, na_value=np.nan)
        if mode == "decimal":
            numbers = np.where(np.isfinite(numbers), numbers, np.nan)
            whole, digit = np.divmod(np.rint(numbers * 10), 10)
            return pd.Series(whole), pd.Series(digit)

        valid = (numbers >= 0) & (numbers < 2**63) & (numbers == np.floor(numbers))
        income = np.where(valid, numbers, 0).astype(np.int64)
        trailing_digits = np.searchsorted(_INCOME_THRESHOLDS, income, side="right")
        scale = 10 ** trailing_digits
        head = income // scale
        # Keep the income's magnitude in the bucket, along with its first trailing digit.
        tail = 10 * trailing_digits + income % scale // np.maximum(1, scale // 10)
        return pd.Series(np.where(valid, head, np.nan)), pd.Series(np.where(valid, tail, np.nan))

    @property
    def sizes(self) -> list[int]:
        return [len(vocab) + 1 for _, _, vocabs in self.fields for vocab in vocabs]

    def fit_transform(self, frame: pd.DataFrame) -> torch.Tensor:
        self.fields.clear()
        encoded = []
        for name, values in frame.items():
            mode = self._mode(name, values)
            parts = self._parts(values, mode)
            vocabs = [pd.Index(part.dropna().unique()) for part in parts]
            self.fields.append((name, mode, vocabs))
            encoded.extend(vocab.get_indexer(part) + 1 for vocab, part in zip(vocabs, parts, strict=True))
        return torch.from_numpy(np.stack(encoded, axis=1))

    def transform(self, frame: pd.DataFrame) -> torch.Tensor:
        encoded = []
        for name, mode, vocabs in self.fields:
            parts = self._parts(frame[name], mode)
            encoded.extend(vocab.get_indexer(part) + 1 for vocab, part in zip(vocabs, parts, strict=True))
        return torch.from_numpy(np.stack(encoded, axis=1))


class _Block(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.residual_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        qkv = self.qkv(self.attn_norm(x)).view(batch, length, 3, self.heads, width // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind()
        attn = F.scaled_dot_product_attention(
            query, key, value, is_causal=True, dropout_p=self.dropout if self.training else 0.0,
        )
        x = x + self.residual_dropout(self.out(attn.transpose(1, 2).reshape(batch, length, width)))
        return x + self.residual_dropout(self.ffn(self.ffn_norm(x)))


class _FieldHead(nn.Module):
    """Project a group of similarly sized fields and mask each field's padding."""

    def __init__(self, width: int, fields: list[int], sizes: list[int]):
        super().__init__()
        self.register_buffer("fields", torch.tensor(fields))
        classes = [sizes[field] for field in fields]
        padded = math.ceil(max(classes) / 8) * 8
        self.register_buffer("valid", torch.arange(padded) < torch.tensor(classes).unsqueeze(1))
        self.weight = nn.Parameter(torch.empty(len(fields), width, padded))
        nn.init.normal_(self.weight, std=width ** -0.5)

    def forward(self, hidden: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        hidden = hidden.index_select(1, self.fields).transpose(0, 1)
        targets = tokens.index_select(1, self.fields).T
        logits = torch.bmm(hidden, self.weight).masked_fill(~self.valid[:, None, :], -torch.inf)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1), reduction="none")
        return loss.view_as(targets).sum(dim=0)


class _Transformer(nn.Module):
    def __init__(self, sizes: list[int], width: int, layers: int, heads: int, dropout: float):
        super().__init__()
        self.n_fields = len(sizes)
        self.register_buffer("offsets", torch.tensor(np.cumsum([2, *sizes[:-1]])))
        self.values = nn.Embedding(2 + sum(sizes), width)
        self.fields = nn.Embedding(self.n_fields + 1, width)
        self.next_fields = nn.Embedding(self.n_fields, width)
        self.blocks = nn.Sequential(*(_Block(width, heads, dropout) for _ in range(layers)))
        self.norm = nn.LayerNorm(width)
        groups = defaultdict(list)
        for field, size in enumerate(sizes):
            groups[(size - 1).bit_length()].append(field)
        self.heads = nn.ModuleList(_FieldHead(width, fields, sizes) for fields in groups.values())

    def forward(self, tokens: torch.Tensor, labels: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
        # Input at step i is the previous value and its field, with the identity of field i.
        values = (tokens + self.offsets).gather(1, order)
        values = torch.cat((labels[:, None], values[:, :-1]), dim=1)
        prefix_field = order.new_full((len(order), 1), self.n_fields)
        fields = torch.cat((prefix_field, order[:, :-1]), dim=1)
        hidden = self.values(values) + self.fields(fields) + self.next_fields(order)
        if torch.is_autocast_enabled(hidden.device.type):
            hidden = hidden.to(torch.get_autocast_dtype(hidden.device.type))
        hidden = self.norm(self.blocks(hidden))

        # Move each prediction back to its field's slot before the masked value projection.
        hidden = torch.empty_like(hidden).scatter(1, order.unsqueeze(-1).expand_as(hidden), hidden)
        return -sum(head(hidden, tokens) for head in self.heads)


class GenTF(Model):
    def fit(self, X_tr, y_tr, X_va, y_va, base_tr=None, base_va=None) -> dict:
        if base_tr is not None or base_va is not None:
            raise ValueError("gentf does not take base margins")

        self.batch_size = self.params.get("batch_size", 1024)
        n_epochs = self.params.get("n_epochs", 10)
        n_orders = self.params.get("n_orders", 8)
        lr = self.params.get("lr", 0.001)
        width = self.params.get("d_model", 128)
        layers = self.params.get("n_layers", 3)
        heads = self.params.get("n_heads", 4)
        dropout = self.params.get("dropout", 0.05)
        if min(self.batch_size, n_epochs, n_orders, width, layers, heads) <= 0 or width % heads:
            raise ValueError("gentf requires positive sizes and d_model divisible by n_heads")

        self._device = torch.device("cuda" if self.device == "gpu" else self.device)
        use_cuda = self._device.type == "cuda"
        self._amp_dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16
        targets = np.asarray(y_tr)
        positives = int(np.count_nonzero(targets == 1))
        negatives = int(np.count_nonzero(targets == 0))
        if not positives or not negatives or positives + negatives != len(targets):
            raise ValueError("gentf requires both binary classes (0 and 1) in training")
        self._log_prior = math.log(positives / negatives)
        labels = torch.from_numpy(targets.astype(np.int64))
        self.tokenizer = _Tokenizer(self.categorical)
        tokens = self.tokenizer.fit_transform(X_tr)

        torch.manual_seed(self.seed)
        shuffle_rng = torch.Generator().manual_seed(self.seed)
        train_order_rng = torch.Generator(device=self._device).manual_seed(self.seed)
        score_rng = torch.Generator().manual_seed(self.seed + 1)
        n_fields = tokens.shape[1]
        self._orders = torch.stack([torch.randperm(n_fields, generator=score_rng) for _ in range(n_orders)])
        self._orders = self._orders.to(self._device)
        self.model = _Transformer(self.tokenizer.sizes, width, layers, heads, dropout).to(self._device)
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=self.params.get("weight_decay", 0.01), fused=use_cuda,
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=lr, epochs=n_epochs, steps_per_epoch=math.ceil(len(tokens) / self.batch_size),
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and self._amp_dtype == torch.float16)
        val_tokens = self.tokenizer.transform(X_va) if X_va is not None and y_va is not None else None
        val_auc = []
        train_time = 0.0
        val_every = int(self.params.get("val_every", 0))  # 0 = validate after the last epoch only
        for epoch in range(n_epochs):
            if use_cuda:
                torch.cuda.synchronize(self._device)
            start = perf_counter()
            self.model.train()
            batches = torch.randperm(len(tokens), generator=shuffle_rng).split(self.batch_size)
            for rows in batches:
                batch = tokens[rows].to(self._device)
                label = labels[rows].to(self._device)
                order = torch.rand(batch.shape, generator=train_order_rng, device=self._device).argsort(dim=1)
                optimizer.zero_grad(set_to_none=True)
                with self._autocast():
                    loss = -self.model(batch, label, order).mean() / n_fields
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
            if use_cuda:
                torch.cuda.synchronize(self._device)
            train_time += perf_counter() - start
            last = epoch == n_epochs - 1
            if val_tokens is not None and (last or (val_every and (epoch + 1) % val_every == 0)):
                val_auc.append(float(roc_auc_score(y_va, self._predict_tokens(val_tokens))))
        return {"val_auc": val_auc, "train_time_sec": train_time}

    def _autocast(self):
        return torch.autocast(self._device.type, dtype=self._amp_dtype, enabled=self._device.type == "cuda")

    @torch.inference_mode()
    def _predict_tokens(self, tokens: torch.Tensor) -> np.ndarray:
        self.model.eval()
        predictions = np.empty(len(tokens), dtype=np.float64)
        for start in range(0, len(tokens), self.batch_size):
            batch = tokens[start:start + self.batch_size].to(self._device)
            zeros = torch.zeros(len(batch), dtype=torch.long, device=self._device)
            ones = torch.ones_like(zeros)
            odds = torch.zeros(len(batch), device=self._device)
            with self._autocast():
                for order in self._orders:
                    order = order.expand(len(batch), -1)
                    odds += self.model(batch, ones, order) - self.model(batch, zeros, order)
            logits = odds.to(torch.float64) / len(self._orders) + self._log_prior
            predictions[start:start + len(batch)] = logits.sigmoid().cpu().numpy()
        return predictions

    def predict(self, X, base=None) -> np.ndarray:
        if base is not None:
            raise ValueError("gentf does not take base margins")
        return self._predict_tokens(self.tokenizer.transform(X))
