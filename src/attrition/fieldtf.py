"""Discriminative transformer over randomly ordered tabular field tokens."""

from __future__ import annotations

import math
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

from attrition.gentf import _Block, _Tokenizer
from attrition.models import Model


class _FullAttention(TorchFunctionMode):
    """Switch the shared GenTF block to full attention for this forward pass."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if func is F.scaled_dot_product_attention:
            kwargs = {**kwargs, "is_causal": False}
        return func(*args, **kwargs)


class _FieldTransformer(nn.Module):
    def __init__(self, sizes: list[int], width: int, layers: int, heads: int, dropout: float, causal: bool):
        super().__init__()
        self.register_buffer("offsets", torch.tensor([0, *np.cumsum(sizes[:-1])], dtype=torch.long))
        self.values = nn.Embedding(sum(sizes), width)
        self.fields = nn.Embedding(len(sizes), width)
        self.cls = None if causal else nn.Parameter(torch.zeros(1, 1, width))
        self.blocks = nn.Sequential(*(_Block(width, heads, dropout) for _ in range(layers)))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 1)

    def forward(self, tokens: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
        values = (tokens + self.offsets).gather(1, order)
        hidden = self.values(values) + self.fields(order)
        if self.cls is not None:
            hidden = torch.cat((self.cls.expand(len(tokens), -1, -1), hidden), dim=1)
        if torch.is_autocast_enabled(hidden.device.type):
            hidden = hidden.to(torch.get_autocast_dtype(hidden.device.type))
        if self.cls is None:
            readout = self.blocks(hidden)[:, -1]
        else:
            with _FullAttention():
                readout = self.blocks(hidden)[:, 0]
        return self.head(self.norm(readout)).squeeze(-1)


class FieldTF(Model):
    def fit(self, X_tr, y_tr, X_va, y_va, base_tr=None, base_va=None) -> dict:
        if base_tr is not None or base_va is not None:
            raise ValueError("fieldtf does not take base margins")

        self.batch_size = self.params.get("batch_size", 2048)
        n_epochs = self.params.get("n_epochs", 8)
        n_orders = self.params.get("n_orders", 8)
        width = self.params.get("d_model", 96)
        layers = self.params.get("n_layers", 3)
        heads = self.params.get("n_heads", 4)
        dropout = self.params.get("dropout", 0.1)
        lr = self.params.get("lr", 0.002)
        val_every = self.params.get("val_every", 0)
        if min(self.batch_size, n_epochs, n_orders, width, layers, heads) <= 0 or width % heads:
            raise ValueError("fieldtf requires positive sizes and d_model divisible by n_heads")
        if val_every < 0:
            raise ValueError("fieldtf requires val_every >= 0")

        self._device = torch.device("cuda" if self.device == "gpu" else self.device)
        use_cuda = self._device.type == "cuda"
        if use_cuda and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("fieldtf requires native CUDA bfloat16 support")
        targets = np.asarray(y_tr)
        if targets.shape != (len(X_tr),) or not np.array_equal(np.unique(targets), [0, 1]):
            raise ValueError("fieldtf requires one binary label per row and both classes in training")
        labels = torch.from_numpy(targets.astype(np.float32))
        self.tokenizer = _Tokenizer(self.categorical)
        tokens = self.tokenizer.fit_transform(X_tr)
        val_tokens = self.tokenizer.transform(X_va) if X_va is not None and y_va is not None else None

        torch.manual_seed(self.seed)
        shuffle_rng = torch.Generator().manual_seed(self.seed)
        order_rng = torch.Generator(device=self._device).manual_seed(self.seed)
        score_rng = torch.Generator().manual_seed(self.seed + 1)
        n_fields = tokens.shape[1]
        self._orders = torch.stack([torch.randperm(n_fields, generator=score_rng) for _ in range(n_orders)])
        self._orders = self._orders.to(self._device)
        self.model = _FieldTransformer(
            self.tokenizer.sizes, width, layers, heads, dropout, self.params.get("causal", True),
        ).to(self._device)
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr,
            weight_decay=self.params.get("weight_decay", 0.01), fused=use_cuda,
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=lr, epochs=n_epochs, steps_per_epoch=math.ceil(len(tokens) / self.batch_size),
        )

        val_auc = []
        epoch_times = []
        for epoch in range(1, n_epochs + 1):
            if use_cuda:
                torch.cuda.synchronize(self._device)
            start = perf_counter()
            self.model.train()
            for rows in torch.randperm(len(tokens), generator=shuffle_rng).split(self.batch_size):
                batch = tokens[rows].to(self._device)
                label = labels[rows].to(self._device)
                order = torch.rand(batch.shape, generator=order_rng, device=self._device).argsort(dim=1)
                optimizer.zero_grad(set_to_none=True)
                with self._autocast():
                    loss = F.binary_cross_entropy_with_logits(self.model(batch, order), label)
                loss.backward()
                optimizer.step()
                scheduler.step()
            if use_cuda:
                torch.cuda.synchronize(self._device)
            epoch_times.append(perf_counter() - start)
            if val_tokens is not None and (epoch == n_epochs or (val_every and epoch % val_every == 0)):
                val_auc.append(float(roc_auc_score(y_va, self._predict_tokens(val_tokens))))
        return {"val_auc": val_auc, "train_time_sec": sum(epoch_times), "epoch_time_sec": epoch_times}

    def _autocast(self):
        return torch.autocast(self._device.type, dtype=torch.bfloat16, enabled=self._device.type == "cuda")

    @torch.inference_mode()
    def _predict_tokens(self, tokens: torch.Tensor) -> np.ndarray:
        self.model.eval()
        predictions = np.empty(len(tokens), dtype=np.float64)
        for start, batch in enumerate(tokens.split(self.batch_size)):
            batch = batch.to(self._device)
            logits = torch.zeros(len(batch), device=self._device, dtype=torch.float32)
            with self._autocast():
                for order in self._orders:
                    logits += self.model(batch, order.expand(len(batch), -1))
            probs = (logits.to(torch.float64) / len(self._orders)).sigmoid()
            offset = start * self.batch_size
            predictions[offset:offset + len(batch)] = probs.cpu().numpy()
        return predictions

    def predict(self, X, base=None) -> np.ndarray:
        if base is not None:
            raise ValueError("fieldtf does not take base margins")
        return self._predict_tokens(self.tokenizer.transform(X))
