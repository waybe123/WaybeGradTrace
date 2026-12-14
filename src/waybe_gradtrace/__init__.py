"""Explicit optimizer boundaries and detached forward observations."""

from __future__ import annotations

import fnmatch
import logging
import math
from collections import Counter
from collections.abc import Callable

import torch
from torch import nn

from .reports import export

log = logging.getLogger(__name__)


def stats(x: torch.Tensor) -> dict:
    x = x.detach().float().reshape(-1)
    valid = x[torch.isfinite(x)]
    out = dict(
        count=x.numel(),
        nan=int(x.isnan().sum()),
        inf=int(x.isinf().sum()),
        zero=float((x == 0).float().mean()) if x.numel() else None,
    )
    for key in ("nan", "inf"):
        out[key + "_ratio"] = out[key] / max(1, x.numel())
    out.update(mean=None, std=None, min=None, max=None, abs_mean=None, l2=None)
    if valid.numel():
        std, avg = torch.std_mean(valid, correction=0)
        out.update(
            mean=float(avg),
            std=float(std),
            min=float(valid.min()),
            max=float(valid.max()),
            abs_mean=float(valid.abs().mean()),
        )
        if valid.numel() == x.numel():
            out["l2"] = float(torch.linalg.vector_norm(valid.double()))
    return {
        k: None if isinstance(v, float) and not math.isfinite(v) else v
        for k, v in out.items()
    }


class GradTracer:
    def __init__(
        self,
        model: nn.Module,
        *,
        sample_every: int = 1,
        layers: tuple[str, ...] = ("*",),
        low: float = 1e-7,
        high: float = 100,
        imbalance: float = 1000,
        repeat: int = 3,
        callback: Callable | None = None,
        warnings: bool = False,
        stop: bool = False,
        drift: bool = True,
    ):
        if sample_every < 1 or repeat < 2 or not 0 <= low < high:
            raise ValueError("invalid sampling or threshold")
        self.model = model
        self.every, self.layers = sample_every, layers
        self.low, self.high, self.imbalance, self.repeat = low, high, imbalance, repeat
        self.callback, self.warnings, self.stop, self.drift = (
            callback,
            warnings,
            stop,
            drift,
        )
        self.rows = []
        self.handles = []
        self.before = {}
        self.streak = Counter()
        self.silent = {}
        self.step = self.micro = 0

    def _modules(self):
        for name, m in self.model.named_modules():
            name = name or "<root>"
            if any(fnmatch.fnmatchcase(name, p) for p in self.layers):
                yield name, m

    def _params(self):
        seen = set()
        for name, m in self._modules():
            for key, p in m.named_parameters(recurse=False):
                if id(p) not in seen:
                    seen.add(id(p))
                    yield name, key, p

    def begin(self, step: int, microbatch: int = 0) -> None:
        self.step, self.micro = step, microbatch

    def _record(self, kind, layer, **data):
        row = dict(
            step=self.step, microbatch=self.micro, kind=kind, layer=layer, **data
        )
        self.rows.append(row)
        if kind == "event":
            if self.warnings:
                log.warning("%s at %s step %s", data["message"], layer, self.step)
            if self.callback:
                self.callback(row.copy())
            if self.stop and data["message"].startswith("non-finite"):
                raise FloatingPointError(data["message"])

    def _event(self, name, msg, stage=""):
        self._record("event", name, message=msg, stage=stage)

    def _observe(self, name, module, out):
        if self.step % self.every or not torch.is_tensor(out):
            return
        s = stats(out)
        self._record("activation", name, **s)
        if s["nan"] or s["inf"]:
            self._event(name, "non-finite activation")
        if isinstance(module, nn.ReLU):
            if out.ndim >= 2 and out.numel():
                dims = tuple(i for i in range(out.ndim) if i != 1)
                quiet = (out.detach() == 0).all(dim=dims).tolist()
                prev = self.silent.get(name, [])
                if len(prev) != len(quiet):
                    prev = [0] * len(quiet)
                runs = self.silent[name] = [
                    n + 1 if flag else 0 for n, flag in zip(prev, quiet)
                ]
                if self.repeat in runs and not all(quiet):
                    self._event(name, "repeatedly silent ReLU channels", "forward")
            self._repeat(name, "persistently silent ReLU", s["zero"] == 1, "forward")

    def _repeat(self, name, msg, flag, stage):
        key = (name, msg, stage)
        self.streak[key] = self.streak[key] + 1 if flag else 0
        if self.streak[key] == self.repeat:
            self._event(name, msg, stage)

    def start(self) -> GradTracer:
        if not self.handles:
            try:
                for name, m in self._modules():
                    self.handles.append(
                        m.register_forward_hook(
                            lambda mod, args, out, n=name: self._observe(n, mod, out)
                        )
                    )
            except Exception:
                self.close()
                raise
        return self

    __enter__ = start

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.before.clear()

    def __exit__(self, *args):
        self.close()

    @torch.no_grad()
    def record_gradients(
        self,
        step: int | None = None,
        *,
        loss: torch.Tensor | None = None,
        stage: str = "pre_clip",
        scaled: bool = False,
    ) -> None:
        if step is not None:
            self.step = step
        if self.step % self.every:
            return
        tag = ("scaled/" if scaled else "unscaled/") + stage
        if loss is not None and not torch.isfinite(loss).all():
            self._event("<global>", "non-finite loss", tag)
        groups = {}
        for n, k, p in self._params():
            if not p.isfinite().all():
                self._event(n, "non-finite parameter", tag)
            if p.grad is None:
                self._record(
                    "missing", n, parameter=k, frozen=not p.requires_grad, stage=tag
                )
                continue
            groups.setdefault(n, []).append(p.grad.detach().reshape(-1))
        norms = []
        for n, grads in groups.items():
            s = stats(torch.cat(grads))
            norm = s["l2"]
            norms.append(norm)
            self._record("gradient", n, stage=tag, **s)
            if norm is None:
                self._event(n, "non-finite gradient", tag)
            elif not scaled:
                if norm < self.low:
                    self._event(n, "possible vanishing gradient", tag)
                if norm > self.high:
                    self._event(n, "possible exploding gradient", tag)
                self._repeat(n, "repeated zero gradient", norm == 0, tag)
        total = math.hypot(*norms) if norms and None not in norms else None
        self._record("global", "<global>", stage=tag, l2=total)
        if not scaled and total and max(norms) > min(norms) * self.imbalance:
            self._event("<global>", "gradient imbalance", tag)

    @torch.no_grad()
    def before_step(self) -> None:
        if self.before:
            raise RuntimeError("pending parameter snapshot")
        if self.drift and self.step % self.every == 0:
            self.before = {
                (n, k): p.detach().clone()
                for n, k, p in self._params()
                if p.requires_grad
            }

    @torch.no_grad()
    def after_step(self) -> None:
        snapshot, self.before = self.before, {}
        if self.step % self.every:
            return
        totals = {}
        for n, k, p in self._params():
            if not p.isfinite().all():
                self._event(n, "non-finite parameter", "after_step")
                totals[n] = None
                continue
            old = snapshot.get((n, k))
            if old is None or totals.get(n, 0) is None:
                continue
            w, u = totals.get(n, (0.0, 0.0))
            totals[n] = (
                math.hypot(w, float(old.double().norm())),
                math.hypot(u, float((p.double() - old.double()).norm())),
            )
        for n, pair in totals.items():
            if pair and all(map(math.isfinite, pair)):
                w, u = pair
                self._record(
                    "drift",
                    n,
                    weight=w,
                    update=u,
                    relative=u / w if w else None,
                    weight_to_update=w / u if u else None,
                )

    def export(self, path: str) -> None:
        export(self.rows, path)
