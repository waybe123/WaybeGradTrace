"""Controlled synthetic stress tests, deliberately unsafe for real training."""

import json

import torch
from torch import nn

from waybe_gradtrace import GradTracer
from waybe_gradtrace.reports import summary

torch.manual_seed(7)
results = {}
for case in ("sigmoid", "large_init", "large_lr", "frozen", "nan_loss"):
    model = nn.Sequential(
        *[
            m
            for _ in range(12 if case == "sigmoid" else 2)
            for m in (
                nn.Linear(8, 8),
                nn.Sigmoid() if case == "sigmoid" else nn.Identity(),
            )
        ]
    )
    if case == "large_init":
        for p in model.parameters():
            nn.init.constant_(p, 10)
    if case == "frozen":
        model[0].requires_grad_(False)
    opt = torch.optim.SGD(model.parameters(), lr=1000 if case == "large_lr" else 0.01)
    with GradTracer(model) as t:
        for i in range(3):
            t.begin(i)
            opt.zero_grad()
            loss = model(torch.ones(4, 8)).square().mean()
            if case == "nan_loss":
                loss = loss * float("nan")
            loss.backward()
            t.record_gradients(loss=loss)
            opt.step()
            t.after_step()
    results[case] = dict(
        events=summary(t.rows)["events"],
        missing=sum(r["kind"] == "missing" for r in t.rows),
    )
print(json.dumps(results, indent=2))
