import pytest
import torch
from torch import nn

from waybe_gradtrace import GradTracer
from waybe_gradtrace.cli import benchmark
from waybe_gradtrace.reports import summary


def test_cpu_benchmark():
    results = benchmark(steps=2)
    assert len(results) == 4
    assert results[0]["json_bytes"] == 0
    assert results[1]["json_bytes"] > results[2]["json_bytes"] > 0


def test_scaled_thresholds():
    m = nn.Sequential(nn.Linear(1, 1), nn.Linear(1, 1))
    m[0].weight.grad = torch.full_like(m[0].weight, 10000.0)
    m[1].weight.grad = torch.ones_like(m[1].weight)
    t = GradTracer(m)
    t.record_gradients(scaled=True)
    assert not summary(t.rows)["events"]
    t.record_gradients()
    assert summary(t.rows)["events"] == {
        "possible exploding gradient": 1,
        "gradient imbalance": 1,
    }


def test_channel():
    with GradTracer(nn.ReLU()) as t:
        for i in range(3):
            t.begin(i)
            t.model(torch.tensor([[0.0, 1.0]]))
    assert "repeatedly silent ReLU channels" in summary(t.rows)["events"]


def test_manual():
    m = nn.Linear(2, 1)
    t = GradTracer(m).start().start()
    assert len(m._forward_hooks) == 1
    t.before_step()
    with pytest.raises(RuntimeError):
        t.before_step()
    t.close()
    assert not t.before and not m._forward_hooks
    with pytest.raises(ValueError):
        GradTracer(m, sample_every=0)
    with pytest.raises(ValueError):
        t.export("bad.pkl")
