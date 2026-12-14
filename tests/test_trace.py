import json
import sys

import pytest
import torch
from torch import nn

from waybe_gradtrace import GradTracer, stats
from waybe_gradtrace.cli import main
from waybe_gradtrace.reports import summary


def test_stats():
    s = stats(torch.tensor([-1.0, 0.0, 1.0]))
    assert s["l2"] == pytest.approx(2**0.5)
    assert s["zero"] == pytest.approx(1 / 3)
    assert s["mean"] == 0 and s["std"] == pytest.approx((2 / 3) ** 0.5)
    assert s["abs_mean"] == pytest.approx(2 / 3)
    assert s["min"] == -1 and s["max"] == 1


def test_hook():
    m = nn.Sequential(nn.ReLU(), nn.Identity())
    with GradTracer(m, layers=("0",), repeat=2, sample_every=2) as t:
        for i in range(3):
            t.begin(i)
            m(-torch.ones(4))
            if i < 2:
                assert not summary(t.rows)["events"]
    assert len(t.rows) == 3 and t.rows[0]["zero"] == 1
    assert t.rows[-1]["message"] == "persistently silent ReLU"
    assert not m[0]._forward_hooks


def test_missing():
    m = nn.Linear(2, 1)
    m.bias.requires_grad_(False)
    t = GradTracer(m)
    t.record_gradients(0)
    assert [r["frozen"] for r in t.rows[:-1]] == [False, True]
    assert t.rows[-1]["l2"] is None


def test_accumulate_and_drift():
    m = nn.Linear(2, 1, bias=False)
    nn.init.ones_(m.weight)
    opt = torch.optim.SGD(m.parameters(), lr=0.5)
    with GradTracer(m) as t:
        for i in range(2):
            t.begin(0, i)
            m(torch.tensor([[1.0, 2.0]])).sum().backward()
        t.record_gradients()
        assert t.rows[-1]["l2"] == pytest.approx(20**0.5)
        t.before_step()
        opt.step()
        t.after_step()
        assert t.rows[-1]["update"] == pytest.approx(5**0.5)
        assert t.rows[-1]["relative"] == pytest.approx(2.5**0.5)
        assert not t.before


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_invalid(value):
    m = nn.Linear(1, 1)
    events = []
    with GradTracer(m, callback=events.append) as t:
        y = m(torch.tensor([[value]])).sum()
        y.backward()
        t.record_gradients(loss=y)
        with torch.no_grad():
            m.weight.fill_(value)
        t.after_step()
    assert {r["message"] for r in events} >= {
        "non-finite loss",
        "non-finite gradient",
        "non-finite activation",
        "non-finite parameter",
    }
    json.dumps(t.rows, allow_nan=False)
    with pytest.raises(FloatingPointError), GradTracer(m, stop=True):
        m(torch.ones(1, 1))
    assert not m._forward_hooks


def test_repeated():
    m = nn.Linear(1, 1)
    m.weight.grad = torch.zeros_like(m.weight)
    t = GradTracer(m, repeat=2)
    for i in range(2):
        t.record_gradients(i)
    assert "repeated zero gradient" in summary(t.rows)["events"]


def test_cli(tmp_path, monkeypatch, capsys):
    with GradTracer(nn.Linear(1, 1)) as t:
        t.model(torch.ones(1, 1)).sum().backward()
        t.record_gradients()
    src = str(tmp_path / "a.json")
    t.export(src)
    for cmd in ("inspect", "summarize", "compare"):
        monkeypatch.setattr(
            sys, "argv", ["gradtrace", cmd, src] + ([src] if cmd == "compare" else [])
        )
        main()
        assert json.loads(capsys.readouterr().out)
    for ext in ("md", "png", "csv"):
        path = tmp_path / f"a.{ext}"
        monkeypatch.setattr(sys, "argv", ["gradtrace", "report", src, str(path)])
        main()
        assert path.stat().st_size


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("cnn", [True, False])
def test_training(device, cnn):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    import runpy
    from pathlib import Path

    train = runpy.run_path(str(Path(__file__).parents[1] / "examples/basic.py"))[
        "train"
    ]
    t = train(cnn, device, device == "cuda")
    stages = {r["stage"] for r in t.rows if r["kind"] == "gradient"}
    assert "unscaled/post_clip" in stages
    assert ("scaled/pre_clip" in stages) == (device == "cuda")
