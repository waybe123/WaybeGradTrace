import argparse
import json
import time
from pathlib import Path

import psutil
import torch
from torch import nn

from . import GradTracer
from .reports import export, summary


def benchmark(device: str = "cpu", steps: int = 60) -> list:
    torch.set_num_threads(2)
    proc = psutil.Process()
    gpu = device == "cuda"
    results = []
    for mode in ("disabled", "every", "tenth", "selected"):
        torch.manual_seed(42)
        net = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 8)).to(
            device
        )
        opt = torch.optim.SGD(net.parameters(), lr=0.01)
        x = torch.randn(64, 128, device=device)

        def train(t, i):
            if t:
                t.begin(i)
            opt.zero_grad()
            loss = net(x).square().mean()
            loss.backward()
            if t:
                t.record_gradients(loss=loss)
                t.before_step()
            opt.step()
            if t:
                t.after_step()

        for i in range(10):
            train(None, i)
        t = (
            GradTracer(
                net,
                sample_every=10 if mode == "tenth" else 1,
                layers=("2",) if mode == "selected" else ("*",),
            ).start()
            if mode != "disabled"
            else None
        )
        if gpu:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        peak = 0
        start = time.perf_counter()
        for i in range(steps):
            train(t, i)
            peak = max(peak, proc.memory_info().rss)
        if gpu:
            torch.cuda.synchronize()
        dt = time.perf_counter() - start
        if t:
            t.close()
        results.append(
            dict(
                mode=mode,
                device=device,
                seconds=dt,
                step_ms=1000 * dt / steps,
                overhead_pct=100 * (dt / results[0]["seconds"] - 1) if results else 0,
                rss_mib=peak / 2**20,
                vram_mib=torch.cuda.max_memory_allocated() / 2**20 if gpu else None,
                json_bytes=len(json.dumps(t.rows).encode()) if t else 0,
            )
        )
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "cmd", choices=["inspect", "summarize", "report", "compare", "benchmark"]
    )
    p.add_argument("files", nargs="*")
    p.add_argument("--version", action="version", version="1.0.0")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a = p.parse_args()
    if a.cmd == "benchmark":
        result = benchmark(a.device)
    else:
        if len(a.files) != (2 if a.cmd in ("report", "compare") else 1):
            p.error("provide input JSON and optional comparison or output file")
        rows = json.loads(Path(a.files[0]).read_text(encoding="utf8"))
        result = summary(rows)
        if a.cmd == "compare":
            result = [
                result,
                summary(json.loads(Path(a.files[1]).read_text(encoding="utf8"))),
            ]
        if a.cmd == "report":
            export(rows, a.files[1])
        if a.cmd == "inspect":
            result = rows[:10]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
