# WaybeGradTrace

Lightweight PyTorch training diagnostics for gradient flow, activation monitoring, parameter drift, and numerical stability analysis.

## Installation

With Git and Python 3.10+ installed:

```sh
python -m pip install "waybe-gradtrace @ git+https://github.com/waybe123/WaybeGradTrace.git@v1.0.0"
gradtrace --version
```

Local measurements use CPython 3.12.16 on Windows 11 Pro x64, i7-12700H, 16 GB RAM and RTX 3060 Laptop (6 GiB). Other environments are targets pending CI or independent testing. See [API notes](docs/API.md), [examples](examples) and [dependency terms](THIRD_PARTY.md).


## One optimizer step

```python
import torch
from waybe_gradtrace import GradTracer

model = torch.nn.Linear(4, 1)
opt = torch.optim.SGD(model.parameters(), lr=0.01)
with GradTracer(model, callback=print) as trace:
    trace.begin(0)
    opt.zero_grad()
    loss = model(torch.ones(2, 4)).square().mean()
    loss.backward()
    trace.record_gradients(loss=loss)
    trace.before_step()
    opt.step()
    trace.after_step()
trace.export("run.json")
```

Run `gradtrace summarize run.json`. Install the plots extra for `gradtrace report run.json report.png`. [Training examples](examples/basic.py) combine accumulation, clipping, callbacks and CUDA AMP. The tracer observes training without changing gradients. Indicators require model-specific interpretation.

## Measured diagnostics

![MLP gradient flow and activation statistics](benchmarks/mlp.png)
![CNN gradient flow and parameter updates](benchmarks/cnn.png)

Recreate both CPU runs with `python benchmarks/charts.py`. Each uses 12 Adam steps with two synthetic microbatches. [Deliberate failures](benchmarks/failures.py) produced [these events](benchmarks/events.json) in three steps per case. Deep sigmoid generated 15 low-norm flags and three imbalances. Large initialization and high learning rate generated six and four high-norm flags respectively. Frozen parameters yielded six missing observations. Injected NaN produced three non-finite loss events.

## Monitoring cost

Run `gradtrace benchmark --device cpu` or substitute cuda. PyTorch 2.9.1+cu128, two CPU threads, seeded 128 → 128 → 8 MLP, batch 64, SGD, ten warm-ups then 60 timed steps. CUDA synchronized at timing boundaries. Results from [CPU](benchmarks/cpu.json) and [CUDA](benchmarks/cuda.json) include per-step RSS sampling.

Mode | CPU ms/step | CPU overhead | CUDA ms/step | CUDA overhead
---|---:|---:|---:|---:
Disabled | 0.61 | — | 1.12 | —
Every step | 5.12 | 738% | 12.04 | 977%
Every tenth | 1.41 | 131% | 2.09 | 87%
Last linear only | 1.87 | 206% | 5.72 | 412%

Full monitoring is expensive for tiny networks. Scalar reads force synchronization and drift snapshots consume device memory. Start with sparse sampling and a narrow layer filter. RSS is a sampled process maximum within sequential runs and can include retained allocations. VRAM measures peak PyTorch allocations. Short single-run timings vary with load.
