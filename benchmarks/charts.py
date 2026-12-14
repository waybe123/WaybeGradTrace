"""Run from the checkout after installing the plots extra."""

import runpy
from pathlib import Path

train = runpy.run_path(str(Path(__file__).parents[1] / "examples/basic.py"))["train"]
for name in ("mlp", "cnn"):
    t = train(name == "cnn")
    for ext in ("png", "json"):
        t.export(str(Path(__file__).parent / f"{name}.{ext}"))
