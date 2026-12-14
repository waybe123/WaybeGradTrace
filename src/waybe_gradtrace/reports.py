import csv
import json
from collections import Counter
from pathlib import Path


def summary(rows: list) -> dict:
    return {
        "observations": len(rows),
        "events": dict(Counter(r["message"] for r in rows if r["kind"] == "event")),
        "layers": sorted({r["layer"] for r in rows}),
        "max_global_norm": max(
            (r["l2"] for r in rows if r["kind"] == "global" and r["l2"] is not None),
            default=None,
        ),
    }


def export(rows: list, path: str) -> None:
    dest = Path(path)
    if dest.suffix == ".json":
        dest.write_text(json.dumps(rows, allow_nan=False), encoding="utf8")
    elif dest.suffix == ".csv":
        with dest.open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(
                f, fieldnames=sorted(set().union(*(r.keys() for r in rows)))
            )
            writer.writeheader()
            writer.writerows(rows)
    elif dest.suffix == ".md":
        dest.write_text(
            "# Training summary\n\n~~~json\n"
            + json.dumps(summary(rows), indent=2)
            + "\n~~~\n",
            encoding="utf8",
        )
    elif dest.suffix == ".png":
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
        for ax, (kind, field, label) in zip(
            axes.flat,
            [
                ("gradient", "l2", "Gradient flow · L2"),
                ("global", "l2", "Global L2"),
                ("activation", "zero", "Zero fraction"),
                ("activation", "mean", "Activation means · histogram"),
                ("drift", "relative", "Relative update"),
                ("event", "message", "Events per step"),
            ],
        ):
            data = [r for r in rows if r["kind"] == kind and r[field] is not None]
            ax.set_title(label, loc="left", fontsize=11)
            ax.grid(alpha=0.2)
            if kind == "event":
                counts = Counter(r["step"] for r in data)
                ax.bar(list(counts), list(counts.values()))
                if not counts:
                    ax.text(0.4, 0.5, "None", transform=ax.transAxes)
            else:
                for name, stage in sorted(
                    {(r["layer"], r.get("stage", "")) for r in data}
                ):
                    group = [
                        r
                        for r in data
                        if r["layer"] == name and r.get("stage", "") == stage
                    ]
                    ys = [r[field] for r in group]
                    if field == "mean":
                        ax.hist(ys, alpha=0.5, label=name)
                    else:
                        ax.plot(
                            [r["step"] for r in group],
                            ys,
                            ".-",
                            label=name + " " + stage,
                        )
                if data:
                    ax.legend(fontsize=7)
            if field != "mean":
                ax.set_xlabel("Optimizer step")
        fig.savefig(dest, dpi=120)
        plt.close(fig)
    else:
        raise ValueError("choose .json, .csv, .md or .png")
