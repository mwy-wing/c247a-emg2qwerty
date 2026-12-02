"""Collect every finished run into tables and figures for the write-up.

Scans ``logs/**/results.json`` (Hydra run directories) and, optionally, the
released checkpoints in ``models/**/metadata.json``. Writes to ``--out``:

    runs.csv                 one row per run (all metadata + metrics)
    summary.md               mean +- std over seeds per (model, experiment, recipe)
    released_checkpoints.md  table of models/**/metadata.json (if present)
    data_efficiency.png/pdf  val CER vs minutes of training data   (direction d)
    channels.png/pdf         val CER vs electrodes kept per wrist  (direction c)
    augmentation.png/pdf     val CER per augmentation setting      (direction b)
    error_breakdown.png/pdf  insertion / deletion / substitution split

Smoke runs (``logs/smoke``) are excluded unless --include-smoke is passed.

Usage (from the repository root):
    python scripts/collect_results.py
    python scripts/collect_results.py --params   # also count model parameters
"""

import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path, PureWindowsPath

from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from run_ablation import EXPERIMENTS  # noqa: E402

# Color follows the model (entity), in a fixed order.
MODEL_COLORS = {
    "tds_conv_ctc": "#257de0",
    "tds_bigru_ctc": "#f47230",
    "bigru_ctc": "#00b894",
    "tds_bilstm_ctc": "#f2a600",
    "bilstm_ctc": "#ee7fac",
    "tds_transformer_ctc": "#008a17",
}
EXTRA_COLORS = ["#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
METRICS = ["CER", "IER", "DER", "SER"]
B_ORDER = ["baseline", "channel_gain", "no_specaug", "no_rotation", "no_jitter", "no_aug"]
B_LABELS = {
    "baseline": "Default aug.", "channel_gain": "+ channel gain",
    "no_specaug": "- SpecAugment", "no_rotation": "- band rotation",
    "no_jitter": "- temporal jitter", "no_aug": "No augmentation",
}


def color_for(model: str, _cache: dict = {}) -> str:
    if model in MODEL_COLORS:
        return MODEL_COLORS[model]
    if model not in _cache:
        _cache[model] = EXTRA_COLORS[len(_cache) % len(EXTRA_COLORS)]
    return _cache[model]


def subset_minutes() -> dict[str, float]:
    meta = json.loads((REPO / "config/user/single_user_subsets.json").read_text())
    names = meta.get("config_names", {"25": "single_user_25", "50": "single_user_50",
                                      "100": "single_user"})
    return {names[k]: v["duration_minutes"] for k, v in meta["subsets"].items()
            if k in names}


def experiment_name(user: str, transforms: str, channels: str | None = None) -> str:
    for name, (u, t, _, *extra) in EXPERIMENTS.items():
        overrides = extra[0] if extra else []
        ch = next((o.split("=", 1)[1] for o in overrides
                   if o.startswith("+channels=")), None)
        if (u, t, ch) == (user, transforms, channels):
            return name
    suffix = f"/{channels}" if channels else ""
    return f"custom:{user}/{transforms}{suffix}"


def trainable_params(ckpt: Path) -> int | None:
    """Parameters only (excludes BatchNorm running statistics / counters)."""
    try:
        import torch
        state = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
        return int(sum(v.numel() for k, v in state.items()
                       if v.is_floating_point() and "running_" not in k))
    except Exception as exc:  # noqa: BLE001
        print(f"  [warn] could not count params for {ckpt}: {exc}")
        return None


def scan_runs(include_smoke: bool, with_params: bool) -> list[dict]:
    minutes = subset_minutes()
    rows = []
    for results_path in sorted((REPO / "logs").rglob("results.json")):
        run_dir = results_path.parent
        rel = run_dir.relative_to(REPO).as_posix()
        hydra_path = run_dir / "hydra_configs" / "hydra.yaml"
        config_path = run_dir / "hydra_configs" / "config.yaml"
        if not (hydra_path.exists() and config_path.exists()):
            continue
        cfg = OmegaConf.load(config_path)
        trainer = cfg.get("trainer", {})
        is_smoke = "smoke" in rel.split("/") or "limit_train_batches" in trainer
        if is_smoke and not include_smoke:
            continue
        choices = OmegaConf.load(hydra_path).hydra.runtime.choices
        results = json.loads(results_path.read_text())
        val = (results.get("val_metrics") or [{}])[0]
        test = (results.get("test_metrics") or [{}])[0] if results.get("test_metrics") else {}
        best = results.get("best_checkpoint") or ""
        best_name = PureWindowsPath(best).name if best else ""
        epoch_match = re.search(r"epoch=(\d+)", best_name)
        user, transforms = choices.get("user"), choices.get("transforms")
        channels = choices.get("channels")
        row = {
            "run": rel,
            "model": choices.get("model"),
            "experiment": experiment_name(user, transforms, channels),
            "user": user,
            "transforms": transforms,
            "channels": channels or "",
            "train_minutes": round(minutes.get(user, math.nan), 2),
            "epochs": trainer.get("max_epochs"),
            "batch_size": cfg.get("batch_size"),
            "seed": cfg.get("seed"),
            "best_epoch": int(epoch_match.group(1)) if epoch_match else None,
            "wall_minutes": round(
                (results_path.stat().st_mtime - config_path.stat().st_mtime) / 60, 1),
            "decoder": choices.get("decoder"),
            "test_evaluated": bool(results.get("test_evaluated")),
            "kind": "train" if cfg.get("train", True) else "eval",
            "checkpoint": "" if cfg.get("train", True) else str(cfg.get("checkpoint")),
        }
        for m in METRICS:
            row[f"val_{m}"] = val.get(f"val/{m}")
            row[f"test_{m}"] = test.get(f"test/{m}")
        row["params"] = None
        if with_params and best_name:
            ckpt = run_dir / "checkpoints" / best_name
            row["params"] = trainable_params(ckpt) if ckpt.exists() else None
        rows.append(row)
    return rows


def scan_released(with_params: bool) -> list[dict]:
    rows = []
    for meta_path in sorted((REPO / "models").rglob("metadata.json")):
        meta = json.loads(meta_path.read_text())
        val = meta.get("val_metrics", {})
        row = {
            "checkpoint": meta_path.parent.relative_to(REPO).as_posix(),
            "model": meta.get("model"),
            "epoch": meta.get("epoch"),
            "overrides": " ".join(meta.get("training_overrides", [])),
            **{f"val_{m}": val.get(f"val/{m}") for m in METRICS},
            "params": None,
        }
        ckpt = meta_path.parent / meta.get("checkpoint", "best.ckpt")
        if with_params and ckpt.exists():
            row["params"] = trainable_params(ckpt)
        rows.append(row)
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        if r["kind"] != "train":
            continue
        groups[(r["model"], r["experiment"], r["epochs"], r["batch_size"], r["decoder"])].append(r)
    out = []
    for (model, exp, epochs, bs, decoder), rs in sorted(groups.items(), key=str):
        def ms(key):
            vals = [r[key] for r in rs if r[key] is not None]
            if not vals:
                return None, None
            return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else None)
        entry = {"model": model, "experiment": exp, "epochs": epochs, "batch_size": bs,
                 "decoder": decoder, "n_seeds": len(rs),
                 "train_minutes": rs[0]["train_minutes"],
                 "params": next((r["params"] for r in rs if r["params"]), None)}
        for key in [f"val_{m}" for m in METRICS] + ["test_CER", "wall_minutes"]:
            entry[key], entry[key + "_std"] = ms(key)
        out.append(entry)
    return out


def fmt(mean, std=None, digits=2):
    if mean is None:
        return "-"
    return f"{mean:.{digits}f}" + (f" ± {std:.{digits}f}" if std is not None else "")


def write_tables(rows, summary, released, out: Path) -> None:
    if rows:
        with (out / "runs.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = ["# Summary (mean ± std over seeds; greedy decoding unless noted)", "",
             "| Model | Experiment | Train min | Epochs | Batch | Seeds | Params (M) "
             "| Val CER | Val IER | Val DER | Val SER | Test CER | Wall min |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in summary:
        params = f"{s['params'] / 1e6:.2f}" if s["params"] else "-"
        dec = "" if s["decoder"] == "ctc_greedy" else f" ({s['decoder']})"
        lines.append(
            f"| {s['model']} | {s['experiment']}{dec} | {s['train_minutes']} | {s['epochs']} "
            f"| {s['batch_size']} | {s['n_seeds']} | {params} | "
            + " | ".join(fmt(s[f"val_{m}"], s[f"val_{m}_std"]) for m in METRICS)
            + f" | {fmt(s['test_CER'], s['test_CER_std'])} | {fmt(s['wall_minutes'], digits=0)} |")
    evals = [r for r in rows if r["kind"] == "eval"]
    if evals:
        lines += ["", "# Evaluation-only runs (train=False; final test numbers)", "",
                  "| Model | Decoder | Checkpoint | Val CER | Test CER | Test IER "
                  "| Test DER | Test SER |",
                  "|---|---|---|---:|---:|---:|---:|---:|"]
        for r in evals:
            lines.append(f"| {r['model']} | {r['decoder']} | {r['checkpoint']} "
                         f"| {fmt(r['val_CER'])} | "
                         + " | ".join(fmt(r[f"test_{m}"]) for m in METRICS) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if released:
        lines = ["# Released checkpoints (models/**/metadata.json)", "",
                 "| Checkpoint | Model | Best epoch | Training overrides | Params (M) "
                 "| Val CER | Val IER | Val DER | Val SER |",
                 "|---|---|---:|---|---:|---:|---:|---:|---:|"]
        for r in released:
            params = f"{r['params'] / 1e6:.2f}" if r["params"] else "-"
            lines.append(f"| {r['checkpoint']} | {r['model']} | {r['epoch'] if r['epoch'] is not None else '-'} "
                         f"| {r['overrides'] or '-'} | {params} | "
                         + " | ".join(fmt(r[f"val_{m}"]) for m in METRICS) + " |")
        (out / "released_checkpoints.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def style_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.yaxis.label.set_color(TEXT_2)
    ax.xaxis.label.set_color(TEXT_2)


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    print(f"  wrote {name}.png/.pdf")


def plot_data_efficiency(summary, out, plt) -> None:
    curves = defaultdict(dict)  # (model, aug) -> minutes -> entry
    for s in summary:
        exp = s["experiment"]
        if exp in ("baseline", "data75", "data50", "data25", "data12"):
            aug = "default aug."
        elif exp in ("no_aug", "data25_no_aug", "data12_no_aug"):
            aug = "no aug."
        else:
            continue
        if s["val_CER"] is None or s["decoder"] != "ctc_greedy":
            continue
        key = (s["model"], aug, s["epochs"], s["batch_size"])
        curves[key][s["train_minutes"]] = s
    curves = {k: v for k, v in curves.items() if len(v) >= 2}
    if not curves:
        print("  [skip] data_efficiency: need >= 2 data fractions for some model")
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for (model, aug, epochs, bs), pts in sorted(curves.items(), key=str):
        xs = sorted(pts)
        ys = [pts[x]["val_CER"] for x in xs]
        err = [pts[x]["val_CER_std"] or 0 for x in xs]
        dashed = aug == "no aug."
        ax.errorbar(xs, ys, yerr=err if any(err) else None, color=color_for(model),
                    lw=2, ls="--" if dashed else "-", marker="o", ms=5,
                    mfc="white" if dashed else color_for(model), mew=1.5, capsize=2,
                    label=f"{model}, {aug} ({epochs} ep, bs {bs})")
    ax.set_xscale("log", base=2)
    ticks = sorted({x for pts in curves.values() for x in pts})
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:.0f}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Training data (minutes of sEMG, log scale)")
    ax.set_ylabel("Validation CER (%)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    save(fig, out, "data_efficiency")
    plt.close(fig)


CHANNELS = {"chan100": 16, "chan75": 12, "chan50": 8, "chan25": 4}  # electrodes per wrist


def plot_channels(summary, out, plt) -> None:
    curves = defaultdict(dict)  # (model, epochs, batch) -> electrodes per band -> entry
    for s in summary:
        if s["experiment"] in CHANNELS and s["val_CER"] is not None \
                and s["decoder"] == "ctc_greedy":
            curves[(s["model"], s["epochs"], s["batch_size"])][CHANNELS[s["experiment"]]] = s
    curves = {k: v for k, v in curves.items() if len(v) >= 2}
    if not curves:
        print("  [skip] channels: need >= 2 channel settings for some model")
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for (model, epochs, bs), pts in sorted(curves.items(), key=str):
        xs = sorted(pts)
        ys = [pts[x]["val_CER"] for x in xs]
        err = [pts[x]["val_CER_std"] or 0 for x in xs]
        ax.errorbar(xs, ys, yerr=err if any(err) else None, color=color_for(model),
                    lw=2, marker="o", ms=5, capsize=2,
                    label=f"{model} ({epochs} ep, bs {bs})")
    ticks = sorted({x for pts in curves.values() for x in pts})
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t} ({2 * t})" for t in ticks])
    ax.set_xlabel("Electrodes kept per wrist (total), band rotation off")
    ax.set_ylabel("Validation CER (%)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    save(fig, out, "channels")
    plt.close(fig)


def plot_augmentation(summary, out, plt) -> None:
    by_model = defaultdict(dict)
    for s in summary:
        if s["experiment"] in B_ORDER and s["val_CER"] is not None \
                and s["decoder"] == "ctc_greedy":
            key = (s["model"], s["epochs"], s["batch_size"])
            by_model[key][s["experiment"]] = s
    by_model = {k: v for k, v in by_model.items() if len(v) >= 2}
    if not by_model:
        print("  [skip] augmentation: need >= 2 augmentation settings for some model")
        return
    n = len(by_model)
    fig, axes = plt.subplots(1, n, figsize=(4.0 * n, 2.9), sharey=True, squeeze=False)
    for ax, ((model, epochs, bs), exps) in zip(axes[0], sorted(by_model.items(), key=str)):
        names = [e for e in B_ORDER if e in exps]
        ys = list(range(len(names)))[::-1]
        vals = [exps[e]["val_CER"] for e in names]
        errs = [exps[e]["val_CER_std"] or 0 for e in names]
        ax.barh(ys, vals, height=0.62, color=color_for(model), edgecolor="white",
                linewidth=2)
        for y, v, e in zip(ys, vals, errs):
            if e:  # only runs with >= 2 seeds get an error bar
                ax.errorbar(v, y, xerr=e, color=TEXT_2, capsize=2, lw=1)
            ax.text(v + e + 0.4, y, f"{v:.1f}" + (f" ± {e:.1f}" if e else ""),
                    va="center", fontsize=8, color=TEXT)
        if "baseline" in exps:
            ax.axvline(exps["baseline"]["val_CER"], color=TEXT_2, lw=1, ls=":")
        ax.set_yticks(ys)
        ax.set_yticklabels([B_LABELS[e] for e in names])
        ax.set_xlabel("Validation CER (%)")
        ax.set_title(f"{model} ({epochs} ep, bs {bs})", fontsize=9, color=TEXT, loc="left")
        ax.set_xlim(0, max(v + e for v, e in zip(vals, errs)) * 1.25)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        style_axes(ax)
    save(fig, out, "augmentation")
    plt.close(fig)


def plot_error_breakdown(summary, out, plt) -> None:
    entries = [s for s in summary if s["experiment"] == "baseline"
               and s["val_CER"] is not None and s["decoder"] == "ctc_greedy"]
    if not entries:
        print("  [skip] error_breakdown: no baseline runs")
        return
    parts = [("val_SER", "Substitution", "#257de0"), ("val_DER", "Deletion", "#f47230"),
             ("val_IER", "Insertion", "#00b894")]
    labels = [f"{s['model']} ({s['epochs']} ep, bs {s['batch_size']})" for s in entries]
    ys = list(range(len(entries)))[::-1]
    fig, ax = plt.subplots(figsize=(5.6, 0.45 * len(entries) + 1.2))
    left = [0.0] * len(entries)
    for key, name, color in parts:
        vals = [s[key] or 0 for s in entries]
        ax.barh(ys, vals, left=left, height=0.62, color=color, edgecolor="white",
                linewidth=2, label=name)
        left = [a + b for a, b in zip(left, vals)]
    for y, total in zip(ys, left):
        ax.text(total + 0.3, y, f"{total:.1f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Validation error rate (% of reference characters)")
    ax.set_xlim(0, max(left) * 1.15)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower center",
              bbox_to_anchor=(0.5, 1.0))
    save(fig, out, "error_breakdown")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPO / "results")
    parser.add_argument("--params", action="store_true",
                        help="load best checkpoints to count parameters (needs torch)")
    parser.add_argument("--include-smoke", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows = scan_runs(args.include_smoke, args.params)
    released = scan_released(args.params)
    summary = summarize(rows)
    write_tables(rows, summary, released, args.out)
    print(f"{len(rows)} runs, {len(summary)} groups, {len(released)} released checkpoints "
          f"-> {args.out}")
    if args.no_plots:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots (pip install matplotlib)")
        return
    plt.rcParams.update({"font.size": 9, "axes.titleweight": "regular",
                         "text.color": TEXT, "pdf.fonttype": 42})
    plot_data_efficiency(summary, args.out, plt)
    plot_channels(summary, args.out, plt)
    plot_augmentation(summary, args.out, plt)
    plot_error_breakdown(summary, args.out, plt)


if __name__ == "__main__":
    main()
