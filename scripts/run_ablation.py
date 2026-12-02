"""Preview or explicitly launch experiments for course directions (b), (c) and (d).

No training starts unless --run is passed. Uses the invoking Python environment.
Several experiments (or groups such as ``b`` / ``d``) run one after another,
each in its own directory under ``logs/ablations/`` (``logs/smoke/`` with
--smoke). Test evaluation is always disabled here; do it once at the end on
the models you selected with the validation set. Channel-ablation (c) models
must also be evaluated with their own ``+channels=`` config, because the
electrode selection applies to validation and test inputs too.

Examples (from the repository root):
    python scripts/run_ablation.py --model tds_conv_ctc --experiment c d
    python scripts/run_ablation.py --model tds_conv_ctc --experiment c d \\
        --data-root ./89335547 --run --skip-done
    python scripts/run_ablation.py --model tds_bigru_ctc --experiment baseline \\
        --data-root ./89335547 --smoke --run
"""

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

# name -> (user config, transforms config, description[, extra Hydra overrides])
EXPERIMENTS = {
    "baseline": ("single_user", "log_spectrogram", "100% data, default augmentation"),
    # (b) augmentation ablation, all on 100% data
    "no_aug": ("single_user", "log_spectrogram_no_aug", "no augmentation at all"),
    "no_specaug": ("single_user", "log_spectrogram_no_specaug", "without SpecAugment"),
    "no_rotation": ("single_user", "log_spectrogram_no_rotation", "without band rotation"),
    "no_jitter": ("single_user", "log_spectrogram_no_jitter", "without L/R temporal jitter"),
    "channel_gain": ("single_user", "log_spectrogram_channel_gain", "default + random channel gain"),
    # (c) channel ablation with config/channels/: electrodes are removed (train, val
    # and test) and band rotation is off in every run, including chan100, so the
    # (c) curve is compared against chan100, not against baseline.
    "chan100": ("single_user", "log_spectrogram", "16 of 16 electrodes per wrist, no rotation",
                ["+channels=keep_channels"]),
    "chan75": ("single_user", "log_spectrogram", "12 of 16 electrodes per wrist, no rotation",
               ["+channels=keep_channels_75"]),
    "chan50": ("single_user", "log_spectrogram", "8 of 16 electrodes per wrist, no rotation",
               ["+channels=keep_channels_50"]),
    "chan25": ("single_user", "log_spectrogram", "4 of 16 electrodes per wrist, no rotation",
               ["+channels=keep_channels_25"]),
    # (d) training-data efficiency, default augmentation
    "data75": ("single_user_75", "log_spectrogram", "75% of training sessions"),
    "data50": ("single_user_50", "log_spectrogram", "50% of training sessions"),
    "data25": ("single_user_25", "log_spectrogram", "25% of training sessions"),
    "data12": ("single_user_12", "log_spectrogram", "12.5% of training sessions"),
    # (b) x (d) interaction: does augmentation matter more with less data?
    "data25_no_aug": ("single_user_25", "log_spectrogram_no_aug", "25% data, no augmentation"),
    "data12_no_aug": ("single_user_12", "log_spectrogram_no_aug", "12.5% data, no augmentation"),
}
GROUPS = {
    "b": ["baseline", "no_aug", "no_specaug", "no_rotation", "no_jitter", "channel_gain"],
    "c": ["chan100", "chan75", "chan50", "chan25"],
    "d": ["baseline", "data75", "data50", "data25", "data12"],
    "bxd": ["data25_no_aug", "data12_no_aug"],
}


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def expand(names: list[str]) -> list[str]:
    out: list[str] = []
    for name in names:
        for exp in GROUPS.get(name, [name]):
            if exp not in out:
                out.append(exp)
    return out


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    models = sorted(p.stem for p in (repo / "config" / "model").glob("*.yaml"))
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", choices=models, default="tds_conv_ctc")
    parser.add_argument(
        "--experiment", nargs="+", required=True,
        choices=list(EXPERIMENTS) + list(GROUPS),
        help="one or more experiments, or groups: "
        + "; ".join(f"{g}={'+'.join(v)}" for g, v in GROUPS.items()),
    )
    parser.add_argument("--data-root", type=Path, default=repo / "data")
    parser.add_argument("--accelerator", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--epochs", type=positive_int, default=25)
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1501)
    parser.add_argument(
        "--override", action="append", default=[], metavar="KEY=VALUE",
        help="extra Hydra override, repeatable (e.g. trainer.gradient_clip_val=1.0)",
    )
    parser.add_argument(
        "--smoke", action="store_true",
        help="pipeline check: 1 epoch, 2 train/val batches, output in logs/smoke/",
    )
    parser.add_argument(
        "--skip-done", action="store_true",
        help="skip experiments that already have a finished run with the same "
        "model, epochs, batch size, seed and overrides",
    )
    parser.add_argument(
        "--keep-going", action="store_true",
        help="continue with the next experiment if one fails",
    )
    parser.add_argument(
        "--run", action="store_true",
        help="start training; otherwise only print the commands",
    )
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    if args.run and not data_root.is_dir():
        parser.error(f"Data directory does not exist: {data_root}")
    epochs = 1 if args.smoke else args.epochs
    out_root = repo / "logs" / ("smoke" if args.smoke else "ablations")
    tag = f"e{epochs}_b{args.batch_size}_seed{args.seed}"
    if args.override:
        digest = hashlib.sha1("\n".join(args.override).encode()).hexdigest()[:6]
        tag += f"_ov{digest}"

    failures = []
    for experiment in expand(args.experiment):
        user, transforms, description, *extra = EXPERIMENTS[experiment]
        extra = extra[0] if extra else []
        key = f"{args.model}__{experiment}__{tag}"
        done = sorted(out_root.glob(f"*__{key}__*/results.json"))
        if args.skip_done and done:
            print(f"[skip] {experiment}: finished run exists at {done[-1].parent.name}")
            continue
        run_name = f"{datetime.now():%Y%m%d_%H%M%S}__{key}__{uuid4().hex[:6]}"
        output_dir = out_root / run_name
        command = [
            sys.executable, "-m", "emg2qwerty.train",
            f"model={args.model}", f"user={user}", f"transforms={transforms}",
            f"dataset.root={json.dumps(data_root.as_posix(), ensure_ascii=False)}",
            f"trainer.accelerator={args.accelerator}", "trainer.devices=1",
            f"trainer.max_epochs={epochs}", f"batch_size={args.batch_size}",
            f"num_workers={args.num_workers}", f"seed={args.seed}",
            "decoder=ctc_greedy", "train=True", "checkpoint=null",
            "evaluate_test=False",
            f"hydra.run.dir={json.dumps(output_dir.as_posix(), ensure_ascii=False)}",
            *extra,
            *args.override,
        ]
        if args.smoke:
            command += [
                "+trainer.limit_train_batches=2", "+trainer.limit_val_batches=2",
                "+trainer.num_sanity_val_steps=0",
            ]
        print(json.dumps({
            "mode": "TRAIN" if args.run else "PREVIEW ONLY",
            "experiment": experiment,
            "description": description,
            "arguments": command,
        }, indent=2, ensure_ascii=False), flush=True)
        if not args.run:
            continue
        if output_dir.exists():
            parser.error(f"Refusing to reuse an existing run directory: {output_dir}")
        result = subprocess.run(command, cwd=repo, check=False)
        if result.returncode:
            failures.append(experiment)
            print(f"[failed] {experiment} (exit {result.returncode})", flush=True)
            if not args.keep_going:
                break
        else:
            print(f"[done] {experiment}: {output_dir / 'results.json'}", flush=True)

    if not args.run:
        print("No training started. Add --run only when ready.")
    if failures:
        raise SystemExit(f"Failed experiments: {', '.join(failures)}")


if __name__ == "__main__":
    main()
