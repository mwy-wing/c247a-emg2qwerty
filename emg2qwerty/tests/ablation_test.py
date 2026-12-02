"""Checks for the direction (b)/(d) experiment configs and the new augmentation."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from emg2qwerty.transforms import RandomChannelGain, SelectChannels

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
from run_ablation import EXPERIMENTS, GROUPS  # noqa: E402


def _compose(overrides):
    with initialize_config_dir(version_base=None, config_dir=str(REPO / "config")):
        return compose(config_name="base", overrides=overrides)


def _sessions(entries):
    return [e["session"] for e in entries]


def _targets(transforms):
    return [t["_target_"].rsplit(".", 1)[-1] for t in transforms]


def _train_targets(cfg):
    return _targets(cfg.transforms.train)


def _experiment_overrides(name):
    user, transforms, _, *extra = EXPERIMENTS[name]
    return [f"user={user}", f"transforms={transforms}", *(extra[0] if extra else [])]


CHANNEL_EXPERIMENTS = {"chan100": 16, "chan75": 12, "chan50": 8, "chan25": 4}


@pytest.mark.parametrize("name", list(EXPERIMENTS))
def test_experiment_configs_compose(name):
    user = EXPERIMENTS[name][0]
    cfg = _compose(_experiment_overrides(name) + ["model=tds_conv_ctc"])
    official = _compose([])
    # Validation/test never change, and never leak into training.
    assert _sessions(cfg.dataset.val) == _sessions(official.dataset.val)
    assert _sessions(cfg.dataset.test) == _sessions(official.dataset.test)
    train = set(_sessions(cfg.dataset.train))
    assert train <= set(_sessions(official.dataset.train))
    assert not train & set(_sessions(cfg.dataset.val) + _sessions(cfg.dataset.test))
    assert cfg.user == user
    if name in CHANNEL_EXPERIMENTS:
        # Channel ablation selects electrodes in val/test too; rotation is off.
        k = CHANNEL_EXPERIMENTS[name]
        assert _targets(cfg.transforms.val) == ["ToTensor", "SelectChannels", "LogSpectrogram"]
        assert cfg.transforms.test == cfg.transforms.val
        assert "ForEach" not in _train_targets(cfg)
        assert len(cfg.channels.indices) == cfg.module.electrode_channels == k
        assert cfg.module.in_features == 33 * k
        assert list(cfg.module.rotation_offsets) == [0]
    else:
        # Val/test transforms are identical to the default pipeline.
        assert cfg.transforms.val == official.transforms.val
        assert cfg.transforms.test == official.transforms.test


def test_subsets_are_nested_and_match_json():
    meta = json.loads((REPO / "config/user/single_user_subsets.json").read_text())
    previous = set()
    for fraction, name in sorted(meta["config_names"].items(), key=lambda kv: float(kv[0])):
        train = _sessions(_compose([f"user={name}"]).dataset.train)
        assert train == [s["session"] for s in meta["subsets"][fraction]["sessions"]]
        assert previous <= set(train)
        previous = set(train)
    assert len(previous) == 16


def test_channel_subsets_are_nested():
    keeps = [set(_compose(_experiment_overrides(n)).channels.indices)
             for n in ("chan25", "chan50", "chan75", "chan100")]
    assert all(a < b for a, b in zip(keeps, keeps[1:]))


@pytest.mark.parametrize("model", ["tds_conv_ctc", "tds_bigru_ctc", "tds_transformer_ctc",
                                   "tds_bilstm_ctc", "bigru_ctc", "bilstm_ctc"])
def test_every_model_runs_with_fewer_electrodes(model):
    torch.set_num_threads(2)
    cfg = _compose(_experiment_overrides("chan50") + [f"model={model}"])
    module = instantiate(cfg.module, optimizer=cfg.optimizer,
                         lr_scheduler=cfg.lr_scheduler, decoder=cfg.decoder,
                         _recursive_=False)
    inputs = torch.randn(140, 2, 2, 8, 33)  # (T, N, bands, 8 electrodes, freq)
    out = module(inputs, torch.tensor([140, 135]))
    assert out.shape[1:] == (2, 99)  # (T_out, N, classes)


def test_select_channels_end_to_end():
    from emg2qwerty.transforms import LogSpectrogram
    x = torch.randn(4000, 2, 16)
    y = SelectChannels(indices=[0, 4, 8, 12])(x)
    torch.testing.assert_close(y, x[..., [0, 4, 8, 12]])
    assert LogSpectrogram()(y).shape[1:] == (2, 4, 33)


@pytest.mark.parametrize("transforms, expected", [
    ("log_spectrogram", ["ToTensor", "ForEach", "TemporalAlignmentJitter",
                         "LogSpectrogram", "SpecAugment"]),
    ("log_spectrogram_no_aug", ["ToTensor", "LogSpectrogram"]),
    ("log_spectrogram_no_rotation", ["ToTensor", "TemporalAlignmentJitter",
                                     "LogSpectrogram", "SpecAugment"]),
    ("log_spectrogram_no_jitter", ["ToTensor", "ForEach", "LogSpectrogram",
                                   "SpecAugment"]),
    ("log_spectrogram_channel_gain", ["ToTensor", "RandomChannelGain", "ForEach",
                                      "TemporalAlignmentJitter", "LogSpectrogram",
                                      "SpecAugment"]),
])
def test_transform_pipelines(transforms, expected):
    cfg = _compose([f"transforms={transforms}"])
    assert _train_targets(cfg) == expected
    for t in cfg.transforms.train:  # every train transform must instantiate
        instantiate(t)


def test_no_specaug_disables_masks_only():
    cfg = _compose(["transforms=log_spectrogram_no_specaug"])
    assert cfg.specaug.n_time_masks == 0 and cfg.specaug.n_freq_masks == 0
    assert "ForEach" in _train_targets(cfg)
    assert "TemporalAlignmentJitter" in _train_targets(cfg)


def test_groups_reference_known_experiments():
    for names in GROUPS.values():
        assert set(names) <= set(EXPERIMENTS)


def test_random_channel_gain():
    np.random.seed(0)
    x = torch.randn(100, 2, 16)
    y = RandomChannelGain(max_gain=1.5)(x)
    assert y.shape == x.shape and y.dtype == x.dtype
    gain = y[0] / x[0]
    # One constant gain per (band, channel), within [1/1.5, 1.5].
    torch.testing.assert_close(y / x, gain.expand_as(x))
    assert torch.all(gain >= 1 / 1.5 - 1e-5) and torch.all(gain <= 1.5 + 1e-5)
    assert gain.std() > 0  # channels get different gains
    torch.testing.assert_close(RandomChannelGain(max_gain=1.0)(x), x)
