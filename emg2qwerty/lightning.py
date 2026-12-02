# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader
from torchmetrics import MetricCollection

from emg2qwerty import utils
from emg2qwerty.charset import charset
from emg2qwerty.data import LabelData, WindowedEMGDataset
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty.modules import (
    BiLSTMEncoder,
    MultiBandRotationInvariantMLP,
    SpectrogramNorm,
    TDSConvEncoder,
    TransformerEncoder,
)
from emg2qwerty.transforms import Transform


class WindowedEMGDataModule(pl.LightningDataModule):
    def __init__(
        self,
        window_length: int,
        padding: tuple[int, int],
        batch_size: int,
        num_workers: int,
        train_sessions: Sequence[Path],
        val_sessions: Sequence[Path],
        test_sessions: Sequence[Path],
        train_transform: Transform[np.ndarray, torch.Tensor],
        val_transform: Transform[np.ndarray, torch.Tensor],
        test_transform: Transform[np.ndarray, torch.Tensor],
    ) -> None:
        super().__init__()

        self.window_length = window_length
        self.padding = padding

        self.batch_size = batch_size
        self.num_workers = num_workers

        self.train_sessions = train_sessions
        self.val_sessions = val_sessions
        self.test_sessions = test_sessions

        self.train_transform = train_transform
        self.val_transform = val_transform
        self.test_transform = test_transform

    def setup(self, stage: str | None = None) -> None:
        self.train_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.train_transform,
                    window_length=self.window_length,
                    padding=self.padding,
                    jitter=True,
                )
                for hdf5_path in self.train_sessions
            ]
        )
        self.val_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.val_transform,
                    window_length=self.window_length,
                    padding=self.padding,
                    jitter=False,
                )
                for hdf5_path in self.val_sessions
            ]
        )
        self.test_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.test_transform,
                    # Feed the entire session at once without windowing/padding
                    # at test time for more realism
                    window_length=None,
                    padding=(0, 0),
                    jitter=False,
                )
                for hdf5_path in self.test_sessions
            ]
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def test_dataloader(self) -> DataLoader:
        # Test dataset does not involve windowing and entire sessions are
        # fed at once. Limit batch size to 1 to fit within GPU memory and
        # avoid any influence of padding (while collating multiple batch items)
        # in test scores.
        return DataLoader(
            self.test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )


class _BaseCTCModule(pl.LightningModule):
    NUM_BANDS: ClassVar[int] = 2
    ELECTRODE_CHANNELS: ClassVar[int] = 16

    def __init__(self, decoder: DictConfig) -> None:
        super().__init__()

        # Criterion
        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)

        # Decoder
        self.decoder = instantiate(decoder)

        # Metrics
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )

    def _make_spectrogram_layers(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        electrode_channels: int = 16,
        rotation_offsets: Sequence[int] = (-1, 0, 1),
    ) -> tuple[nn.Module, ...]:
        if not 1 <= electrode_channels <= self.ELECTRODE_CHANNELS:
            raise ValueError("electrode_channels must be between 1 and 16 per wrist")
        return (
            # (T, N, bands=2, electrode_channels, freq)
            SpectrogramNorm(channels=self.NUM_BANDS * electrode_channels),
            # (T, N, bands=2, mlp_features[-1])
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
                offsets=rotation_offsets,
            ),
            # (T, N, num_features)
            nn.Flatten(start_dim=2),
        )

    def _step(
        self, phase: str, batch: dict[str, torch.Tensor], *args, **kwargs
    ) -> torch.Tensor:
        inputs = batch["inputs"]
        targets = batch["targets"]
        input_lengths = batch["input_lengths"]
        target_lengths = batch["target_lengths"]
        N = len(input_lengths)  # batch_size

        emissions = self.forward(inputs, input_lengths)

        # Shrink input lengths by an amount equivalent to the conv encoder's
        # temporal receptive field to compute output activation lengths for CTCLoss.
        # NOTE: This assumes the encoder doesn't perform any temporal downsampling
        # such as by striding.
        T_diff = inputs.shape[0] - emissions.shape[0]
        emission_lengths = input_lengths - T_diff

        loss = self.ctc_loss(
            log_probs=emissions,  # (T, N, num_classes)
            targets=targets.transpose(0, 1),  # (T, N) -> (N, T)
            input_lengths=emission_lengths,  # (N,)
            target_lengths=target_lengths,  # (N,)
        )

        # Decode emissions
        predictions = self.decoder.decode_batch(
            emissions=emissions.detach().cpu().numpy(),
            emission_lengths=emission_lengths.detach().cpu().numpy(),
        )

        # Update metrics
        metrics = self.metrics[f"{phase}_metrics"]
        targets = targets.detach().cpu().numpy()
        target_lengths = target_lengths.detach().cpu().numpy()
        for i in range(N):
            # Unpad targets (T, N) for batch entry
            target = LabelData.from_labels(targets[: target_lengths[i], i])
            metrics.update(prediction=predictions[i], target=target)

        self.log(f"{phase}/loss", loss, batch_size=N, sync_dist=True)
        return loss

    def _epoch_end(self, phase: str) -> None:
        metrics = self.metrics[f"{phase}_metrics"]
        self.log_dict(metrics.compute(), sync_dist=True)
        metrics.reset()

    def training_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("train", *args, **kwargs)

    def validation_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("val", *args, **kwargs)

    def test_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("test", *args, **kwargs)

    def on_train_epoch_end(self) -> None:
        self._epoch_end("train")

    def on_validation_epoch_end(self) -> None:
        self._epoch_end("val")

    def on_test_epoch_end(self) -> None:
        self._epoch_end("test")

    def configure_optimizers(self) -> dict[str, Any]:
        return utils.instantiate_optimizer_and_scheduler(
            self.parameters(),
            optimizer_config=self.hparams.optimizer,
            lr_scheduler_config=self.hparams.lr_scheduler,
        )


class TDSConvCTCModule(_BaseCTCModule):
    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        block_channels: Sequence[int],
        kernel_width: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
        electrode_channels: int = 16,
        rotation_offsets: Sequence[int] = (-1, 0, 1),
    ) -> None:
        super().__init__(decoder)
        self.save_hyperparameters()

        num_features = self.NUM_BANDS * mlp_features[-1]

        # Model
        # inputs: (T, N, bands=2, electrode_channels, freq)
        self.model = nn.Sequential(
            *self._make_spectrogram_layers(
                in_features, mlp_features, electrode_channels, rotation_offsets
            ),
            TDSConvEncoder(
                num_features=num_features,
                block_channels=block_channels,
                kernel_width=kernel_width,
            ),
            # (T, N, num_classes)
            nn.Linear(num_features, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

    def forward(
        self, inputs: torch.Tensor, input_lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.model(inputs)


class BiLSTMCTCModule(_BaseCTCModule):
    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        hidden_size: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
        electrode_channels: int = 16,
        rotation_offsets: Sequence[int] = (-1, 0, 1),
    ) -> None:
        super().__init__(decoder)
        self.save_hyperparameters()

        num_features = self.NUM_BANDS * mlp_features[-1]

        self.frontend = nn.Sequential(
            *self._make_spectrogram_layers(
                in_features, mlp_features, electrode_channels, rotation_offsets
            )
        )
        self.encoder = BiLSTMEncoder(num_features, hidden_size)
        self.classifier = nn.Sequential(
            nn.Linear(2 * hidden_size, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

    def forward(
        self, inputs: torch.Tensor, input_lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        features = self.frontend(inputs)
        encoded_features = self.encoder(features, input_lengths)
        return self.classifier(encoded_features)


##### TDS conv front-end + stacked BiLSTM back-end (CNN+RNN hybrid) #####
class TDSBiLSTMCTCModule(_BaseCTCModule):
    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        block_channels: Sequence[int],
        kernel_width: int,
        hidden_size: int,
        dropout: float,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
        num_layers: int = 2,
        skip_connection: bool = False,
        electrode_channels: int = 16,
        rotation_offsets: Sequence[int] = (-1, 0, 1),
    ) -> None:
        super().__init__(decoder)
        self.save_hyperparameters()

        num_features = self.NUM_BANDS * mlp_features[-1]
        num_classes = charset().num_classes

        # (T, N, bands=2, electrode_channels, freq) -> (T, N, num_features)
        self.frontend = nn.Sequential(
            *self._make_spectrogram_layers(
                in_features, mlp_features, electrode_channels, rotation_offsets
            )
        )
        self.tds = TDSConvEncoder(
            num_features=num_features,
            block_channels=block_channels,
            kernel_width=kernel_width,
        )

        self.tds_dropout = nn.Dropout(dropout)

        self.encoder = BiLSTMEncoder(
            num_features, hidden_size, num_layers=num_layers, dropout=dropout
        )

        # Linear A: logits from the BiLSTM output
        self.lstm_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_size, num_classes),
        )

        ##### Residual skip: TDS features -> logits (linear B) #####
        self.skip_head = None
        if skip_connection:
            self.skip_head = nn.Linear(num_features, num_classes)
            nn.init.zeros_(self.lstm_head[-1].weight)
            nn.init.zeros_(self.lstm_head[-1].bias)

        self.log_softmax = nn.LogSoftmax(dim=-1)

    def forward(
        self, inputs: torch.Tensor, input_lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        features = self.tds(self.frontend(inputs))  # (T_out, N, num_features)

        lengths = None
        if input_lengths is not None:
            T_diff = inputs.shape[0] - features.shape[0]
            lengths = (input_lengths - T_diff).clamp(min=1)

        encoded_features = self.encoder(self.tds_dropout(features), lengths)
        logits = self.lstm_head(encoded_features)  # (T_out, N, num_classes)

        if self.skip_head is not None:
            logits = logits + self.skip_head(features)
        return self.log_softmax(logits)


##### TDS conv front-end + Transformer back-end (CNN + self-attention hybrid) #####
class TDSTransformerCTCModule(_BaseCTCModule):
    """Same as `TDSBiLSTMCTCModule` with the BiLSTM replaced by a Transformer
    encoder, so that the two sequence models can be compared directly."""

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        block_channels: Sequence[int],
        kernel_width: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
        chunk_length: int = 500,
        chunk_context: int = 100,
        skip_connection: bool = False,
        electrode_channels: int = 16,
        rotation_offsets: Sequence[int] = (-1, 0, 1),
    ) -> None:
        super().__init__(decoder)
        self.save_hyperparameters()

        num_features = self.NUM_BANDS * mlp_features[-1]
        num_classes = charset().num_classes

        # (T, N, bands=2, electrode_channels, freq) -> (T, N, num_features)
        self.frontend = nn.Sequential(
            *self._make_spectrogram_layers(
                in_features, mlp_features, electrode_channels, rotation_offsets
            )
        )
        self.tds = TDSConvEncoder(
            num_features=num_features,
            block_channels=block_channels,
            kernel_width=kernel_width,
        )

        self.tds_dropout = nn.Dropout(dropout)

        # (T_out, N, num_features) -> (T_out, N, d_model)
        self.encoder = TransformerEncoder(
            input_size=num_features,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            chunk_length=chunk_length,
            chunk_context=chunk_context,
        )

        # Logits from the Transformer output
        self.transformer_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

        # Residual skip: TDS features -> logits. With the Transformer head
        # zero-initialized, training starts out as the plain TDS baseline.
        self.skip_head = None
        if skip_connection:
            self.skip_head = nn.Linear(num_features, num_classes)
            nn.init.zeros_(self.transformer_head[-1].weight)
            nn.init.zeros_(self.transformer_head[-1].bias)

        self.log_softmax = nn.LogSoftmax(dim=-1)

    def forward(
        self, inputs: torch.Tensor, input_lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        features = self.tds(self.frontend(inputs))  # (T_out, N, num_features)

        lengths = None
        if input_lengths is not None:
            T_diff = inputs.shape[0] - features.shape[0]
            lengths = (input_lengths - T_diff).clamp(min=1)

        encoded_features = self.encoder(self.tds_dropout(features), lengths)
        logits = self.transformer_head(encoded_features)  # (T_out, N, num_classes)

        if self.skip_head is not None:
            logits = logits + self.skip_head(features)
        return self.log_softmax(logits)
