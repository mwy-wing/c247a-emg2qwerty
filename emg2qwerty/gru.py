"""GRU CTC models using the project's existing frontend and evaluation pipeline."""

from collections.abc import Sequence

import torch
from omegaconf import DictConfig
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from emg2qwerty.charset import charset
from emg2qwerty.lightning import _BaseCTCModule
from emg2qwerty.modules import TDSConvEncoder


class BiGRUEncoder(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1, dropout=0.0):
        super().__init__()
        self.gru = nn.GRU(
            input_size,
            hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )

    def forward(self, inputs, input_lengths=None):
        if input_lengths is None:
            return self.gru(inputs)[0]
        if torch.any(input_lengths <= 0) or torch.any(input_lengths > inputs.size(0)):
            raise ValueError("GRU sequence lengths must be within [1, T].")
        packed = pack_padded_sequence(inputs, input_lengths.cpu(), enforce_sorted=False)
        outputs, _ = self.gru(packed)
        return pad_packed_sequence(outputs, total_length=inputs.size(0))[0]


class GRUCTCModule(_BaseCTCModule):
    """BiGRU, optionally preceded by TDS; no temporal striding is used.

    With TDS enabled, convolutional length reduction is accounted for before
    packing. The base CTC step uses the same reduction for loss and decoding.
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        hidden_size: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
        num_layers: int = 1,
        dropout: float = 0.0,
        block_channels: Sequence[int] = (),
        kernel_width: int = 32,
        skip_connection: bool = False,
        electrode_channels: int = 16,
        rotation_offsets: Sequence[int] = (-1, 0, 1),
    ):
        super().__init__(decoder)
        self.save_hyperparameters()
        num_features = self.NUM_BANDS * mlp_features[-1]
        self.frontend = nn.Sequential(
            *self._make_spectrogram_layers(
                in_features, mlp_features, electrode_channels, rotation_offsets
            )
        )
        self.tds = (
            TDSConvEncoder(num_features, block_channels, kernel_width)
            if len(block_channels)
            else nn.Identity()
        )
        self.dropout = nn.Dropout(dropout)
        self.encoder = BiGRUEncoder(num_features, hidden_size, num_layers, dropout)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(2 * hidden_size, charset().num_classes)
        )
        self.skip_head = (
            nn.Linear(num_features, charset().num_classes) if skip_connection else None
        )
        if self.skip_head is not None:
            # Match the existing TDS+BiLSTM residual-head initialization.
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def forward(self, inputs, input_lengths=None):
        features = self.tds(self.frontend(inputs))
        lengths = None
        if input_lengths is not None:
            lengths = input_lengths - (inputs.size(0) - features.size(0))
        encoded = self.encoder(self.dropout(features), lengths)
        logits = self.head(encoded)
        if self.skip_head is not None:
            logits = logits + self.skip_head(features)
        return logits.log_softmax(dim=-1)
