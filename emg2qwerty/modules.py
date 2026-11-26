# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class SpectrogramNorm(nn.Module):
    """A `torch.nn.Module` that applies 2D batch normalization over spectrogram
    per electrode channel per band. Inputs must be of shape
    (T, N, num_bands, electrode_channels, frequency_bins).

    With left and right bands and 16 electrode channels per band, spectrograms
    corresponding to each of the 2 * 16 = 32 channels are normalized
    independently using `nn.BatchNorm2d` such that stats are computed
    over (N, freq, time) slices.

    Args:
        channels (int): Total number of electrode channels across bands
            such that the normalization statistics are calculated per channel.
            Should be equal to num_bands * electrode_chanels.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels

        self.batch_norm = nn.BatchNorm2d(channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T, N, bands, C, freq = inputs.shape  # (T, N, bands=2, C=16, freq)
        assert self.channels == bands * C

        x = inputs.movedim(0, -1)  # (N, bands=2, C=16, freq, T)
        x = x.reshape(N, bands * C, freq, T)
        x = self.batch_norm(x)
        x = x.reshape(N, bands, C, freq, T)
        return x.movedim(-1, 0)  # (T, N, bands=2, C=16, freq)


class RotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that takes an input tensor of shape
    (T, N, electrode_channels, ...) corresponding to a single band, applies
    an MLP after shifting/rotating the electrodes for each positional offset
    in ``offsets``, and pools over all the outputs.

    Returns a tensor of shape (T, N, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input of
            shape (T, N, C, ...), this should be equal to C * ... (that is,
            the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
    ) -> None:
        super().__init__()

        assert len(mlp_features) > 0
        mlp: list[nn.Module] = []
        for out_features in mlp_features:
            mlp.extend(
                [
                    nn.Linear(in_features, out_features),
                    nn.ReLU(),
                ]
            )
            in_features = out_features
        self.mlp = nn.Sequential(*mlp)

        assert pooling in {"max", "mean"}, f"Unsupported pooling: {pooling}"
        self.pooling = pooling

        self.offsets = offsets if len(offsets) > 0 else (0,)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # (T, N, C, ...)

        # Create a new dim for band rotation augmentation with each entry
        # corresponding to the original tensor with its electrode channels
        # shifted by one of ``offsets``:
        # (T, N, C, ...) -> (T, N, rotation, C, ...)
        x = torch.stack([x.roll(offset, dims=2) for offset in self.offsets], dim=2)

        # Flatten features and pass through MLP:
        # (T, N, rotation, C, ...) -> (T, N, rotation, mlp_features[-1])
        x = self.mlp(x.flatten(start_dim=3))

        # Pool over rotations:
        # (T, N, rotation, mlp_features[-1]) -> (T, N, mlp_features[-1])
        if self.pooling == "max":
            return x.max(dim=2).values
        else:
            return x.mean(dim=2)


class MultiBandRotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that applies a separate instance of
    `RotationInvariantMLP` per band for inputs of shape
    (T, N, num_bands, electrode_channels, ...).

    Returns a tensor of shape (T, N, num_bands, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input
            of shape (T, N, num_bands, C, ...), this should be equal to
            C * ... (that is, the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
        num_bands (int): ``num_bands`` for an input of shape
            (T, N, num_bands, C, ...). (default: 2)
        stack_dim (int): The dimension along which the left and right data
            are stacked. (default: 2)
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
        num_bands: int = 2,
        stack_dim: int = 2,
    ) -> None:
        super().__init__()
        self.num_bands = num_bands
        self.stack_dim = stack_dim

        # One MLP per band
        self.mlps = nn.ModuleList(
            [
                RotationInvariantMLP(
                    in_features=in_features,
                    mlp_features=mlp_features,
                    pooling=pooling,
                    offsets=offsets,
                )
                for _ in range(num_bands)
            ]
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        assert inputs.shape[self.stack_dim] == self.num_bands

        inputs_per_band = inputs.unbind(self.stack_dim)
        outputs_per_band = [
            mlp(_input) for mlp, _input in zip(self.mlps, inputs_per_band)
        ]
        return torch.stack(outputs_per_band, dim=self.stack_dim)


class BiLSTMEncoder(nn.Module):
    """Encode time-major features with one bidirectional LSTM layer."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )

    def forward(
        self, inputs: torch.Tensor, input_lengths: torch.Tensor | None = None
    ) -> torch.Tensor:

        # if input_lengths is None, pass it directly to nn.LSTM
        if input_lengths is None:
            outputs, state = self.lstm(inputs)
            hidden_state, cell_state = state
            return outputs

        # if input_lengths is provided, pack the input
        packed = pack_padded_sequence(inputs, input_lengths.cpu(), enforce_sorted=False)

        # Pass the packed input into LSTM
        outputs, state = self.lstm(packed)
        hidden_state, cell_state = state

        # Pad the output
        outputs, output_lengths = pad_packed_sequence(
            outputs, total_length=inputs.size(0)
        )

        return outputs


class SinusoidalPositionalEncoding(nn.Module):
    """Adds the fixed sinusoidal position encodings of "Attention Is All You
    Need, Vaswani et al" (https://arxiv.org/abs/1706.03762) to time-first
    inputs of shape (T, N, d_model).

    Args:
        d_model (int): Feature dimension of the inputs. Must be even.
        max_len (int): Longest sequence the encodings are precomputed for.
    """

    def __init__(self, d_model: int, max_len: int) -> None:
        super().__init__()
        assert d_model % 2 == 0, "d_model must be even for sinusoidal encodings"

        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10_000.0) / d_model)
        )
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        # Not stored in checkpoints since it is fully determined by the args.
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T = inputs.shape[0]  # (T, N, d_model)
        if T > self.pe.shape[0]:
            raise ValueError(
                f"Sequence length {T} exceeds max_len {self.pe.shape[0]} "
                "of the position encodings"
            )
        return inputs + self.pe[:T].to(inputs.dtype)


class TransformerEncoder(nn.Module):
    """Encode time-major features with a stack of pre-norm Transformer encoder
    layers (multi-head self-attention + feed-forward, Vaswani et al).

    Inputs of shape (T, N, input_size) are projected to ``d_model`` features
    and given sinusoidal position encodings. Frames at or beyond each batch
    entry's length are padding and are excluded from attention through a key
    padding mask. Returns a tensor of shape (T, N, d_model).

    Self-attention cost grows quadratically with sequence length, so inputs
    longer than ``chunk_length`` frames (such as entire sessions at test time)
    are encoded in overlapping chunks: each chunk outputs its central
    ``chunk_length - 2 * chunk_context`` frames and sees up to
    ``chunk_context`` extra frames on each side as context. Training and
    validation windows are shorter than ``chunk_length`` by default, so they
    are encoded in one piece.

    Args:
        input_size (int): Feature dimension of the inputs.
        d_model (int): Feature dimension inside the Transformer layers.
        nhead (int): Number of attention heads. Must divide ``d_model``.
        num_layers (int): Number of Transformer encoder layers.
        dim_feedforward (int): Hidden size of each feed-forward block.
        dropout (float): Dropout after the position encodings and inside the
            Transformer layers. (default: 0.1)
        chunk_length (int): Longest sequence encoded in one piece, which is
            also the longest the position encodings cover. (default: 500)
        chunk_context (int): Context frames on each side of a chunk.
            (default: 100)
    """

    def __init__(
        self,
        input_size: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        chunk_length: int = 500,
        chunk_context: int = 100,
    ) -> None:
        super().__init__()
        assert chunk_context >= 0
        assert (
            chunk_length > 2 * chunk_context
        ), "chunk_length must be greater than 2 * chunk_context"
        self.chunk_length = chunk_length
        self.chunk_context = chunk_context

        self.input_proj = nn.Linear(input_size, d_model)
        self.pos_encoding = SinusoidalPositionalEncoding(d_model, max_len=chunk_length)
        self.dropout = nn.Dropout(dropout)

        # Pre-norm layers (norm_first) train stably without a tailored
        # learning rate warmup; they need a final LayerNorm on the output.
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            norm_first=True,
        )
        self.layers = nn.TransformerEncoder(
            layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )

    def _encode(
        self, inputs: torch.Tensor, padding_mask: torch.Tensor | None
    ) -> torch.Tensor:
        if padding_mask is not None:
            # A batch entry whose frames are all padding would get NaN
            # attention weights (softmax over no keys). Its outputs are
            # ignored downstream, so let it attend to its padded frames.
            all_padding = padding_mask.all(dim=1, keepdim=True)  # (N, 1)
            padding_mask = padding_mask & ~all_padding

        x = self.input_proj(inputs)  # (T, N, d_model)
        x = self.dropout(self.pos_encoding(x))
        return self.layers(x, src_key_padding_mask=padding_mask)

    def forward(
        self, inputs: torch.Tensor, input_lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        T = inputs.shape[0]  # (T, N, input_size)

        padding_mask = None  # (N, T), True for padded frames
        if input_lengths is not None:
            steps = torch.arange(T, device=inputs.device)
            padding_mask = steps[None, :] >= input_lengths.to(inputs.device)[:, None]

        if T <= self.chunk_length:
            return self._encode(inputs, padding_mask)

        hop = self.chunk_length - 2 * self.chunk_context
        outputs = []
        for start in range(0, T, hop):
            end = min(start + hop, T)
            context_start = max(start - self.chunk_context, 0)
            context_end = min(end + self.chunk_context, T)
            chunk_mask = (
                padding_mask[:, context_start:context_end]
                if padding_mask is not None
                else None
            )
            encoded = self._encode(inputs[context_start:context_end], chunk_mask)
            outputs.append(encoded[start - context_start : end - context_start])
        return torch.cat(outputs, dim=0)  # (T, N, d_model)


class TDSConv2dBlock(nn.Module):
    """A 2D temporal convolution block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        channels (int): Number of input and output channels. For an input of
            shape (T, N, num_features), the invariant we want is
            channels * width = num_features.
        width (int): Input width. For an input of shape (T, N, num_features),
            the invariant we want is channels * width = num_features.
        kernel_width (int): The kernel size of the temporal convolution.
    """

    def __init__(self, channels: int, width: int, kernel_width: int) -> None:
        super().__init__()
        self.channels = channels
        self.width = width

        self.conv2d = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=(1, kernel_width),
        )
        self.relu = nn.ReLU()
        self.layer_norm = nn.LayerNorm(channels * width)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T_in, N, C = inputs.shape  # TNC

        # TNC -> NCT -> NcwT
        x = inputs.movedim(0, -1).reshape(N, self.channels, self.width, T_in)
        x = self.conv2d(x)
        x = self.relu(x)
        x = x.reshape(N, C, -1).movedim(-1, 0)  # NcwT -> NCT -> TNC

        # Skip connection after downsampling
        T_out = x.shape[0]
        x = x + inputs[-T_out:]

        # Layer norm over C
        return self.layer_norm(x)  # TNC


class TDSFullyConnectedBlock(nn.Module):
    """A fully connected block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
    """

    def __init__(self, num_features: int) -> None:
        super().__init__()

        self.fc_block = nn.Sequential(
            nn.Linear(num_features, num_features),
            nn.ReLU(),
            nn.Linear(num_features, num_features),
        )
        self.layer_norm = nn.LayerNorm(num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # TNC
        x = self.fc_block(x)
        x = x + inputs
        return self.layer_norm(x)  # TNC


class TDSConvEncoder(nn.Module):
    """A time depth-separable convolutional encoder composing a sequence
    of `TDSConv2dBlock` and `TDSFullyConnectedBlock` as per
    "Sequence-to-Sequence Speech Recognition with Time-Depth Separable
    Convolutions, Hannun et al" (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
        block_channels (list): A list of integers indicating the number
            of channels per `TDSConv2dBlock`.
        kernel_width (int): The kernel size of the temporal convolutions.
    """

    def __init__(
        self,
        num_features: int,
        block_channels: Sequence[int] = (24, 24, 24, 24),
        kernel_width: int = 32,
    ) -> None:
        super().__init__()

        assert len(block_channels) > 0
        tds_conv_blocks: list[nn.Module] = []
        for channels in block_channels:
            assert (
                num_features % channels == 0
            ), "block_channels must evenly divide num_features"
            tds_conv_blocks.extend(
                [
                    TDSConv2dBlock(channels, num_features // channels, kernel_width),
                    TDSFullyConnectedBlock(num_features),
                ]
            )
        self.tds_conv_blocks = nn.Sequential(*tds_conv_blocks)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.tds_conv_blocks(inputs)  # (T, N, num_features)
