import torch
from omegaconf import OmegaConf

from emg2qwerty.charset import charset
from emg2qwerty.lightning import TDSTransformerCTCModule
from emg2qwerty.modules import TransformerEncoder


INPUT_SIZE = 12
D_MODEL = 16


def _encoder(chunk_length: int = 40, chunk_context: int = 10) -> TransformerEncoder:
    torch.manual_seed(0)
    encoder = TransformerEncoder(
        input_size=INPUT_SIZE,
        d_model=D_MODEL,
        nhead=2,
        num_layers=2,
        dim_feedforward=32,
        dropout=0.0,
        chunk_length=chunk_length,
        chunk_context=chunk_context,
    )
    return encoder.eval()


def test_padding_does_not_change_valid_outputs():
    encoder = _encoder(chunk_length=64, chunk_context=16)
    T = 30
    inputs = torch.randn(T, 1, INPUT_SIZE)
    padded = torch.cat([inputs, 100 * torch.randn(10, 1, INPUT_SIZE)])

    with torch.no_grad():
        expected = encoder(inputs, torch.tensor([T]))
        actual = encoder(padded, torch.tensor([T]))

    torch.testing.assert_close(actual[:T], expected)


def test_long_inputs_are_encoded_in_overlapping_chunks():
    encoder = _encoder(chunk_length=40, chunk_context=10)  # 20 frames kept per chunk
    T = 95
    inputs = torch.randn(T, 2, INPUT_SIZE)

    with torch.no_grad():
        outputs = encoder(inputs)
        assert outputs.shape == (T, 2, D_MODEL)
        for start in range(0, T, 20):
            end = min(start + 20, T)
            lo, hi = max(start - 10, 0), min(end + 10, T)
            expected = encoder(inputs[lo:hi])  # Short enough for a single chunk
            torch.testing.assert_close(
                outputs[start:end], expected[start - lo : end - lo]
            )


def test_chunks_of_padding_stay_finite_with_finite_gradients():
    encoder = _encoder(chunk_length=40, chunk_context=10).train()
    T = 100
    inputs = torch.randn(T, 2, INPUT_SIZE, requires_grad=True)
    lengths = torch.tensor([T, 5])  # Most chunks of entry 1 are all padding

    outputs = encoder(inputs, lengths)
    assert torch.isfinite(outputs).all()

    (outputs[:, 0].sum() + outputs[:5, 1].sum()).backward()
    assert torch.isfinite(inputs.grad).all()
    for param in encoder.parameters():
        assert param.grad is None or torch.isfinite(param.grad).all()


def test_tds_transformer_module_outputs_log_probs():
    module = TDSTransformerCTCModule(
        in_features=528,
        mlp_features=[384],
        block_channels=[24, 24, 24, 24],
        kernel_width=32,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.1,
        optimizer=OmegaConf.create({"_target_": "torch.optim.Adam", "lr": 1e-3}),
        lr_scheduler=OmegaConf.create({}),
        decoder=OmegaConf.create({"_target_": "emg2qwerty.decoder.CTCGreedyDecoder"}),
        chunk_length=100,
        chunk_context=20,
        skip_connection=True,
    ).eval()

    T, N = 400, 2  # Longer than chunk_length after the TDS encoder
    inputs = torch.randn(T, N, 2, 16, 33)
    input_lengths = torch.tensor([T, 300])

    with torch.no_grad():
        emissions = module(inputs, input_lengths)

    T_out = T - 4 * (32 - 1)  # Each TDS conv block trims kernel_width - 1 frames
    assert emissions.shape == (T_out, N, charset().num_classes)
    torch.testing.assert_close(emissions.exp().sum(dim=-1), torch.ones(T_out, N))
