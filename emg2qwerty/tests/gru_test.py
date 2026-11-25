import pytest
import pytorch_lightning as pl
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from pathlib import Path

from emg2qwerty.gru import BiGRUEncoder, GRUCTCModule


def test_packing_ignores_padded_tail():
    torch.manual_seed(0)
    encoder = BiGRUEncoder(5, 4, num_layers=2).eval()
    inputs = torch.randn(9, 2, 5)
    lengths = torch.tensor([9, 5])
    expected = encoder(inputs, lengths)
    changed = inputs.clone()
    changed[5:, 1] = 1000
    torch.testing.assert_close(encoder(changed, lengths), expected)
    torch.testing.assert_close(encoder(inputs[:5, 1:2]), expected[:5, 1:2])
    with pytest.raises(ValueError):
        encoder(inputs, torch.tensor([9, 0]))


@pytest.mark.parametrize('name', ['bigru_ctc', 'tds_bigru_ctc'])
def test_config_ctc_backward_and_checkpoint(name, tmp_path):
    torch.set_num_threads(2)
    config_dir = str(Path(__file__).resolve().parents[2] / 'config')
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name='base', overrides=[f'model={name}'])
    model = instantiate(
        cfg.module, optimizer=cfg.optimizer, lr_scheduler=cfg.lr_scheduler,
        decoder=cfg.decoder, _recursive_=False,
    )
    inputs = torch.randn(140, 2, 2, 16, 33)
    lengths = torch.tensor([140, 135])
    output = model(inputs, lengths)
    reduction = 124 if name == 'tds_bigru_ctc' else 0
    assert output.shape[:2] == (140 - reduction, 2)
    torch.testing.assert_close(output.exp().sum(-1), torch.ones_like(output[..., 0]))
    blank = model.ctc_loss.blank
    label = next(i for i in range(output.size(-1)) if i != blank)
    loss = model.ctc_loss(
        output, torch.full((2, 1), label, dtype=torch.long),
        lengths - reduction, torch.ones(2, dtype=torch.long),
    )
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    model.eval()
    with torch.no_grad():
        expected = model(inputs, lengths)
    checkpoint = tmp_path / 'model.ckpt'
    torch.save({
        'state_dict': model.state_dict(),
        'hyper_parameters': dict(model.hparams),
        'pytorch-lightning_version': pl.__version__,
    }, checkpoint)
    restored = GRUCTCModule.load_from_checkpoint(checkpoint).eval()
    with torch.no_grad():
        torch.testing.assert_close(restored(inputs, lengths), expected)
