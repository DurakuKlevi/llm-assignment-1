from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from model import Attention, Config, GPT
from train import make_targets


def test_attention_ignores_future():
    torch.manual_seed(0)
    attention = Attention(Config(vocab_size=32, context=3, heads=2, width=4))

    original = torch.randn(1, 3, 4)
    changed = original.clone()
    changed[:, 2, :] += 5.0

    cos = torch.ones(3, 1)
    sin = torch.zeros(3, 1)
    before = attention(original, cos, sin)
    after = attention(changed, cos, sin)
    torch.testing.assert_close(before[:, :2, :], after[:, :2, :])

def test_make_targets_aligns_values():
    windows = torch.tensor([[5, 8, 6, 2], [10, 20, 30, 40]])
    inputs, targets = make_targets(windows)

    assert torch.equal(inputs, torch.tensor([[5, 8, 6], [10, 20, 30]]))
    assert torch.equal(targets, torch.tensor([[8, 6, 2], [20, 30, 40]]))

def test_loss_ignores_masked_target():
    torch.manual_seed(0)
    config = Config(vocab_size=16, context=2, layers=1, heads=2, width=4)
    model = GPT(config)

    ids = torch.tensor([[4, 6]])
    targets = torch.tensor([[6, -100]])
    logits, loss = model(ids, targets)

    log_probs = torch.log_softmax(logits[0, 0].float(), dim=-1)
    expected_loss = -log_probs[6]
    torch.testing.assert_close(loss, expected_loss)