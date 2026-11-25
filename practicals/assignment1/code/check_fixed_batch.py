#created by me
from contextlib import nullcontext

import torch

from model import Config, GPT
from train import make_targets, train_step

torch.manual_seed(0)
torch.set_num_threads(2)

config = Config(vocab_size=32, context=8, layers=1, heads=2, width=16)
model = GPT(config)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

windows = torch.tensor([
    [1, 2, 3, 4, 5, 6, 7, 8, 9],
    [10, 11, 12, 13, 14, 15, 16, 17, 18],
])
x, y = make_targets(windows)

for step in range(1, 101):
    loss, grad_norm = train_step(model, optimizer, x, y, nullcontext())
    if step in (1, 50, 100):
        print(f"Update {step}: loss = {loss:.4f}")