# Assignment 1 defence practice

Run the PowerShell examples from `practicals`. The tiny examples use the course virtual environment and CPU.

## 1. Explain the split and next-token targets

The split assigns whole documents by a seeded SHA-256 hash. The allocator hashes the ASCII seed, a NUL byte and the UTF-8 document, then compares the first 64 bits with the validation threshold. The saved split used seed 0 and a 1% validation target. The laptop subsets come from their corresponding full splits, and the audit found zero exact train/validation overlap. The 4,096-entry byte-level BPE tokenizer was fit on a sample of training documents and reused for validation and both models.

| Prepared data | Training documents | Validation documents | Training token IDs | Validation token IDs |
| --- | ---: | ---: | ---: | ---: |
| Laptop | 719 | 21 | 600,109 | 17,227 |
| Full | 535,601 | 5,440 | 456,968,855 | 4,507,188 |

The encoder starts each binary stream with the end token and appends one after each document. Training draws a contiguous window of length `T+1`. The window `[[1, 2, 3, 4]]` gives inputs `[[1, 2, 3]]` and targets `[[2, 3, 4]]`. At the second position, the model sees tokens 1 and 2 and predicts token 3. Causal attention blocks later positions. The loader constructs the shifted labels before the model computes its loss. [Split and encoding code](code/helpers/data.py) · [Training code](code/train.py)

The saved tokenizer turns `A small bird landed.` into `[636, 2359, 66, 2260, 1499, 310, 14]` with one ID per byte piece, then decodes back to the same sentence.

## 2. Explain a test and recreate the bug

The attention test changes only the third token in a three-token sequence. In both passes the first two outputs must match because their causal attention has no access to the third token. This fixture catches leakage from the changed third token into the first two outputs. A self-only mask would also pass. The two other tests check exact next-token IDs and the exact loss with one ignored target. [Student tests](tests/test_student.py) · [Test explanations](test-notes.md)

The replay below omits the mask inside a Python process. The buggy test failed with 8 of 8 elements differing and a maximum absolute difference of 0.7434083. A separate invocation with the checked-in mask passed. The saved demonstration contains the original failure and passing output. [Saved bug demonstration](bug-demo.md)

```powershell
@'
from pathlib import Path
import sys

import pytest

code = Path("assignment1/code").resolve()
sys.path.insert(0, str(code))

import model

source_path = code / "model.py"
source = source_path.read_text(encoding="utf-8")
mask = '        scores = scores.masked_fill(future, float("-inf"))'
assert source.count(mask) == 1
buggy_source = source.replace(mask, "        # Causal mask intentionally omitted", 1)
exec(compile(buggy_source, source_path, "exec"), vars(model))

status = pytest.main(["-q", "-p", "no:cacheprovider",
                      "assignment1/tests/test_student.py::test_attention_ignores_future"])
assert status == pytest.ExitCode.TESTS_FAILED, status
'@ | .\.venv\Scripts\python.exe -B -

.\.venv\Scripts\python.exe -B -m pytest assignment1/tests/test_student.py::test_attention_ignores_future -q -p no:cacheprovider
```

## 3. Run one optimizer update

The demo uses one sequence, three positions and a vocabulary of five IDs. The model returns `[1, 3, 5]` logits. Each row scores the five possible next IDs. Cross-entropy averages the negative log probability of the correct target at each position. Before the update, the target probabilities were 0.195981, 0.198322 and 0.208675, giving a mean loss of 1.604859. A forward pass on the same batch after the update gave 1.564592.

```text
           token 0    token 1    token 2    token 3    token 4
Before 0  -0.085573   0.135211  -0.031212   0.009936  -0.101235
Before 1  -0.050793  -0.033264   0.148112   0.021460   0.051244
Before 2  -0.093143   0.019790   0.042383   0.082135   0.068240
After  0  -0.120438   0.130801   0.001769  -0.005667  -0.119712
After  1  -0.097381  -0.012816   0.138567   0.036459   0.039156
After  2  -0.094232  -0.015544   0.065186   0.077106   0.139453
```

| Point in the demo | Tied embedding weight `[1, 0]` | Gradient at that index |
| --- | ---: | ---: |
| Before backward | -0.030234901 | `None` |
| After backward | -0.030234901 | +0.101166680 |
| After clipping, before AdamW | -0.030234901 | +0.036709070 |
| After AdamW | -0.033225831 | +0.036709070 retained in `.grad` |
| Fresh gradient at updated weights | -0.033225831 | -0.045890749 from `autograd.grad` |

```powershell
@'
from contextlib import nullcontext
import sys
import torch

sys.path.insert(0, 'assignment1/code')
from model import Config, GPT
from train import make_targets, train_step

torch.manual_seed(0)
torch.set_num_threads(1)
model = GPT(Config(vocab_size=5, context=3, layers=1, heads=2, width=8)).cpu()
optimizer = torch.optim.AdamW([
    {'params': [p for p in model.parameters() if p.ndim >= 2], 'weight_decay': 0.1},
    {'params': [p for p in model.parameters() if p.ndim < 2], 'weight_decay': 0.0},
], lr=0.003, betas=(0.9, 0.95))
window = torch.tensor([[1, 2, 3, 4]], device='cpu')
inputs, targets = make_targets(window)
weight = model.embedding.weight
index = (1, 0)
print('window =', window.tolist())
print('inputs =', inputs.tolist(), 'targets =', targets.tolist())
print('weight before backward =', weight[index].item(), 'grad =', weight.grad)
with torch.no_grad():
    logits, loss = model(inputs, targets)
    target_probs = logits.softmax(dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    print('logits shape =', list(logits.shape))
    print('logits before =', [[round(score, 6) for score in row] for row in logits[0].tolist()])
    print('target probabilities =', [round(p, 6) for p in target_probs[0].tolist()])
    print('cross-entropy before =', loss.item())

def show_raw_gradient(gradient):
    print('unclipped gradient =', gradient[index].item())

def show_before_step(opt, args, kwargs):
    print('pre-step weight =', weight[index].item(), 'clipped gradient =', weight.grad[index].item())

backward_hook = weight.register_hook(show_raw_gradient)
step_hook = optimizer.register_step_pre_hook(show_before_step)
loss_before, grad_norm = train_step(model, optimizer, inputs, targets, nullcontext())
backward_hook.remove()
step_hook.remove()
print('returned loss =', loss_before, 'pre-clip total gradient norm =', grad_norm)
print('post-step weight =', weight[index].item(), 'retained gradient =', weight.grad[index].item())
new_logits, new_loss = model(inputs, targets)
fresh_grad, = torch.autograd.grad(new_loss, weight)
print('logits after =', [[round(score, 6) for score in row] for row in new_logits[0].tolist()])
print('cross-entropy after =', new_loss.item())
print('fresh gradient at updated parameters =', fresh_grad[index].item())
'@ | .\.venv\Scripts\python.exe -B -
```

## 4. Explain clearing, clipping and AdamW

PyTorch accumulates gradients in `.grad`. Setting them to `None` at the start gives the new batch a fresh slot. Backpropagation computes the gradients, and the global norm before clipping was 2.755903. The trainer scales every gradient by about `1 / 2.755903` so their combined norm is at most 1.0. The tracked gradient fell from +0.101167 to +0.036709. AdamW uses bias-corrected running averages of the gradients and squared gradients to scale each update. Its separate weight decay pulls matrix weights toward zero. The positive tracked gradient moved the weight downward by about 0.003 on the first step, while decay nudged it toward zero by about 0.000009. `optimizer.step()` leaves the clipped gradient buffer in place until the next clearing call. The fresh gradient above was calculated without another optimizer step. [Optimizer update](code/train.py)

## 5. Explain the ablation

The only change was the gate activation in `activation(gate(h)) * up(h)`. GELU changes the gate's values and derivatives while keeping the model shape and count fixed. The saved runs match on seed, tokenizer, data, initial weights and training settings apart from the activation. Each ran for 500 steps and 512,000 training token positions. SiLU led slightly at step 100, then GELU led at steps 200 through 500. The best validation results were 2.637431 BPB for SiLU and 2.589395 for GELU, a difference of about 0.0480 BPB at step 500. This evidence covers one matched laptop pair. The final GSC result is pending.

BPB is total validation negative log-likelihood divided by the number of UTF-8 text bytes and by `ln(2)`. End tokens contribute loss and zero text bytes. Logged run time was 66.61 s for SiLU and 79.04 s for GELU. The repeated SiLU run logged 72.59 s with the same losses, so timing varied across runs. [Model code](code/model.py) · [Comparison plot](../runs/laptop-comparison.png)

## Verification log

```powershell
.\.venv\Scripts\python.exe -m pytest assignment1/tests -q
.\.venv\Scripts\python.exe -B assignment1/code/check_fixed_batch.py
.\.venv\Scripts\python.exe -B -X utf8 assignment1/code/tools.py tokenize --tokenizer runs/laptop-baseline/tokenizer.json --text 'A small bird landed.'
```

All seven tests passed. Pytest reported an access warning when it tried to write its optional cache. The fixed-batch loss fell from 3.5086 at update 1 to 0.0472 at update 50 and 0.0078 at update 100. The run audit used the course checkpoint checker to compare each best checkpoint with its tokenizer, metadata and saved source hashes. The best and last checkpoints matched within each run. The saved source of both laptop runs loaded its checkpoint and generated on CPU using the commands in the README. An in-memory render of the course plotter output matched the existing chart byte for byte. [Local README](README.md)

<details>
<summary>Read-only data audit command</summary>

The audit checked tokenizer provenance, text split hashes and membership, subset nesting, both prepared binary datasets and the saved laptop runs' data hashes.

```powershell
@'
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

root = Path('data/a1')
sys.path.insert(0, str(Path('assignment1/code').resolve()))
from helpers.data import iter_documents, sha256, validation_member
from helpers.infrastructure import load_data
from helpers.tokenizer import Tokenizer

splits = root / 'splits'
manifest_path = splits / 'split.json'
manifest = json.loads(manifest_path.read_bytes())
split_hash = sha256(manifest_path)
tokenizer_path = root / 'tokenizer/tokenizer.json'
tokenizer_metadata = json.loads((tokenizer_path.parent / 'tokenizer-meta.json').read_bytes())
tokenizer_hash = sha256(tokenizer_path)
assert tokenizer_hash == tokenizer_metadata['tokenizer_sha256']
assert tokenizer_metadata['document_split']['sha256'] == split_hash
assert tokenizer_metadata['source']['sha256'] == sha256(splits / 'train.txt')
tokenizer = Tokenizer.from_file(tokenizer_path)
assert tokenizer.get_vocab_size() == 4096
assert tokenizer.eot_id == 0
assert tokenizer.decode(tokenizer.encode('A small bird landed.').ids) == 'A small bird landed.'

documents = {}
for label, entry in manifest['splits'].items():
    split_path = splits / (label.replace('_', '-') + '.txt')
    assert sha256(split_path) == entry['sha256'], label
    record = set()
    for text in iter_documents(split_path):
        raw = text.encode('utf-8')
        record.add(hashlib.sha256(raw).digest())
        assert validation_member(text, manifest['seed'], manifest['val_fraction']) == label.endswith('val'), label
    assert len(record) == entry['documents'], (label, entry)
    documents[label] = record
assert not (documents['train'] & documents['val'])
assert documents['laptop_train'] <= documents['train']
assert documents['laptop_val'] <= documents['val']
print('Split', json.dumps({
    'seed': manifest['seed'], 'val_fraction': manifest['val_fraction'],
    'duplicates_removed': manifest['duplicates_removed'],
    'counts': {name: len(hashes) for name, hashes in documents.items()},
    'train_val_overlap': 0,
}))
for name in ('laptop', 'final'):
    folder = root / name
    metadata, arrays, _ = load_data(folder)
    assert metadata['files']['tokenizer.json'] == tokenizer_hash
    assert metadata['document_split']['sha256'] == split_hash
    for name2 in ('train', 'val'):
        expected_count = len(documents[f'laptop_{name2}' if name == 'laptop' else name2])
        ids = arrays[name2]
        assert len(ids) == metadata[name2]['tokens'] and metadata[name2]['documents'] == expected_count
        assert int(ids[0]) == int(ids[-1]) == tokenizer.eot_id
    if name == 'laptop':
        for run in ('laptop-baseline', 'laptop-gelu'):
            assert sha256(folder / 'meta.json') == sha256(Path('runs') / run / 'data-meta.json')
    print(name, json.dumps({split: metadata[split] for split in ('train', 'val')}))
print('Tokenizer', tokenizer.get_vocab_size(), 'EOT', tokenizer.eot_id, tokenizer_hash)
'@ | .\.venv\Scripts\python.exe -B -
```

</details>
