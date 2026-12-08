"""Replay the Assignment 1 laptop checks from VS Code or PowerShell."""
import argparse
from contextlib import nullcontext
from io import BytesIO
import hashlib
import json
from pathlib import Path
from runpy import run_path
import sys
from unittest.mock import patch


ASSIGNMENT = Path(__file__).resolve().parent
PRACTICALS = ASSIGNMENT.parent
CODE = ASSIGNMENT / "code"
RUNS = PRACTICALS / "runs"
LAPTOP_RUNS = (RUNS / "laptop-baseline", RUNS / "laptop-gelu")
sys.path.insert(0, str(CODE))


def check_cpu():
    import numpy as np
    import torch

    x = torch.tensor([2.0], requires_grad=True)
    x.square().sum().backward()
    assert x.grad.item() == 4.0
    print("Python:", sys.executable)
    print("PyTorch:", torch.__version__)
    print("NumPy:", np.__version__)
    print("Gradient:", x.grad.item())


def check_data():
    from helpers.data import iter_documents, sha256, validation_member
    from helpers.infrastructure import load_data
    from helpers.tokenizer import Tokenizer

    data = PRACTICALS / "data" / "a1"
    splits = data / "splits"
    split_file = splits / "split.json"
    manifest = json.loads(split_file.read_bytes())
    split_hash = sha256(split_file)
    split_entries = manifest["splits"]
    tokenizer_path = data / "tokenizer" / "tokenizer.json"
    tokenizer_meta = json.loads(tokenizer_path.with_name("tokenizer-meta.json").read_bytes())
    tokenizer_hash = sha256(tokenizer_path)
    assert tokenizer_hash == tokenizer_meta["tokenizer_sha256"], "Tokenizer checksum changed"
    assert split_hash == tokenizer_meta["document_split"]["sha256"], "Tokenizer split changed"
    assert tokenizer_meta["source"]["sha256"] == split_entries["train"]["sha256"]
    tokenizer = Tokenizer.from_file(tokenizer_path)
    assert tokenizer.get_vocab_size() == 4096 and tokenizer.eot_id == 0
    sample = "A small bird landed."
    assert tokenizer.decode(tokenizer.encode(sample).ids) == sample
    print("Tokenizer:", tokenizer.get_vocab_size(), "EOT:", tokenizer.eot_id, tokenizer_hash, flush=True)

    documents = {}
    for label, entry in split_entries.items():
        split_path = splits / (label.replace("_", "-") + ".txt")
        assert sha256(split_path) == entry["sha256"], f"Checksum changed for {label}"
        hashes = set()
        for text in iter_documents(split_path):
            hashes.add(hashlib.sha256(text.encode("utf-8")).digest())
            is_validation = validation_member(text, manifest["seed"], manifest["val_fraction"])
            assert is_validation == label.endswith("val"), f"Incorrect split membership in {label}"
        assert len(hashes) == entry["documents"], f"Document count changed for {label}"
        documents[label] = hashes
    assert not documents["train"] & documents["val"], "Train and validation overlap"
    assert documents["laptop_train"] <= documents["train"]
    assert documents["laptop_val"] <= documents["val"]
    print("Split:", json.dumps({
        "seed": manifest["seed"],
        "val_fraction": manifest["val_fraction"],
        "duplicates_removed": manifest["duplicates_removed"],
        "counts": {name: len(hashes) for name, hashes in documents.items()},
        "train_val_overlap": 0,
    }), flush=True)

    for name in ("laptop", "final"):
        folder = data / name
        metadata, arrays, _ = load_data(folder)
        assert metadata["files"]["tokenizer.json"] == tokenizer_hash
        assert metadata["document_split"]["sha256"] == split_hash
        for split, source_key in (("train", "source"), ("val", "val_source")):
            label = f"laptop_{split}" if name == "laptop" else split
            ids = arrays[split]
            assert metadata[source_key]["sha256"] == split_entries[label]["sha256"]
            assert metadata[split]["documents"] == len(documents[label])
            assert metadata[split]["tokens"] == len(ids)
            assert int(ids[0]) == int(ids[-1]) == tokenizer.eot_id
        if name == "laptop":
            for run in LAPTOP_RUNS:
                assert sha256(folder / "meta.json") == sha256(run / "data-meta.json")
        print(name, json.dumps({split: metadata[split] for split in ("train", "val")}), flush=True)


def check_laptop_runs():
    import torch
    from matplotlib.figure import Figure

    from helpers import plot_runs
    from helpers.submission import checkpoint_checks, smoke

    comparable_settings = []
    environments = []
    tokenizers = []
    for folder, activation in zip(LAPTOP_RUNS, ("silu", "gelu")):
        best_checkpoint = checkpoint_checks(folder)
        last_checkpoint = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
        run = json.loads((folder / "run.json").read_bytes())
        rows = plot_runs.read_metrics(folder)
        training = run["training"]
        final = rows[-1]
        validation = [row for row in rows if "val_bpb" in row]
        best = min(validation, key=lambda row: row["val_bpb"])
        assert run["model"]["activation"] == training["activation"] == activation
        assert final["step"] == last_checkpoint["step"] == training["steps"]
        assert final["tokens"] == training["steps"] * training["batch_size"] * training["context"]
        assert best["step"] == best_checkpoint["step"]
        for key in best_checkpoint.keys() - {"model", "step"}:
            assert last_checkpoint[key] == best_checkpoint[key], key
        assert last_checkpoint["model"].keys() == best_checkpoint["model"].keys()
        for name, tensor in last_checkpoint["model"].items():
            assert torch.isfinite(tensor).all(), name
            if best_checkpoint["step"] == last_checkpoint["step"]:
                assert torch.equal(tensor, best_checkpoint["model"][name]), name

        del run["training"]["activation"]
        del run["model"]["activation"]
        comparable_settings.append(run)
        environments.append((folder / "environment.txt").read_bytes())
        tokenizers.append((folder / "tokenizer.json").read_bytes())
        sample = smoke(folder)
        print(f"{folder.name}: {final['step']} steps, {final['tokens']:,} tokens, "
              f"best BPB {best['val_bpb']:.6f} at step {best['step']}, {final['seconds']:.2f} s")
        print("CPU checkpoint check:", sample)
    assert comparable_settings[0] == comparable_settings[1], "Run settings differ beyond the activation"
    assert environments[0] == environments[1], "Run environments differ"
    assert tokenizers[0] == tokenizers[1], "Run tokenizers differ"

    chart = RUNS / "laptop-comparison.png"
    original_savefig = Figure.savefig
    with BytesIO() as output:
        def save_in_memory(figure, _path, **options):
            original_savefig(figure, output, format="png", **options)

        arguments = ["plot-runs", *(str(folder) for folder in LAPTOP_RUNS), "--out", str(chart)]
        with patch.object(sys, "argv", arguments), patch.object(Figure, "savefig", save_in_memory):
            plot_runs.main()
        assert output.getvalue() == chart.read_bytes(), "Regenerated chart differs from the saved PNG"
    print("Saved comparison matches the regenerated chart byte for byte.")


def replay_mask_bug():
    import model

    test_file = ASSIGNMENT / "tests" / "test_student.py"
    test = run_path(str(test_file))["test_attention_ignores_future"]
    source_path = CODE / "model.py"
    source = source_path.read_text(encoding="utf-8")
    mask = '        scores = scores.masked_fill(future, float("-inf"))'
    assert source.count(mask) == 1, "Could not find the causal-mask line"
    unmasked_source = source.replace(mask, "        # Omit the mask for this demonstration", 1)
    demo_namespace = vars(model).copy()
    exec(compile(unmasked_source, source_path, "exec"), demo_namespace)

    with patch.object(model.Attention, "forward", demo_namespace["Attention"].forward):
        try:
            test()
        except AssertionError as error:
            print("Expected failure with the causal mask removed:")
            print(error)
        else:
            raise AssertionError("The test failed to detect the missing causal mask")
    test()
    print("Pass with the original causal mask.")


def show_tiny_update():
    import torch

    from model import Config, GPT
    from train import make_targets, train_step

    torch.manual_seed(0)
    torch.set_num_threads(1)
    model = GPT(Config(vocab_size=5, context=3, layers=1, heads=2, width=8)).cpu()
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": 0.1},
        {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0},
    ], lr=0.003, betas=(0.9, 0.95))
    window = torch.tensor([[1, 2, 3, 4]], device="cpu")
    inputs, targets = make_targets(window)
    weight = model.embedding.weight
    index = (1, 0)
    print("Window:", window.tolist())
    print("Inputs:", inputs.tolist(), "Targets:", targets.tolist())
    print("Weight before backward:", weight[index].item(), "Gradient:", weight.grad)
    with torch.no_grad():
        logits, loss = model(inputs, targets)
        probabilities = logits.softmax(dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        print("Logits shape:", list(logits.shape))
        print("Logits before:", logits[0].tolist())
        print("Target probabilities:", probabilities[0].tolist())
        print("Cross-entropy before:", loss.item())

    def show_raw_gradient(gradient):
        print("Unclipped gradient:", gradient[index].item())

    def show_clipped_gradient(_optimizer, _args, _kwargs):
        print("Weight before AdamW:", weight[index].item(), "Clipped gradient:", weight.grad[index].item())

    with weight.register_hook(show_raw_gradient), optimizer.register_step_pre_hook(show_clipped_gradient):
        _, grad_norm = train_step(model, optimizer, inputs, targets, nullcontext())
    print("Total gradient norm before clipping:", grad_norm)
    print("Weight after AdamW:", weight[index].item(), "Retained gradient:", weight.grad[index].item())
    new_logits, new_loss = model(inputs, targets)
    fresh_gradient, = torch.autograd.grad(new_loss, weight)
    print("Logits after:", new_logits[0].tolist())
    print("Cross-entropy after:", new_loss.item())
    print("Fresh gradient at updated weights:", fresh_gradient[index].item())


def main():
    checks = {
        "cpu": check_cpu,
        "data": check_data,
        "runs": check_laptop_runs,
        "mask-bug": replay_mask_bug,
        "tiny-update": show_tiny_update,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=checks)
    checks[parser.parse_args().check]()


if __name__ == "__main__":
    main()
