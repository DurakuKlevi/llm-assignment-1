# Assignment 1 - Small Language Model

This project compares a SiLU baseline with a GELU variant in a small decoder-only language model. The comparison includes 500-update checks on a Windows laptop and two final training runs on GSC1.

## Run locally on Windows

Open PowerShell in the repository's `practicals` directory. Use the course `.venv` and follow [the setup guide](../setup.md) if you need to create it.

```powershell
.\.venv\Scripts\python.exe -m pytest assignment1/tests -q
.\.venv\Scripts\python.exe -B assignment1/code/check_fixed_batch.py
```

The supplied utilities prepare byte-level BPE data from the pinned course corpus. Follow [Assignment 1](assignment.md#1-train-the-tokenizer-and-prepare-laptop-data) for the corpus revision, document split, tokenizer fit and preparation commands. Both laptop runs use `data/a1/laptop`. Keep using the same tokenizer for the full dataset in `data/a1/final`.

Inspect the existing tokenizer with a short example.

```powershell
.\.venv\Scripts\python.exe -X utf8 assignment1/code/tools.py tokenize --tokenizer data/a1/tokenizer/tokenizer.json --text 'A small bird landed.'
```

## Laptop comparison

Both laptop runs completed 500 updates and processed 512,000 training tokens each.

| Windows CPU run | Best validation BPB | Best step | Logged runtime |
| --- | ---: | ---: | ---: |
| SiLU baseline | 2.637431 | 500 | 66.61 s |
| GELU variant | 2.589395 | 500 | 79.04 s |

Use fresh output folders to reproduce the laptop runs and plot their saved logs.

```powershell
.\.venv\Scripts\python.exe assignment1/code/train.py --config assignment1/configs/laptop.json --data data/a1/laptop --out runs/laptop-baseline-repro --device cpu
.\.venv\Scripts\python.exe assignment1/code/train.py --config assignment1/configs/laptop.json --data data/a1/laptop --out runs/laptop-gelu-repro --device cpu --activation gelu
.\.venv\Scripts\python.exe assignment1/code/tools.py plot-runs runs/laptop-baseline-repro runs/laptop-gelu-repro --out runs/laptop-comparison-repro.png
```

Generate samples with the source saved alongside each checkpoint.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 runs/laptop-baseline-repro/source/tools.py generate runs/laptop-baseline-repro/best.pt --prompt 'The purpose of a library is' --tokens 12 --seed 0 --device cpu
.\.venv\Scripts\python.exe -B -X utf8 runs/laptop-gelu-repro/source/tools.py generate runs/laptop-gelu-repro/best.pt --prompt 'The purpose of a library is' --tokens 12 --seed 0 --device cpu
```

## Tests and defence

- [Three student tests](tests/test_student.py) and [test explanations](test-notes.md).
- [Causal-mask bug demonstration](bug-demo.md) with failure and passing output.
- [Defence practice and verification commands](defence-practice.md).

## Run on GSC1

From PowerShell in `practicals`, set `$gscLogin` to your SSH login and `$gscUser` to the name printed by `whoami` on GSC1. Adjust the checkout folder name in both command blocks if needed.

```powershell
$gscLogin = 'YOUR_SSH_USERNAME@l1.gsc1.uni-graz.at'
$gscUser = 'YOUR_GSC_ACCOUNT_NAME'
$gscDir = "/cl_tmp/$gscUser/llm-course/llm-assignment-1/practicals"
ssh $gscLogin "mkdir -p '$gscDir/assignment1' '$gscDir/data/a1'"
scp gpu-check.sbatch "${gscLogin}:$gscDir/"
scp -r assignment1/code assignment1/configs assignment1/tests assignment1/train.sbatch assignment1/prepare.sbatch "${gscLogin}:$gscDir/assignment1/"
scp -C -r data/a1/final "${gscLogin}:$gscDir/data/a1/"
ssh $gscLogin
```

On GSC1, open the copied `practicals` directory and create its Linux `.venv` with the course CUDA build. [GSC1 environment setup](../setup.md#5-set-up-your-files-and-environment-on-gsc1)

```bash
cd "/cl_tmp/$USER/llm-course/llm-assignment-1/practicals"
mkdir -p logs
sbatch gpu-check.sbatch
```

Once the GPU check passes, you can run a single update at the final batch size to check that the trainer fits on the GPU.

```bash
sbatch --time=00:20:00 assignment1/train.sbatch data/a1/final runs/a1-smoke --steps 1 --warmup 0
```

Submit the SiLU baseline and GELU variant with the full training budget. Both jobs use `data/a1/final`, the final training configuration, and the `idea_stud` allocation.

```bash
sbatch --time=07:30:00 assignment1/train.sbatch data/a1/final runs/a1-baseline-rerun --activation silu
sbatch --time=07:30:00 assignment1/train.sbatch data/a1/final runs/a1-variant --activation gelu
squeue -u "$USER"
```

Slurm writes job output to `logs/`. Both runs should finish at step `30518` with `500006912` tokens in the last line of `metrics.jsonl`. [Job monitoring](../setup.md#7-submit-a-training-job)

Plot the two completed runs on GSC1.

```bash
.venv/bin/python assignment1/code/tools.py plot-runs \
  runs/a1-baseline-rerun runs/a1-variant --out gsc-comparison.png
```

## Final results

Both models completed 30,518 updates and processed 500,006,912 tokens each. SiLU reached 1.344643 best validation bits per byte and GELU reached 1.351137.

[Read the final experiment report](LLM_report.pdf)

## Trained models

- [Public Hugging Face repository](https://huggingface.co/klevi1/llm-assignment1)
- Full revision ID `27a54db487885f28cd5ecf421f65aeb305bedb00`
- [Upload receipt](a1-receipt.json)