# Tiny Instagram GPT

A small, from-scratch decoder-only GPT written in PyTorch that learns a writing style from an Instagram data export. It parses Instagram DM JSON files into a cleaned text corpus (optionally filtered to a single speaker), trains a tiny transformer on it, and samples text in the learned style. It is an educational, learning-sized model, not a production LLM.

## Features

- Instagram export parser that reads `message_*.json` files from `inbox/` and (optionally) `message_requests/`
- Noise filtering: drops attachment/system messages and media-only or link-only shares, sanitizes invisible/control characters, tolerates bad bytes
- Merges short fragmented chat lines into longer sentence-like spans
- Optional `--clean-training-text` mode that drops mojibake-heavy and junky lines
- Speaker listing and per-speaker corpus filtering
- Two tokenizers: word-level (default) and character-level
- Tiny GPT: token + positional embeddings, causal self-attention, feed-forward blocks, LM head
- Training with AdamW, periodic train/val loss estimation, `best.pt` / `latest.pt` checkpoints
- Generation with temperature, top-k, repetition penalty, greedy decoding and prompt stripping
- Automatic CPU fallback when CUDA is requested but unavailable

## Tech stack

- Python 3.10+
- PyTorch (`torch>=2.1.0`)
- setuptools (`src/` layout, installable as `tiny-instagram-gpt`)

## Project structure

```
.
├── pyproject.toml
├── architecture              # design notes for each layer
├── notes                     # current state, recommended workflow, limitations
├── scripts/
│   ├── prepare_data.py       # Instagram JSON -> JSONL records + text corpus
│   ├── train.py              # train the model
│   └── generate.py           # sample from a checkpoint
└── src/tinygpt/
    ├── config.py             # ParserConfig, ModelConfig, TrainingConfig dataclasses
    ├── instagram_parser.py   # export discovery, cleaning, corpus building
    ├── tokenizer.py          # WordTokenizer, CharacterTokenizer
    ├── dataset.py            # train/val split and batch sampling
    ├── model.py              # TinyGPT model and generate()
    └── trainer.py            # training loop and checkpoint load/save
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

If you prefer not to install the package, prefix commands with `PYTHONPATH=src`.

## Usage

Place your Instagram export somewhere locally. The parser looks for:

- `your_instagram_activity/messages/inbox/*/message_*.json`
- `your_instagram_activity/messages/message_requests/*/message_*.json`

under the directory passed as `--input-dir` (the code's default is `fuck/`).

### 1. List speakers

Find the exact display name that represents your messages:

```bash
python scripts/prepare_data.py --input-dir path/to/export --list-speakers
```

### 2. Build a corpus

```bash
python scripts/prepare_data.py \
  --input-dir path/to/export \
  --speaker "YOUR DISPLAY NAME" \
  --clean-training-text \
  --output-text data/processed/you.txt \
  --output-jsonl data/processed/you.jsonl
```

This writes normalized per-message records (`.jsonl`) and the plain-text training corpus (`.txt`).

Other flags: `--exclude-message-requests`, `--include-reactions`, `--lowercase`.

### 3. Train

```bash
python scripts/train.py \
  --input-text data/processed/you.txt \
  --run-name you-style \
  --tokenizer-type word
```

Small-corpus example settings (from `notes`):

```bash
python scripts/train.py \
  --input-text data/processed/you.txt \
  --run-name you-style \
  --tokenizer-type word \
  --context-length 32 --embedding-dim 64 --num-heads 4 --num-layers 2 \
  --batch-size 8 --max-steps 800 --eval-interval 50 --eval-batches 4 \
  --learning-rate 1e-4 --device cuda
```

Outputs go to `artifacts/<run-name>/`: `best.pt` (lowest validation loss), `latest.pt`, and `run_config.json`.

Main training options and defaults: `--context-length 128`, `--embedding-dim 128`, `--num-heads 4`, `--num-layers 4`, `--dropout 0.1`, `--batch-size 32`, `--max-steps 3000`, `--eval-interval 200`, `--learning-rate 3e-4`, `--weight-decay 0.01`, `--train-split 0.9`, `--seed 42`, `--device cuda|cpu`, `--output-dir artifacts`.

### 4. Generate

```bash
python scripts/generate.py \
  --checkpoint artifacts/you-style/best.pt \
  --prompt "hey " \
  --max-new-tokens 60 \
  --temperature 0.8 \
  --top-k 10 \
  --repetition-penalty 1.25 \
  --only-new-text
```

Use `--greedy` for argmax decoding and `--device cpu` to force CPU.

## Privacy

Your Instagram export and the generated corpus are private data. Do not commit the export directory, `data/processed/`, or `artifacts/`.

## Limitations

- Tiny model trained from scratch; output quality depends heavily on corpus size and cleanliness.
- The word tokenizer is simpler than a real subword tokenizer; Hindi/Indic and mixed-script text is handled poorly.
- Some mojibake can still survive cleaning.
- No tests or `.gitignore` yet.

Possible next steps (see `notes`): a stronger English-clean mode, a subword tokenizer, and better sentence-end stopping during generation.
