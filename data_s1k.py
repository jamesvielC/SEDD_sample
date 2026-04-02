"""
data_s1k.py — s1K data loader for SEDD fine-tuning.

Drop-in replacement for data.get_dataloaders() in run_train.py.
Uses Gemini traces + multi-segment training at block_size=4096.

Interface contract (must match exactly):
  - run_train.py line 150:  batch = next(train_iter)['input_ids'].to(device)
  - losses.py line 13:      Batch shape: [B, L] int
  - Each DataLoader yields {'input_ids': LongTensor of shape [batch_per_gpu, block_size]}
  - DataLoaders cycle infinitely via cycle_loader()

Place this file in the SEDD repo root (next to data.py).
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler, random_split
from transformers import GPT2TokenizerFast
from datasets import load_dataset


# ─── Infinite cycling loader (identical to original data.py) ─────────

def cycle_loader(dataloader, sampler=None):
    while 1:
        if sampler is not None:
            sampler.set_epoch(np.random.randint(0, 100000))
        for data in dataloader:
            yield data


# ─── S1K Dataset with multi-segment support ──────────────────────────

class S1KDataset(Dataset):
    """
    Loads simplescaling/s1K-1.1 and produces fixed-length token sequences
    for SEDD training.

    Each s1K example is formatted as:
        Question: {question}\n\nThinking:\n{trace}\n\nAnswer:\n{answer}<EOS>

    If the total tokens exceed block_size, the example is split into
    multiple overlapping segments so that NO reasoning content is lost.

    Args:
        block_size:    Target sequence length (must match config.model.length)
        trace_source:  "gemini" (recommended, shorter) or "deepseek" (longer)
        overlap_frac:  Fraction of block_size used as overlap between segments
        cache_dir:     HuggingFace datasets cache directory
    """

    def __init__(self, block_size=4096, trace_source="gemini",
                 overlap_frac=0.25, cache_dir=None):
        super().__init__()
        self.block_size = block_size
        self.tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
        self.EOS = self.tokenizer.encode(self.tokenizer.eos_token)[0]
        self.overlap = int(block_size * overlap_frac)

        # Load from HuggingFace
        raw_ds = load_dataset(
            "simplescaling/s1K-1.1", cache_dir=cache_dir
        )["train"]

        # Process all examples into segments
        self.examples = []
        stats = {"total_examples": 0, "single_segment": 0,
                 "multi_segment": 0, "total_segments": 0, "skipped": 0}

        for item in raw_ds:
            segments = self._process_example(item, trace_source)
            if not segments:
                stats["skipped"] += 1
                continue
            stats["total_examples"] += 1
            stats["total_segments"] += len(segments)
            if len(segments) == 1:
                stats["single_segment"] += 1
            else:
                stats["multi_segment"] += 1
            self.examples.extend(segments)

        print(f"[S1KDataset] trace_source={trace_source}, block_size={block_size}")
        print(f"  {stats['total_examples']} examples -> "
              f"{stats['total_segments']} training segments")
        print(f"  {stats['single_segment']} fit in one block, "
              f"{stats['multi_segment']} were split into multiple segments")
        if stats["skipped"]:
            print(f"  {stats['skipped']} skipped (empty content)")

    def _process_example(self, example, trace_source):
        """
        Convert one s1K example into one or more [block_size] token tensors.

        Returns a list of tensors. Most examples produce 1-3 segments.
        """
        question = example.get("question", "")
        if not question.strip():
            return []

        # Select trace source
        if trace_source == "gemini":
            thinking = example.get("gemini_thinking_trajectory", "") or ""
            answer = example.get("gemini_attempt", "") or ""
        else:
            thinking = example.get("deepseek_thinking_trajectory", "") or ""
            answer = example.get("deepseek_attempt", "") or ""

        # Fall back to ground truth solution if attempt is empty
        if not answer.strip():
            answer = example.get("solution", "") or ""

        # Build the full formatted text
        full_text = (
            f"Question: {question}\n\n"
            f"Thinking:\n{thinking}\n\n"
            f"Answer:\n{answer}"
        )
        all_tokens = self.tokenizer.encode(full_text) + [self.EOS]

        # ── Case 1: Fits in a single block ──
        if len(all_tokens) <= self.block_size:
            padded = all_tokens + [self.EOS] * (self.block_size - len(all_tokens))
            return [torch.tensor(padded[:self.block_size], dtype=torch.long)]

        # ── Case 2: Needs multi-segment splitting ──
        segments = []
        stride = self.block_size - self.overlap

        for start in range(0, len(all_tokens), stride):
            end = start + self.block_size
            chunk = all_tokens[start:end]

            # Skip tiny trailing fragments (less than half a block)
            if len(chunk) < self.block_size // 2:
                # But if this is the ONLY segment, keep it
                if not segments:
                    padded = chunk + [self.EOS] * (self.block_size - len(chunk))
                    segments.append(
                        torch.tensor(padded[:self.block_size], dtype=torch.long)
                    )
                break

            # Pad the last segment if needed
            if len(chunk) < self.block_size:
                chunk = chunk + [self.EOS] * (self.block_size - len(chunk))

            segments.append(
                torch.tensor(chunk[:self.block_size], dtype=torch.long)
            )

        return segments

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return {'input_ids': self.examples[idx]}


# ─── Drop-in replacement for data.get_dataloaders() ─────────────────

def get_dataloaders(config, distributed=True):
    """
    Drop-in replacement for the original data.get_dataloaders().

    Usage in run_train.py (only change needed):
        # from:  train_ds, eval_ds = data.get_dataloaders(cfg)
        # to:
        from data_s1k import get_dataloaders
        train_ds, eval_ds = get_dataloaders(cfg)
    """
    # ── Validate batch sizes (same as original) ──
    if config.training.batch_size % (config.ngpus * config.training.accum) != 0:
        raise ValueError(
            f"Train Batch Size {config.training.batch_size} is not divisible "
            f"by {config.ngpus} gpus with accumulation {config.training.accum}."
        )
    if config.eval.batch_size % (config.ngpus * config.training.accum) != 0:
        raise ValueError(
            f"Eval Batch Size {config.eval.batch_size} is not divisible "
            f"by {config.ngpus} gpus with accumulation {config.training.accum}."
        )

    # ── Build full dataset ──
    full_dataset = S1KDataset(
        block_size=config.model.length,
        trace_source="gemini",
        cache_dir=getattr(config.data, 'cache_dir', None),
    )

    # ── 90/10 train/eval split ──
    n_total = len(full_dataset)
    n_eval = max(1, n_total // 10)
    n_train = n_total - n_eval

    train_set, valid_set = random_split(
        full_dataset, [n_train, n_eval],
        generator=torch.Generator().manual_seed(42)
    )

    # ── Samplers ──
    if distributed:
        train_sampler = DistributedSampler(train_set)
        test_sampler = DistributedSampler(valid_set)
    else:
        train_sampler = None
        test_sampler = None

    # ── Per-GPU batch size (same formula as original) ──
    train_batch = config.training.batch_size // (config.ngpus * config.training.accum)
    eval_batch = config.eval.batch_size // (config.ngpus * config.training.accum)

    # ── Build loaders ──
    train_loader = cycle_loader(DataLoader(
        train_set,
        batch_size=train_batch,
        sampler=train_sampler,
        num_workers=2,
        pin_memory=True,
        shuffle=(train_sampler is None),
    ), train_sampler)

    valid_loader = cycle_loader(DataLoader(
        valid_set,
        batch_size=eval_batch,
        sampler=test_sampler,
        num_workers=2,
        pin_memory=True,
        shuffle=(test_sampler is None),
    ), test_sampler)

    return train_loader, valid_loader
