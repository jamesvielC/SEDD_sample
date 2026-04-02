"""
run_s1k_inference.py — Generate answers for s1K questions using your fine-tuned SEDD.

Loads your checkpoint, takes s1K questions, clamps them as prefix,
and lets SEDD infill the thinking trace + answer.

Usage:
    # Generate answers for 10 s1K eval questions
    python run_s1k_inference.py --checkpoint exp_local/2026-03-31/.../checkpoints/checkpoint_1.pth --num_questions 10

    # Ask a custom question
    python run_s1k_inference.py --checkpoint exp_local/.../checkpoint_1.pth --custom "What is the sum of all primes less than 20?"

    # Generate unconditional samples (see what the model learned)
    python run_s1k_inference.py --checkpoint exp_local/.../checkpoint_1.pth --unconditional
"""

import os
import argparse
import torch
import numpy as np
from transformers import GPT2TokenizerFast
from datasets import load_dataset
from omegaconf import OmegaConf

from model import SEDD
from model.ema import ExponentialMovingAverage
import graph_lib
import noise_lib
import sampling

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def load_finetuned_model(checkpoint_path, device):
    """
    Load a model saved by train_single_gpu.py.
    
    The checkpoint contains: model state_dict, ema state_dict, optimizer, step.
    We also need the Hydra config to reconstruct the model architecture.
    """
    # Find the config — it's in the .hydra directory of the experiment
    # Checkpoint path is like: exp_local/DATE/TIME/checkpoints/checkpoint_N.pth
    # Config is at:            exp_local/DATE/TIME/.hydra/config.yaml
    exp_dir = checkpoint_path
    # Walk up to find .hydra/config.yaml
    for _ in range(5):
        exp_dir = os.path.dirname(exp_dir)
        config_path = os.path.join(exp_dir, ".hydra", "config.yaml")
        if os.path.exists(config_path):
            break
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Could not find .hydra/config.yaml relative to {checkpoint_path}. "
            f"Searched up to {exp_dir}"
        )
    
    print(f"Loading config from: {config_path}")
    cfg = OmegaConf.load(config_path)
    
    # Build model
    graph = graph_lib.get_graph(cfg, device)
    noise = noise_lib.get_noise(cfg).to(device)
    model = SEDD(cfg).to(device)
    
    # Load checkpoint
    print(f"Loading checkpoint from: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    
    # Handle both DDP and non-DDP checkpoints
    model_state = ckpt['model']
    clean_state = {}
    for k, v in model_state.items():
        clean_state[k.replace('module.', '')] = v
    model.load_state_dict(clean_state, strict=False)
    
    # Apply EMA weights (these are the smoothed weights used for inference)
    if 'ema' in ckpt:
        ema = ExponentialMovingAverage(model.parameters(), decay=0.9999)
        ema.load_state_dict(ckpt['ema'])
        ema.copy_to(model.parameters())
        print("Applied EMA weights")
    
    model.eval()
    step = ckpt.get('step', '?')
    print(f"Model loaded (step {step}, length={cfg.model.length})")
    
    return model, graph, noise, cfg


def generate_conditional(model, graph, noise, tokenizer, device,
                         question, seq_len, steps):
    """Generate a response to a question using SEDD infilling."""
    
    prefix = f"Question: {question}\n\nThinking:\n"
    prefix_ids = tokenizer.encode(prefix)
    
    if len(prefix_ids) >= seq_len - 10:
        print(f"  Warning: question is {len(prefix_ids)} tokens, truncating")
        prefix_ids = prefix_ids[:seq_len - 100]
    
    input_ids = torch.tensor(prefix_ids, device=device)[None]
    input_locs = list(range(len(prefix_ids)))
    
    def proj_fun(x):
        x[:, input_locs] = input_ids.expand(x.shape[0], -1)
        return x
    
    sampling_fn = sampling.get_pc_sampler(
        graph, noise, (1, seq_len), 'analytic', steps,
        device=device, proj_fun=proj_fun
    )
    
    sample = proj_fun(sampling_fn(model))
    return tokenizer.decode(sample[0])


def generate_unconditional(model, graph, noise, tokenizer, device,
                           seq_len, steps, num_samples=3):
    """Generate text from pure noise — see what the model learned."""
    
    sampling_fn = sampling.get_pc_sampler(
        graph, noise, (num_samples, seq_len), 'analytic', steps,
        device=device
    )
    
    samples = sampling_fn(model)
    return [tokenizer.decode(samples[i]) for i in range(num_samples)]


def main():
    parser = argparse.ArgumentParser(description="Run inference with fine-tuned SEDD")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to checkpoint .pth file")
    parser.add_argument("--steps", type=int, default=512,
                        help="Diffusion sampling steps (more=better, slower)")
    parser.add_argument("--num_questions", type=int, default=5,
                        help="Number of s1K eval questions to answer")
    parser.add_argument("--custom", type=str, default=None,
                        help="Ask a custom question instead of s1K questions")
    parser.add_argument("--unconditional", action="store_true",
                        help="Generate unconditional samples")
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
    
    # Load model
    model, graph, noise, cfg = load_finetuned_model(args.checkpoint, device)
    seq_len = cfg.model.length
    
    print(f"\nSequence length: {seq_len}")
    print(f"Sampling steps: {args.steps}")
    
    # ── Unconditional generation ──
    if args.unconditional:
        print("\n" + "=" * 70)
        print("  UNCONDITIONAL GENERATION")
        print("  (shows what the model learned — should look like Q/Think/Answer)")
        print("=" * 70)
        
        torch.cuda.empty_cache()
        texts = generate_unconditional(
            model, graph, noise, tokenizer, device,
            seq_len, args.steps, num_samples=3
        )
        
        for i, text in enumerate(texts):
            print(f"\n{'─' * 70}")
            print(f"  Sample {i+1}")
            print(f"{'─' * 70}")
            # Show first 1500 chars
            print(text[:1500])
            if len(text) > 1500:
                print(f"\n  ... ({len(text)} chars total)")
        return
    
    # ── Custom question ──
    if args.custom:
        print("\n" + "=" * 70)
        print("  CUSTOM QUESTION")
        print("=" * 70)
        print(f"\n  Q: {args.custom}")
        
        torch.cuda.empty_cache()
        output = generate_conditional(
            model, graph, noise, tokenizer, device,
            args.custom, seq_len, args.steps
        )
        
        print(f"\n{'─' * 70}")
        print(output)
        print(f"{'─' * 70}")
        return
    
    # ── s1K eval questions ──
    print("\n" + "=" * 70)
    print(f"  ANSWERING {args.num_questions} s1K QUESTIONS")
    print("=" * 70)
    
    ds = load_dataset("simplescaling/s1K-1.1")["train"]
    
    # Use the eval split (last 10%, same as data_s1k.py)
    n_total = len(ds)
    n_eval = max(1, n_total // 10)
    indices = list(range(n_total))
    rng = np.random.RandomState(42)
    rng.shuffle(indices)
    eval_indices = indices[n_total - n_eval:]
    
    for i, idx in enumerate(eval_indices[:args.num_questions]):
        example = ds[idx]
        question = example["question"]
        ground_truth = example.get("solution", "N/A")
        
        print(f"\n{'=' * 70}")
        print(f"  Question {i+1}/{args.num_questions}")
        print(f"{'=' * 70}")
        print(f"\n  Q: {question[:300]}")
        if len(question) > 300:
            print(f"     ... ({len(question)} chars)")
        
        print(f"\n  Ground truth: {ground_truth[:200]}")
        if len(ground_truth) > 200:
            print(f"     ... ({len(ground_truth)} chars)")
        
        # Generate
        torch.cuda.empty_cache()
        print(f"\n  Generating ({args.steps} steps)...")
        output = generate_conditional(
            model, graph, noise, tokenizer, device,
            question, seq_len, args.steps
        )
        
        # Extract just the answer part
        if "\n\nAnswer:\n" in output:
            answer_part = output.split("\n\nAnswer:\n", 1)[1][:500]
        else:
            answer_part = output[-500:]
        
        # Extract thinking part
        if "Thinking:\n" in output and "\n\nAnswer:\n" in output:
            thinking_part = output.split("Thinking:\n", 1)[1].split("\n\nAnswer:\n", 1)[0]
            thinking_preview = thinking_part[:300]
        else:
            thinking_preview = "(no thinking section found)"
        
        print(f"\n  Generated thinking (first 300 chars):")
        print(f"  {thinking_preview}")
        
        print(f"\n  Generated answer:")
        print(f"  {answer_part}")
    
    print(f"\n{'=' * 70}")
    print(f"  Done! Generated answers for {args.num_questions} questions.")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
