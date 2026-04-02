
"""
eval_s1k.py — Evaluate a SEDD model fine-tuned on s1K.

Five evaluation modes:

  1. ELBO Loss:     Score entropy on held-out s1K examples (Theorem 3.6)
                    → measures how well the model learned the data distribution
  
  2. Generative     Sample unconditionally, score with GPT-2 Large
     Perplexity:    → measures fluency/coherence of generated text
  
  3. Conditional    Given s1K questions, generate answers via infilling,
     Generation:    save for manual inspection
                    → measures whether the model can actually answer questions
  
  4. Answer         Given questions + ground truth answers, check if the
     Accuracy:      model's generated answer matches (exact/fuzzy match)
                    → measures correctness on the s1K task
  
  5. Compute-       Evaluate quality at different numbers of sampling steps
     Quality        (32, 64, 128, 256, 512, 1024)
     Tradeoff:      → reproduces the log-log pareto curve from SEDD paper Fig.1

Usage:
    python eval_s1k.py --model_path exp_local/YOUR_EXPERIMENT --mode all
    python eval_s1k.py --model_path exp_local/YOUR_EXPERIMENT --mode conditional --num_samples 50
    python eval_s1k.py --model_path louaaron/sedd-medium --mode elbo  # test pretrained baseline
"""

import os
import json
import argparse
import time

import torch
import torch.nn.functional as F
import numpy as np
from transformers import GPT2TokenizerFast, GPT2LMHeadModel
from datasets import load_dataset

from load_model import load_model
import sampling
import losses
import noise_lib
import graph_lib
from model import utils as mutils


# ─── Helpers ─────────────────────────────────────────────────────────

def load_s1k_questions(num_samples=None, split_seed=42):
    """Load s1K-1.1 and return the eval split (same 10% as training)."""
    ds = load_dataset("simplescaling/s1K-1.1")["train"]
    
    # Use same split as data_s1k.py for consistency
    n_total = len(ds)
    n_eval = max(1, n_total // 10)
    n_train = n_total - n_eval
    
    indices = list(range(n_total))
    rng = np.random.RandomState(split_seed)
    rng.shuffle(indices)
    eval_indices = indices[n_train:]
    
    eval_examples = [ds[i] for i in eval_indices]
    
    if num_samples is not None:
        eval_examples = eval_examples[:num_samples]
    
    return eval_examples


def format_question_prefix(question):
    """Format a question as the clamped prefix for infilling."""
    return f"Question: {question}\n\nThinking:\n"


def extract_answer_from_generation(text):
    """Extract the answer portion from a generated Q/Think/Answer sequence."""
    if "\n\nAnswer:\n" in text:
        return text.split("\n\nAnswer:\n", 1)[1].strip()
    # If no Answer marker, take the last paragraph
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    return paragraphs[-1] if paragraphs else text.strip()


# ─── Eval Mode 1: ELBO Loss ─────────────────────────────────────────

def eval_elbo(model, graph, noise, tokenizer, device, 
              num_samples=100, seq_len=4096, n_timesteps=1000):
    """
    Compute the ELBO upper bound on held-out s1K examples.
    
    This is the DWDSE from Theorem 3.6 — the same loss used during training,
    but evaluated on held-out data. Lower = better.
    
    The score entropy loss serves as both training objective AND likelihood
    bound, so this directly measures generalization.
    """
    print("\n" + "=" * 60)
    print("  EVAL MODE 1: ELBO Loss (Score Entropy on held-out data)")
    print("=" * 60)
    
    loss_fn = losses.get_loss_fn(noise, graph, train=False)
    EOS = tokenizer.encode(tokenizer.eos_token)[0]
    
    eval_examples = load_s1k_questions(num_samples)
    
    total_loss = 0.0
    count = 0
    
    model.eval()
    with torch.no_grad():
        for i, ex in enumerate(eval_examples):
            # Format and tokenize
            text = (
                f"Question: {ex['question']}\n\n"
                f"Thinking:\n{ex.get('gemini_thinking_trajectory', '')}\n\n"
                f"Answer:\n{ex.get('gemini_attempt', '') or ex.get('solution', '')}"
            )
            tokens = tokenizer.encode(text)[:seq_len - 1] + [EOS]
            tokens += [EOS] * (seq_len - len(tokens))
            
            batch = torch.tensor([tokens[:seq_len]], dtype=torch.long, device=device)
            
            # Monte Carlo estimate of ELBO (average over random timesteps)
            losses_for_example = []
            for _ in range(n_timesteps // 100):  # sample 10 batches of timesteps
                loss = loss_fn(model, batch).mean()
                losses_for_example.append(loss.item())
            
            avg_loss = np.mean(losses_for_example)
            total_loss += avg_loss
            count += 1
            
            if (i + 1) % 10 == 0:
                print(f"  [{i+1}/{len(eval_examples)}] "
                      f"running avg loss: {total_loss / count:.4f}")
    
    avg_elbo = total_loss / count
    print(f"\n  Final ELBO loss: {avg_elbo:.4f}")
    print(f"  (lower is better; compare with pretrained baseline)")
    
    return {"elbo_loss": avg_elbo, "num_examples": count}


# ─── Eval Mode 2: Generative Perplexity ─────────────────────────────

def eval_generative_perplexity(model, graph, noise, tokenizer, device,
                                num_samples=50, seq_len=4096, steps=1024):
    """
    Generate text unconditionally, then score with GPT-2 Large.
    
    This is the same metric from SEDD paper Figure 1.
    Lower perplexity = more coherent/fluent text.
    """
    print("\n" + "=" * 60)
    print("  EVAL MODE 2: Generative Perplexity (scored by GPT-2 Large)")
    print("=" * 60)
    
    # Generate samples
    print(f"  Generating {num_samples} samples with {steps} steps...")
    
    batch_size = min(8, num_samples)
    all_samples = []
    
    sampling_fn = sampling.get_pc_sampler(
        graph, noise, (batch_size, seq_len), 'analytic', steps, device=device
    )
    
    model.eval()
    while len(all_samples) < num_samples:
        samples = sampling_fn(model)
        all_samples.append(samples)
        print(f"  Generated {min(len(all_samples) * batch_size, num_samples)}"
              f"/{num_samples}")
    
    all_samples = torch.cat(all_samples, dim=0)[:num_samples]
    
    # Score with GPT-2 Large
    print("  Scoring with GPT-2 Large...")
    eval_model = GPT2LMHeadModel.from_pretrained("gpt2-large").to(device).eval()
    
    # GPT-2 Large max length is 1024, so we score the first 1024 tokens
    score_len = min(1024, seq_len)
    samples_to_score = all_samples[:, :score_len]
    
    total_ppl = 0.0
    ppl_batch_size = 4
    with torch.no_grad():
        for i in range(0, num_samples, ppl_batch_size):
            s = samples_to_score[i:i + ppl_batch_size]
            loss, logits = eval_model(s, labels=s)[:2]
            logits = logits.transpose(-1, -2)
            ppl = F.cross_entropy(
                logits[..., :-1], s[..., 1:], reduction="none"
            ).mean(dim=-1).exp().mean()
            total_ppl += ppl.item()
    
    avg_ppl = total_ppl / (num_samples // ppl_batch_size)
    
    del eval_model
    torch.cuda.empty_cache()
    
    print(f"\n  Generative Perplexity: {avg_ppl:.2f}")
    print(f"  (SEDD paper: GPT-2 small baseline ~150, SEDD small ~25 at 1024 steps)")
    
    # Also save some samples for inspection
    print("\n  Sample generations:")
    for i in range(min(3, num_samples)):
        text = tokenizer.decode(all_samples[i])
        print(f"\n  --- Sample {i+1} (first 500 chars) ---")
        print(f"  {text[:500]}")
    
    return {"generative_perplexity": avg_ppl, "num_samples": num_samples, "steps": steps}


# ─── Eval Mode 3: Conditional Generation ────────────────────────────

def eval_conditional(model, graph, noise, tokenizer, device,
                     num_samples=20, seq_len=4096, steps=1024, output_dir="eval_outputs"):
    """
    Given s1K questions, generate answers via SEDD infilling.
    
    Clamps the question as a prefix, lets SEDD denoise the rest.
    Saves generated answers alongside ground truth for manual comparison.
    """
    print("\n" + "=" * 60)
    print("  EVAL MODE 3: Conditional Generation (infilling)")
    print("=" * 60)
    
    os.makedirs(output_dir, exist_ok=True)
    eval_examples = load_s1k_questions(num_samples)
    
    results = []
    model.eval()
    
    for i, ex in enumerate(eval_examples):
        question = ex["question"]
        ground_truth = ex.get("solution", "")
        
        # Build the prefix to clamp
        prefix_text = format_question_prefix(question)
        prefix_ids = tokenizer.encode(prefix_text)
        
        if len(prefix_ids) >= seq_len - 10:
            print(f"  [{i+1}] Question too long, skipping")
            continue
        
        # Create projection function for infilling
        input_ids = torch.tensor(prefix_ids, device=device)[None]
        input_locs = list(range(len(prefix_ids)))
        
        def proj_fun(x, _ids=input_ids, _locs=input_locs):
            x[:, _locs] = _ids.expand(x.shape[0], -1)
            return x
        
        # Sample
        sampling_fn = sampling.get_pc_sampler(
            graph, noise, (1, seq_len), 'analytic', steps,
            device=device, proj_fun=proj_fun
        )
        
        t0 = time.time()
        sample = proj_fun(sampling_fn(model))
        elapsed = time.time() - t0
        
        generated_text = tokenizer.decode(sample[0])
        generated_answer = extract_answer_from_generation(generated_text)
        
        result = {
            "question": question,
            "ground_truth": ground_truth,
            "generated_full": generated_text[:2000],  # cap for readability
            "generated_answer": generated_answer[:1000],
            "prefix_tokens": len(prefix_ids),
            "generation_time_sec": round(elapsed, 1),
        }
        results.append(result)
        
        print(f"\n  [{i+1}/{len(eval_examples)}] ({elapsed:.1f}s)")
        print(f"  Q: {question[:100]}...")
        print(f"  Generated answer: {generated_answer[:200]}...")
        print(f"  Ground truth:     {ground_truth[:200]}...")
    
    # Save results
    output_path = os.path.join(output_dir, "conditional_generations.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n  Saved {len(results)} generations to {output_path}")
    print(f"  Review manually to assess reasoning quality.")
    
    return {"num_generated": len(results), "output_path": output_path}


# ─── Eval Mode 4: Answer Accuracy ───────────────────────────────────

def eval_accuracy(model, graph, noise, tokenizer, device,
                  num_samples=50, seq_len=4096, steps=1024):
    """
    Generate answers to s1K questions and check against ground truth.
    
    Uses simple heuristics for matching since s1K answers are diverse:
    - Exact match (after normalization)
    - Numeric match (extract numbers and compare)
    - Substring containment (ground truth answer appears in generation)
    
    This is a rough metric — manual inspection (Mode 3) is more reliable.
    """
    print("\n" + "=" * 60)
    print("  EVAL MODE 4: Answer Accuracy (auto-scored)")
    print("=" * 60)
    
    eval_examples = load_s1k_questions(num_samples)
    
    correct_exact = 0
    correct_contains = 0
    correct_numeric = 0
    total = 0
    
    model.eval()
    
    for i, ex in enumerate(eval_examples):
        question = ex["question"]
        ground_truth = ex.get("solution", "").strip()
        
        if not ground_truth:
            continue
        
        # Build prefix and generate
        prefix_text = format_question_prefix(question)
        prefix_ids = tokenizer.encode(prefix_text)
        
        if len(prefix_ids) >= seq_len - 10:
            continue
        
        input_ids = torch.tensor(prefix_ids, device=device)[None]
        input_locs = list(range(len(prefix_ids)))
        
        def proj_fun(x, _ids=input_ids, _locs=input_locs):
            x[:, _locs] = _ids.expand(x.shape[0], -1)
            return x
        
        sampling_fn = sampling.get_pc_sampler(
            graph, noise, (1, seq_len), 'analytic', steps,
            device=device, proj_fun=proj_fun
        )
        
        sample = proj_fun(sampling_fn(model))
        generated_text = tokenizer.decode(sample[0])
        generated_answer = extract_answer_from_generation(generated_text)
        
        # Scoring
        gt_norm = ground_truth.lower().strip()
        gen_norm = generated_answer.lower().strip()
        
        # Exact match
        if gt_norm == gen_norm:
            correct_exact += 1
        
        # Containment (GT answer appears somewhere in generation)
        if gt_norm in gen_norm or gen_norm in gt_norm:
            correct_contains += 1
        
        # Numeric match (extract boxed answers or final numbers)
        import re
        gt_numbers = set(re.findall(r'[-+]?\d*\.?\d+', gt_norm))
        gen_numbers = set(re.findall(r'[-+]?\d*\.?\d+', gen_norm))
        if gt_numbers and gt_numbers.issubset(gen_numbers):
            correct_numeric += 1
        
        total += 1
        
        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{len(eval_examples)}] "
                  f"exact={correct_exact}/{total} "
                  f"contains={correct_contains}/{total} "
                  f"numeric={correct_numeric}/{total}")
    
    results = {
        "total": total,
        "exact_match": correct_exact,
        "exact_match_rate": round(correct_exact / max(1, total) * 100, 1),
        "contains_match": correct_contains,
        "contains_match_rate": round(correct_contains / max(1, total) * 100, 1),
        "numeric_match": correct_numeric,
        "numeric_match_rate": round(correct_numeric / max(1, total) * 100, 1),
    }
    
    print(f"\n  Results ({total} examples):")
    print(f"  Exact match:    {results['exact_match_rate']}%")
    print(f"  Contains match: {results['contains_match_rate']}%")
    print(f"  Numeric match:  {results['numeric_match_rate']}%")
    print(f"\n  Note: these are rough heuristics. Use Mode 3 for manual review.")
    
    return results


# ─── Eval Mode 5: Compute-Quality Tradeoff ──────────────────────────

def eval_compute_tradeoff(model, graph, noise, tokenizer, device,
                           num_samples=20, seq_len=4096):
    """
    Evaluate generation quality at different numbers of diffusion steps.
    
    Reproduces the log-log pareto curve from SEDD paper Figure 1:
    more steps → better quality, but diminishing returns.
    """
    print("\n" + "=" * 60)
    print("  EVAL MODE 5: Compute-Quality Tradeoff")
    print("=" * 60)
    
    step_counts = [32, 64, 128, 256, 512, 1024]
    
    eval_model = GPT2LMHeadModel.from_pretrained("gpt2-large").to(device).eval()
    score_len = min(1024, seq_len)
    
    results = []
    model.eval()
    
    for steps in step_counts:
        print(f"\n  Steps={steps}: generating {num_samples} samples...")
        
        sampling_fn = sampling.get_pc_sampler(
            graph, noise, (num_samples, seq_len), 'analytic', steps, device=device
        )
        
        t0 = time.time()
        samples = sampling_fn(model)
        elapsed = time.time() - t0
        
        # Score with GPT-2 Large
        samples_to_score = samples[:, :score_len]
        total_ppl = 0.0
        ppl_batches = 0
        with torch.no_grad():
            for j in range(0, num_samples, 4):
                s = samples_to_score[j:j+4]
                if s.shape[0] == 0:
                    break
                loss, logits = eval_model(s, labels=s)[:2]
                logits = logits.transpose(-1, -2)
                ppl = F.cross_entropy(
                    logits[..., :-1], s[..., 1:], reduction="none"
                ).mean(dim=-1).exp().mean()
                total_ppl += ppl.item()
                ppl_batches += 1
        
        avg_ppl = total_ppl / max(1, ppl_batches)
        
        result = {
            "steps": steps,
            "generative_perplexity": round(avg_ppl, 2),
            "time_sec": round(elapsed, 1),
            "time_per_sample_sec": round(elapsed / num_samples, 2),
        }
        results.append(result)
        print(f"  Steps={steps}: ppl={avg_ppl:.2f}, time={elapsed:.1f}s")
    
    del eval_model
    torch.cuda.empty_cache()
    
    print(f"\n  Compute-Quality Tradeoff:")
    print(f"  {'Steps':>8} {'Perplexity':>12} {'Time/sample':>14}")
    print(f"  {'-'*38}")
    for r in results:
        print(f"  {r['steps']:>8} {r['generative_perplexity']:>12.2f} "
              f"{r['time_per_sample_sec']:>12.2f}s")
    
    return results


# ─── Main ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned SEDD on s1K")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to model (HuggingFace or local experiment dir)")
    parser.add_argument("--mode", type=str, default="all",
                        choices=["elbo", "generative", "conditional", "accuracy",
                                 "tradeoff", "all"],
                        help="Which evaluation to run")
    parser.add_argument("--num_samples", type=int, default=50,
                        help="Number of examples to evaluate")
    parser.add_argument("--seq_len", type=int, default=4096,
                        help="Sequence length (must match training)")
    parser.add_argument("--steps", type=int, default=1024,
                        help="Number of diffusion sampling steps")
    parser.add_argument("--output_dir", type=str, default="eval_outputs",
                        help="Directory for saving evaluation outputs")
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    print(f"Loading model from {args.model_path}...")
    model, graph, noise = load_model(args.model_path, device)
    tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
    model.eval()
    
    print(f"Model loaded. Running evaluation mode: {args.mode}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    all_results = {}
    
    # Run requested evaluations
    if args.mode in ("elbo", "all"):
        all_results["elbo"] = eval_elbo(
            model, graph, noise, tokenizer, device,
            num_samples=args.num_samples, seq_len=args.seq_len
        )
    
    if args.mode in ("generative", "all"):
        all_results["generative_perplexity"] = eval_generative_perplexity(
            model, graph, noise, tokenizer, device,
            num_samples=args.num_samples, seq_len=args.seq_len, steps=args.steps
        )
    
    if args.mode in ("conditional", "all"):
        all_results["conditional"] = eval_conditional(
            model, graph, noise, tokenizer, device,
            num_samples=min(args.num_samples, 20), seq_len=args.seq_len,
            steps=args.steps, output_dir=args.output_dir
        )
    
    if args.mode in ("accuracy", "all"):
        all_results["accuracy"] = eval_accuracy(
            model, graph, noise, tokenizer, device,
            num_samples=args.num_samples, seq_len=args.seq_len, steps=args.steps
        )
    
    if args.mode in ("tradeoff", "all"):
        all_results["compute_tradeoff"] = eval_compute_tradeoff(
            model, graph, noise, tokenizer, device,
            num_samples=min(args.num_samples, 20), seq_len=args.seq_len
        )
    
    # Save all results
    results_path = os.path.join(args.output_dir, "eval_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n{'=' * 60}")
    print(f"  All results saved to {results_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
