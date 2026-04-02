"""
train_grpo.py — GRPO Reinforcement Learning for SEDD.

Implements Group Relative Policy Optimization (GRPO) with either:
  - Simple verifiable rewards (check if final answer is correct)
  - Qwen2.5-Math-PRM-7B process reward model (scores each reasoning step)

Based on:
  - SEPO (Zekri & Boullé, 2025, arxiv:2502.01384): Policy gradient for
    discrete diffusion in the concrete score framework
  - d1 (Zhao et al., 2025): diffu-GRPO for masked diffusion LLMs
  - DeepSeek-R1: RLVR with verifiable rewards

Usage:
    # With PRM (80GB GPU)
    python train_grpo.py \\
        --sft_checkpoint exp_local/.../checkpoints/checkpoint_6.pth \\
        --use_prm \\
        --num_steps 500 \\
        --group_size 8 \\
        --sampling_steps 512

    # Without PRM (any GPU)
    python train_grpo.py \\
        --sft_checkpoint exp_local/.../checkpoints/checkpoint_6.pth \\
        --num_steps 500 \\
        --group_size 4 \\
        --sampling_steps 256
"""

import os
import re
import json
import time
import copy
import argparse
from collections import defaultdict

import torch
import torch.nn.functional as F
import numpy as np
from transformers import GPT2TokenizerFast, AutoModel, AutoTokenizer
from datasets import load_dataset
from omegaconf import OmegaConf

from model import SEDD
from model.ema import ExponentialMovingAverage
from model import utils as mutils
import graph_lib
import noise_lib
import sampling
import utils as sedd_utils

os.environ["TOKENIZERS_PARALLELISM"] = "false"


# ═══════════════════════════════════════════════════════════════════════
# 1. REWARD FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════

def extract_answer(text):
    """Extract the final answer from generated text."""
    # Try \\boxed{...}
    boxed = re.findall(r'\\boxed\{([^}]+)\}', text)
    if boxed:
        return boxed[-1].strip()
    # Try "Answer:" section
    if "\n\nAnswer:\n" in text:
        answer_section = text.split("\n\nAnswer:\n")[-1].strip()
        first_line = answer_section.split('\n')[0].strip()
        if first_line:
            return first_line
    # Try "the answer is" pattern
    match = re.search(
        r'(?:the answer is|therefore|thus|=)\s*[:\s]*([+-]?\d+[\d,.]*)',
        text.lower()
    )
    if match:
        return match.group(1).strip()
    # Last number in text
    numbers = re.findall(r'[+-]?\d+\.?\d*', text)
    if numbers:
        return numbers[-1]
    return ""


def normalize_answer(answer):
    """Normalize an answer for comparison."""
    answer = str(answer).strip().lower()
    answer = answer.replace('\\', '').replace('$', '')
    answer = answer.replace('{', '').replace('}', '')
    answer = answer.rstrip('.,;')
    answer = ' '.join(answer.split())
    return answer


def check_answer_correct(generated_text, ground_truth):
    """Check if the generated answer matches ground truth. Returns 0.0 or 1.0."""
    gen_answer = normalize_answer(extract_answer(generated_text))
    gt_answer = normalize_answer(ground_truth)
    if not gen_answer or not gt_answer:
        return 0.0
    if gen_answer == gt_answer:
        return 1.0
    try:
        gen_num = float(gen_answer.replace(',', ''))
        gt_num = float(gt_answer.replace(',', ''))
        if abs(gen_num - gt_num) < 1e-6:
            return 1.0
    except ValueError:
        pass
    if gt_answer in gen_answer or gen_answer in gt_answer:
        return 0.5
    return 0.0


# ═══════════════════════════════════════════════════════════════════════
# 2. PROCESS REWARD MODEL (Qwen2.5-Math-PRM-7B)
# ═══════════════════════════════════════════════════════════════════════

def load_prm(device="cuda"):
    """Load Qwen2.5-Math-PRM-7B. Returns (model, tokenizer)."""
    model_name = "Qwen/Qwen2.5-Math-PRM-7B"
    print(f"Loading PRM: {model_name} ...")
    prm_tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=True
    )
    prm_model = AutoModel.from_pretrained(
        model_name,
        device_map=device,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).eval()
    print(f"PRM loaded (~14 GB)")
    return prm_model, prm_tokenizer


def make_step_rewards(logits, token_masks):
    """Extract per-step reward scores from PRM output (official Qwen code)."""
    probabilities = F.softmax(logits, dim=-1)
    probabilities = probabilities * token_masks.unsqueeze(-1)
    all_scores = []
    for i in range(probabilities.size(0)):
        sample = probabilities[i]
        positive_probs = sample[sample != 0].view(-1, 2)[:, 1]
        all_scores.append(positive_probs.cpu().tolist())
    return all_scores


def compute_prm_reward(prm_model, prm_tokenizer, question, generated_text,
                       ground_truth=None):
    """
    Score a generated reasoning trace with Qwen2.5-Math-PRM-7B.

    Returns (step_rewards, overall_reward):
      - step_rewards: list of per-step scores (0 to 1)
      - overall_reward: combined score (0.7 * min_step + 0.3 * answer_correct)
    """
    # Extract the thinking section
    if "Thinking:\n" in generated_text:
        thinking = generated_text.split("Thinking:\n", 1)[1]
        if "\n\nAnswer:\n" in thinking:
            thinking = thinking.split("\n\nAnswer:\n")[0]
    else:
        thinking = generated_text

    # Split into reasoning steps at double newlines
    steps = [s.strip() for s in thinking.split("\n\n") if s.strip()]
    if not steps:
        return [], 0.0

    # Format for PRM using the official chat template
    messages = [
        {"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
        {"role": "user", "content": question},
        {"role": "assistant", "content": "<extra_0>".join(steps) + "<extra_0>"},
    ]

    conversation_str = prm_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )

    input_ids = prm_tokenizer.encode(
        conversation_str, return_tensors="pt"
    ).to(prm_model.device)

    # Truncate if too long (PRM max is typically 4096)
    if input_ids.shape[1] > 4096:
        input_ids = input_ids[:, :4096]

    with torch.no_grad():
        outputs = prm_model(input_ids=input_ids)

    step_sep_id = prm_tokenizer.encode("<extra_0>")[0]
    token_masks = (input_ids == step_sep_id)
    step_rewards = make_step_rewards(outputs[0], token_masks)

    if not step_rewards or not step_rewards[0]:
        return [], 0.0

    rewards = step_rewards[0]

    # Combine: 70% process reward (min step) + 30% answer correctness
    min_reward = min(rewards)
    answer_correct = 0.0
    if ground_truth:
        answer_correct = check_answer_correct(generated_text, ground_truth)

    overall = 0.7 * min_reward + 0.3 * answer_correct

    return rewards, overall


def compute_reward(generated_text, ground_truth, prm_model=None,
                   prm_tokenizer=None, question=None):
    """
    Unified reward function. Uses PRM if available, otherwise simple check.
    """
    if prm_model is not None and question is not None:
        step_rewards, overall = compute_prm_reward(
            prm_model, prm_tokenizer, question, generated_text, ground_truth
        )
        return overall
    else:
        return check_answer_correct(generated_text, ground_truth)


# ═══════════════════════════════════════════════════════════════════════
# 3. LOG-PROBABILITY ESTIMATION
# ═══════════════════════════════════════════════════════════════════════

def estimate_log_prob(model, graph, noise, tokens, n_mc=8, eps=1e-3,
                      with_grad=False):
    """
    Estimate log p_θ(tokens) via SEDD's DWDSE bound (Theorem 3.6).
    """
    B = tokens.shape[0]
    score_fn = mutils.get_score_fn(model, train=with_grad, sampling=False)

    if not with_grad:
        total_loss = torch.zeros(B, device=tokens.device)
        with torch.no_grad():
            for _ in range(n_mc):
                t = (1 - eps) * torch.rand(B, device=tokens.device) + eps
                sigma, dsigma = noise(t)
                perturbed = graph.sample_transition(tokens, sigma[:, None])
                log_score = score_fn(perturbed, sigma)
                se = graph.score_entropy(log_score, sigma[:, None], perturbed, tokens)
                total_loss += (dsigma[:, None] * se).sum(dim=-1)
        return -total_loss / n_mc

    # With gradients — backward each MC sample immediately to avoid OOM
    total_loss = torch.zeros(1, device=tokens.device, requires_grad=False)
    for i in range(n_mc):
        t = (1 - eps) * torch.rand(B, device=tokens.device) + eps
        sigma, dsigma = noise(t)

        with torch.no_grad():
            perturbed = graph.sample_transition(tokens, sigma[:, None])

        log_score = score_fn(perturbed, sigma)
        se = graph.score_entropy(log_score, sigma[:, None], perturbed, tokens)
        step_loss = (dsigma[:, None] * se).sum(dim=-1)

        (-step_loss.mean() / n_mc).backward(retain_graph=False)

        total_loss = total_loss + step_loss.detach().mean()

    return -total_loss / n_mc


# ═══════════════════════════════════════════════════════════════════════
# 4. GENERATION
# ═══════════════════════════════════════════════════════════════════════

def generate_group(model, graph, noise, tokenizer, device,
                   question, seq_len, K, steps):
    """
    Generate K completions for a question via SEDD infilling.
    Returns list of (text, token_tensor) tuples.
    """
    prefix = f"Question: {question}\n\nThinking:\n"
    prefix_ids = tokenizer.encode(prefix)
    if len(prefix_ids) >= seq_len - 10:
        prefix_ids = prefix_ids[:seq_len - 100]

    input_ids = torch.tensor(prefix_ids, device=device)[None].expand(K, -1)
    input_locs = list(range(len(prefix_ids)))

    def proj_fun(x):
        x[:, input_locs] = input_ids
        return x

    sampling_fn = sampling.get_pc_sampler(
        graph, noise, (K, seq_len), 'analytic', steps,
        device=device, proj_fun=proj_fun
    )

    model.eval()
    with torch.no_grad():
        samples = proj_fun(sampling_fn(model))

    results = []
    for i in range(K):
        text = tokenizer.decode(samples[i])
        results.append((text, samples[i].clone()))
    return results


# ═══════════════════════════════════════════════════════════════════════
# 5. MODEL LOADING
# ═══════════════════════════════════════════════════════════════════════

def load_checkpoint(checkpoint_path, device):
    """Load model from train_single_gpu.py checkpoint."""
    exp_dir = checkpoint_path
    for _ in range(5):
        exp_dir = os.path.dirname(exp_dir)
        config_path = os.path.join(exp_dir, ".hydra", "config.yaml")
        if os.path.exists(config_path):
            break
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found near {checkpoint_path}")

    cfg = OmegaConf.load(config_path)
    graph = graph_lib.get_graph(cfg, device)
    noise = noise_lib.get_noise(cfg).to(device)
    model = SEDD(cfg).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device)
    clean = {k.replace('module.', ''): v for k, v in ckpt['model'].items()}
    model.load_state_dict(clean, strict=False)

    if 'ema' in ckpt:
        ema = ExponentialMovingAverage(model.parameters(), decay=0.9999)
        ema.load_state_dict(ckpt['ema'])
        ema.copy_to(model.parameters())

    print(f"Loaded model: step={ckpt.get('step','?')}, length={cfg.model.length}")
    return model, graph, noise, cfg


# ═══════════════════════════════════════════════════════════════════════
# 6. MAIN TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="GRPO RL for SEDD")
    parser.add_argument("--sft_checkpoint", type=str, required=True)
    parser.add_argument("--use_prm", action="store_true",
                        help="Use Qwen2.5-Math-PRM-7B for process rewards")
    parser.add_argument("--num_steps", type=int, default=500)
    parser.add_argument("--group_size", type=int, default=4,
                        help="K completions per prompt")
    parser.add_argument("--prompts_per_step", type=int, default=2)
    parser.add_argument("--sampling_steps", type=int, default=256)
    parser.add_argument("--mc_samples", type=int, default=8,
                        help="MC samples for log-prob estimation")
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--kl_beta", type=float, default=0.05)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--output_dir", type=str, default="grpo_output")
    parser.add_argument("--log_freq", type=int, default=10)
    parser.add_argument("--save_freq", type=int, default=100)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
    os.makedirs(args.output_dir, exist_ok=True)

    # ── Load SEDD policy model ──
    print("Loading SFT model as policy...")
    model, graph, noise, cfg = load_checkpoint(args.sft_checkpoint, device)
    seq_len = cfg.model.length

    # ── Create frozen reference model for KL penalty ──
    print("Creating frozen reference model...")
    ref_model = copy.deepcopy(model)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    # ── Load PRM if requested ──
    prm_model = None
    prm_tokenizer = None
    if args.use_prm:
        prm_model, prm_tokenizer = load_prm(device="cuda")

    # ── Optimizer ──
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    # ── Load data ──
    print("Loading s1K questions...")
    ds = load_dataset("simplescaling/s1K-1.1")["train"]
    questions = []
    for item in ds:
        q = item.get("question", "")
        sol = item.get("solution", "")
        if q.strip() and sol.strip():
            questions.append({"question": q, "solution": sol})
    print(f"Loaded {len(questions)} questions with solutions")

    # ── Metrics ──
    metrics = defaultdict(list)

    # ── Print config ──
    reward_type = "PRM (Qwen2.5-Math-PRM-7B)" if args.use_prm else "Verifiable (answer check)"
    print(f"\n{'='*60}")
    print(f"  GRPO Training Config")
    print(f"{'='*60}")
    print(f"  Reward model:     {reward_type}")
    print(f"  RL steps:         {args.num_steps}")
    print(f"  Group size (K):   {args.group_size}")
    print(f"  Prompts/step:     {args.prompts_per_step}")
    print(f"  Sampling steps:   {args.sampling_steps}")
    print(f"  MC samples:       {args.mc_samples}")
    print(f"  Learning rate:    {args.lr}")
    print(f"  KL beta:          {args.kl_beta}")
    print(f"  Seq length:       {seq_len}")
    total_gen = args.group_size * args.prompts_per_step
    print(f"  Generations/step: {total_gen}")
    print(f"{'='*60}\n")

    # ══════════════════════════════════════════════════════════════
    #  GRPO LOOP
    # ══════════════════════════════════════════════════════════════
    for step in range(1, args.num_steps + 1):
        t0 = time.time()

        # ── 1. Sample prompts ──
        idxs = np.random.choice(len(questions), args.prompts_per_step,
                                replace=False)
        prompts = [questions[i] for i in idxs]

        all_advantages = []
        all_tokens = []
        all_rewards = []

        # ── 2. Generate and score ──
        for prompt in prompts:
            torch.cuda.empty_cache()

            completions = generate_group(
                model, graph, noise, tokenizer, device,
                prompt["question"], seq_len,
                args.group_size, args.sampling_steps
            )

            rewards = []
            for text, tokens in completions:
                r = compute_reward(
                    text, prompt["solution"],
                    prm_model=prm_model,
                    prm_tokenizer=prm_tokenizer,
                    question=prompt["question"],
                )
                rewards.append(r)
                all_tokens.append(tokens)

            rewards = np.array(rewards)
            all_rewards.extend(rewards.tolist())

            # ── 3. GRPO advantage ──
            mean_r = rewards.mean()
            std_r = rewards.std() + 1e-8
            advantages = (rewards - mean_r) / std_r
            all_advantages.extend(advantages.tolist())

        # ── 4. Policy gradient update ──
        torch.cuda.empty_cache()
        model.train()
        optimizer.zero_grad()

        total_pg = 0.0
        total_kl = 0.0
        n = len(all_tokens)

        for tokens, adv in zip(all_tokens, all_advantages):
            tok_batch = tokens.unsqueeze(0)  # [1, L]

            # log π_ref (frozen, no gradients)
            with torch.no_grad():
                ref_log_prob = estimate_log_prob(
                    ref_model, graph, noise, tok_batch,
                    n_mc=args.mc_samples, with_grad=False
                )

            # Save current accumulated gradients
            saved_grads = {}
            for name, p in model.named_parameters():
                if p.grad is not None:
                    saved_grads[name] = p.grad.clone()

            # Zero grads for this sample
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.zero_()

            # log π_θ with backward per MC sample (avoids OOM)
            log_prob_val = estimate_log_prob(
                model, graph, noise, tok_batch,
                n_mc=args.mc_samples, with_grad=True
            )

            # Scale gradients by (advantage - kl_beta) / n
            # This implements: ∇θ[-adv * log π + β * (log π - log π_ref)]
            adv_t = float(adv)
            scale = (adv_t - args.kl_beta) / n

            for name, p in model.named_parameters():
                if p.grad is not None:
                    scaled_grad = p.grad * scale
                    if name in saved_grads:
                        p.grad = saved_grads[name] + scaled_grad
                    else:
                        p.grad = scaled_grad

            total_pg += adv_t * log_prob_val.item()
            total_kl += (log_prob_val - ref_log_prob).item()

            torch.cuda.empty_cache()

        # ── Clip and step ──
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        optimizer.zero_grad()

        # ── 5. Log ──
        elapsed = time.time() - t0
        mean_r = np.mean(all_rewards)
        metrics['reward'].append(mean_r)
        metrics['pg_loss'].append(total_pg / max(n, 1))
        metrics['kl'].append(total_kl / max(n, 1))
        metrics['time'].append(elapsed)

        if step % args.log_freq == 0:
            avg_r = np.mean(metrics['reward'][-args.log_freq:])
            print(f"  step {step:>4d}/{args.num_steps} | "
                  f"reward: {mean_r:.3f} (avg: {avg_r:.3f}) | "
                  f"pg: {total_pg/max(n,1):.4f} | "
                  f"kl: {total_kl/max(n,1):.4f} | "
                  f"{elapsed:.0f}s")

        # ── 6. Save ──
        if step % args.save_freq == 0 or step == args.num_steps:
            path = os.path.join(args.output_dir, f"grpo_step_{step}.pth")
            torch.save({
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'step': step,
            }, path)
            with open(os.path.join(args.output_dir, "metrics.json"), 'w') as f:
                json.dump(dict(metrics), f, indent=2)
            print(f"  Saved: {path}")

    avg_final = np.mean(metrics['reward'][-50:]) if metrics['reward'] else 0
    print(f"\nDone! Final avg reward: {avg_final:.3f}")


if __name__ == "__main__":
    main()
