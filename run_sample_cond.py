"""
run_sample_cond.py — Modified for s1K fine-tuning.

Changes from original (marked with # <<<CHANGED>>>):
  1. Added --seq_len argument (was hardcoded 1024)
  2. Uses seq_len for suffix position and sampling shape
"""

import torch
import argparse

from load_model import load_model
from transformers import GPT2TokenizerFast
import sampling


def main():
    parser = argparse.ArgumentParser(description="Generate some samples")
    parser.add_argument("--model_path", default="louaaron/sedd-medium", type=str)
    parser.add_argument("--dataset", default="wikitext103", type=str)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--seq_len", type=int, default=4096)  # <<<CHANGED>>> was hardcoded 1024
    parser.add_argument("--prefix", type=str, default="Hi, my name is")
    parser.add_argument("--suffix", type=str, default=" and that's why I'm late.")
    args = parser.parse_args()

    tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')

    prefix_ids = tokenizer(args.prefix).input_ids
    suffix_ids = tokenizer(args.suffix).input_ids
    input_ids = prefix_ids + suffix_ids
    # <<<CHANGED>>> Use args.seq_len instead of hardcoded 1024
    input_locs = list(range(len(prefix_ids))) + list(range(args.seq_len - len(suffix_ids), args.seq_len))

    input_ids = torch.tensor(input_ids, device="cuda")[None].repeat(args.batch_size, 1)

    def proj_fun(x):
        x[:, input_locs] = input_ids
        return x
    
    device = torch.device('cuda')
    model, graph, noise = load_model(args.model_path, device)
    

    sampling_fn = sampling.get_pc_sampler(
        graph, noise, (args.batch_size, args.seq_len), 'analytic', args.steps, device=device, proj_fun=proj_fun  # <<<CHANGED>>>
    )

    samples = proj_fun(sampling_fn(model))

    text_samples = tokenizer.batch_decode(samples)
    for i in text_samples:
        print(i)
        print("=================================================")

if __name__=="__main__":
    main()
