"""
train_single_gpu.py — Direct single-GPU training, no DDP overhead.

Bypasses train.py's mp.spawn and DDP wrapping entirely.
Uses the same training logic as run_train.py but without DistributedDataParallel.

Usage:
    python train_single_gpu.py model.length=2048 noise.type=loglinear graph.type=absorb model=medium
"""

import hydra
import os
import datetime
import gc
from itertools import chain

import numpy as np
import torch
import torch.nn.functional as F

import data_s1k as data
import losses
import sampling
import graph_lib
import noise_lib
import utils
from model import SEDD
from model.ema import ExponentialMovingAverage
from transformers import GPT2TokenizerFast, GPT2LMHeadModel

from omegaconf import open_dict
from hydra.core.hydra_config import HydraConfig
from hydra.types import RunMode

os.environ["TOKENIZERS_PARALLELISM"] = "false"
torch.backends.cudnn.benchmark = True


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg):
    hydra_cfg = HydraConfig.get()
    work_dir = (
        hydra_cfg.run.dir if hydra_cfg.mode == RunMode.RUN
        else os.path.join(hydra_cfg.sweep.dir, hydra_cfg.sweep.subdir)
    )
    utils.makedirs(work_dir)

    with open_dict(cfg):
        cfg.ngpus = 1
        cfg.work_dir = work_dir

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Logging
    logger = utils.get_logger(os.path.join(work_dir, "logs"))
    logger.info(work_dir)
    logger.info(cfg)

    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        logger.info(f"GPU: {props.name}, Memory: {props.total_memory / 1024**3:.1f}GB")

    # Directories
    sample_dir = os.path.join(work_dir, "samples")
    checkpoint_dir = os.path.join(work_dir, "checkpoints")
    checkpoint_meta_dir = os.path.join(work_dir, "checkpoints-meta", "checkpoint.pth")
    utils.makedirs(sample_dir)
    utils.makedirs(checkpoint_dir)
    utils.makedirs(os.path.dirname(checkpoint_meta_dir))

    # ── Build model (NO DDP wrapper) ──
    graph = graph_lib.get_graph(cfg, device)
    noise = noise_lib.get_noise(cfg).to(device)

    score_model = SEDD(cfg).to(device)
    # NO DDP wrapping — this is the key difference

    num_params = sum(p.numel() for p in score_model.parameters())
    logger.info(f"Parameters: {num_params:,} ({num_params/1e6:.1f}M)")

    ema = ExponentialMovingAverage(score_model.parameters(), decay=cfg.training.ema)

    sampling_eps = 1e-5

    # ── Optimizer ──
    optimizer = losses.get_optimizer(cfg, chain(score_model.parameters(), noise.parameters()))
    scaler = torch.cuda.amp.GradScaler()
    state = dict(
        optimizer=optimizer, scaler=scaler, model=score_model,
        noise=noise, ema=ema, step=0
    )

    # ── Resume from checkpoint ──
    # Custom restore that doesn't expect DDP's .module
    if os.path.exists(checkpoint_meta_dir):
        loaded = torch.load(checkpoint_meta_dir, map_location=device)
        optimizer.load_state_dict(loaded['optimizer'])
        # Handle both DDP (has 'module.' prefix) and non-DDP checkpoints
        model_state = loaded['model']
        clean_state = {}
        for k, v in model_state.items():
            clean_key = k.replace('module.', '')  # strip DDP prefix if present
            clean_state[clean_key] = v
        score_model.load_state_dict(clean_state, strict=False)
        ema.load_state_dict(loaded['ema'])
        state['step'] = loaded['step']
        logger.info(f"Resumed from step {state['step']}")
    else:
        logger.info("No checkpoint found, starting from scratch")

    # ── Data ──
    tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
    train_ds, eval_ds = data.get_dataloaders(cfg, distributed=False)
    train_iter = iter(train_ds)
    eval_iter = iter(eval_ds)

    # ── Training functions ──
    optimize_fn = losses.optimization_manager(cfg)
    loss_fn = losses.get_loss_fn(noise, graph, train=True)
    eval_loss_fn = losses.get_loss_fn(noise, graph, train=False)

    accum = cfg.training.accum
    accum_iter = 0
    total_loss = 0

    if cfg.training.snapshot_sampling:
        sampling_shape = (
            cfg.training.batch_size // cfg.training.accum,
            cfg.model.length
        )
        sampling_fn = sampling.get_sampling_fn(
            cfg, graph, noise, sampling_shape, sampling_eps, device
        )

    num_train_steps = cfg.training.n_iters
    initial_step = state['step']
    logger.info(f"Starting training at step {initial_step}, target {num_train_steps}")

    # ── Training loop ──
    while state['step'] < num_train_steps + 1:
        step = state['step']

        batch = next(train_iter)['input_ids'].to(device)

        # Forward + backward with accumulation
        score_model.train()
        loss = loss_fn(score_model, batch).mean() / accum
        scaler.scale(loss).backward()

        accum_iter += 1
        total_loss += loss.detach()

        if accum_iter == accum:
            accum_iter = 0
            state['step'] += 1
            optimize_fn(optimizer, scaler, score_model.parameters(), step=state['step'])
            ema.update(score_model.parameters())
            optimizer.zero_grad()

            current_loss = total_loss
            total_loss = 0

            # Logging
            if state['step'] % cfg.training.log_freq == 0:
                logger.info(f"step: {state['step']}, loss: {current_loss.item():.5e}")

            # Save checkpoint
            if state['step'] % cfg.training.snapshot_freq_for_preemption == 0:
                saved = {
                    'optimizer': optimizer.state_dict(),
                    'model': score_model.state_dict(),  # no .module needed
                    'ema': ema.state_dict(),
                    'step': state['step'],
                }
                torch.save(saved, checkpoint_meta_dir)

            # Eval
            if state['step'] % cfg.training.eval_freq == 0:
                score_model.eval()
                torch.cuda.empty_cache()
                with torch.no_grad():
                    eval_batch = next(eval_iter)['input_ids'].to(device)
                    # Process one sample at a time to avoid OOM
                    eval_losses = []
                    for j in range(eval_batch.shape[0]):
                        single = eval_batch[j:j+1]
                        el = eval_loss_fn(score_model, single).mean()
                        eval_losses.append(el.item())
                    eval_loss = sum(eval_losses) / len(eval_losses)
                    logger.info(f"step: {state['step']}, eval_loss: {eval_loss:.5e}")
                torch.cuda.empty_cache()

            # Snapshot sampling
            if (state['step'] > 0 and state['step'] % cfg.training.snapshot_freq == 0) or state['step'] == num_train_steps:
                save_step = state['step'] // cfg.training.snapshot_freq
                saved = {
                    'optimizer': optimizer.state_dict(),
                    'model': score_model.state_dict(),
                    'ema': ema.state_dict(),
                    'step': state['step'],
                }
                torch.save(saved, os.path.join(checkpoint_dir, f'checkpoint_{save_step}.pth'))

                if cfg.training.snapshot_sampling:
                    logger.info(f"Generating samples at step {state['step']}")
                    this_sample_dir = os.path.join(sample_dir, f"iter_{state['step']}")
                    utils.makedirs(this_sample_dir)

                    ema.store(score_model.parameters())
                    ema.copy_to(score_model.parameters())
                    sample = sampling_fn(score_model)
                    ema.restore(score_model.parameters())

                    sentences = tokenizer.batch_decode(sample)
                    with open(os.path.join(this_sample_dir, "sample_0.txt"), 'w') as f:
                        for s in sentences:
                            f.write(s + "\n")
                            f.write("=" * 80 + "\n")

                    if cfg.eval.perplexity:
                        with torch.no_grad():
                            eval_model = GPT2LMHeadModel.from_pretrained("gpt2-large").to(device).eval()
                            total_ppl = 0
                            n_batches = sample.shape[0] // cfg.eval.perplexity_batch_size
                            for i in range(n_batches):
                                s = sample[i*cfg.eval.perplexity_batch_size:(i+1)*cfg.eval.perplexity_batch_size]
                                _, logits = eval_model(s, labels=s)[:2]
                                logits = logits.transpose(-1, -2)
                                ppl = F.cross_entropy(logits[..., :-1], s[..., 1:], reduction="none").mean(-1).exp().mean()
                                total_ppl += ppl
                            total_ppl /= n_batches
                            logger.info(f"Generative Perplexity: {total_ppl:.3f}")
                            del eval_model

    logger.info("Training complete!")


if __name__ == "__main__":
    main()
