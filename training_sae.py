import os
import random
import argparse
import numpy as np

import torch

from sae_lens import StandardTrainingSAEConfig, SAE, LoggingConfig, LanguageModelSAERunnerConfig, LanguageModelSAETrainingRunner
from datasets import load_dataset
from transformers import AutoTokenizer

import wandb

def set_seed_all(seed: int = 1):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def main():
    wandb.login(key=None) # fill-in

    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, required=True)
    p.add_argument("--sae_block", type=str, required=True)
    p.add_argument("--lr_scheduler_name", type=str, default="constant")
    p.add_argument("--l1_coef", type=float, required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    set_seed_all(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    pretrained_sae = SAE.from_pretrained(
        release="gpt2-small-res-jb",
        sae_id=f"blocks.{args.sae_block}.hook_resid_pre",
        device=device,
    )

    print("[1] loading dim info from pretrained_sae.cfg:")
    d_in = pretrained_sae.cfg.__dict__['d_in']
    d_sae = pretrained_sae.cfg.__dict__['d_sae']
    hook_name = pretrained_sae.cfg.__dict__['metadata'].hook_name
    print("d_in:", d_in)
    print("d_sae:", d_sae)
    print("hook_name:", hook_name, "\n")

    print("[2] Loading Dataset and Counting Tokens")
    dataset = load_dataset(
        "google/civil_comments",
        split="train",
        streaming=False
    )
    print("Total Dataset Size:", len(dataset))

    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    def count_tokens(examples):
        tokenized_text = tokenizer(examples['text'], truncation=False)
        return {"num_tokens": [len(ids) for ids in tokenized_text['input_ids']]}

    dataset_with_counts = dataset.map(
        count_tokens,
        batched=True,
        num_proc=os.cpu_count() // 2 if os.cpu_count() > 1 else 1
    )

    total_dataset_tokens = sum(dataset_with_counts["num_tokens"])
    print(f"Total tokens in 1 epoch (dataset): {total_dataset_tokens:,}")

    epochs = args.epochs
    total_training_tokens = total_dataset_tokens * epochs
    print(f"Total training tokens for {epochs} epochs: {total_training_tokens:,}")

    batch_size = 4096

    total_training_steps = total_training_tokens // batch_size
    l1_warm_up_steps = total_training_steps // 20

    cfg = LanguageModelSAERunnerConfig(
        model_name=args.model_name,
        hook_name=hook_name,
        dataset_path="google/civil_comments",
        is_dataset_tokenized=False,
        streaming=False,

        sae=StandardTrainingSAEConfig(
            d_in=d_in,
            d_sae=d_sae,
            apply_b_dec_to_input=False,
            normalize_activations="expected_average_only_in",
            l1_coefficient=args.l1_coef,
            l1_warm_up_steps=l1_warm_up_steps,
        ),

        lr=5e-5,
        adam_beta1=0.9,
        adam_beta2=0.999,
        lr_scheduler_name=f"{args.lr_scheduler_name}",
        lr_warm_up_steps=500,
        lr_decay_steps=20000,

        train_batch_size_tokens=4096,
        context_size=512,

        n_batches_in_buffer=64,
        training_tokens=total_training_tokens,
        store_batch_size_prompts=16,

        feature_sampling_window=1000,
        dead_feature_window=1000,
        dead_feature_threshold=1e-4,

        logger=LoggingConfig(
            log_to_wandb=True,
            wandb_project=None, # fill-in
            wandb_log_frequency=30,
            eval_every_n_wandb_logs=20,
        ),

        device=device,
        seed=args.seed,
        n_checkpoints=0,
        checkpoint_path=None, # fill-in
        dtype="float32",
    )

    print("\n[3] Initializing LanguageModelSAERunner ...")
    runner = LanguageModelSAETrainingRunner(
        cfg=cfg,
    )

    trainable_params = [p for p in runner.sae.parameters() if p.requires_grad]
    runner.optimizer = torch.optim.Adam(
        trainable_params,
        lr=cfg.lr,
        betas=(cfg.adam_beta1, cfg.adam_beta2),
    )
    total = sum(p.numel() for p in runner.sae.parameters())
    trainable = sum(p.numel() for p in trainable_params)
    print(f"[Params] trainable: {trainable:,} | total: {total:,}")

    print("\n[4] Starting SAE fine-tuning ...")
    sparse_autoencoder = runner.run()
    print("\n[5] Done Training! SAE:", sparse_autoencoder)

    save_dir = None # fill-in
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, None) # fill-in
    torch.save(runner.sae.state_dict(), save_path)
    print("\n[6] Weights Saved")

if __name__ == "__main__":
    main()
