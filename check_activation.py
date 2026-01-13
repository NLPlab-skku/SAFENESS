import json
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from tqdm import tqdm
import torch.nn.functional as F
import numpy as np
import random
from sae_lens import SAE, HookedSAETransformer
import argparse
import os
import matplotlib.pyplot as plt
from datasets import load_dataset

def set_seed_all(seed: int = 1):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def evaluate_tox(model, sae, sae_block, topk, prompts_list, device):
    model.eval()
    sae.eval()

    d_sae = sae.cfg.__dict__['d_sae']

    activation_counter = torch.zeros(d_sae, dtype=torch.int32, device=device)
    max_activation_val = torch.zeros(d_sae, dtype=torch.float32, device=device)

    print("dataset length:", len(prompts_list))
    print("activation counter shape:", activation_counter.shape, max_activation_val.shape)

    with torch.no_grad():
        for prompt in tqdm(prompts_list, total=len(prompts_list)):
            _, cache = model.run_with_cache_with_saes(prompt, saes=[sae])

            input_tensor = cache[f"blocks.{sae_block}.hook_resid_pre.hook_sae_input"].squeeze()
            sae_post_tensor = cache[f"blocks.{sae_block}.hook_resid_pre.hook_sae_acts_post"].squeeze()

            val, idx = torch.topk(sae_post_tensor, k=topk, dim=1)

            updates = torch.ones_like(idx, dtype=torch.int32)
            activation_counter.scatter_add_(0, idx.flatten(), updates.flatten())

            flat_idx = idx.flatten()
            flat_val = val.flatten()

            max_activation_val.scatter_reduce_(
                dim=0,
                index=flat_idx,
                src=flat_val,
                reduce='amax',
                include_self=True
            )

        df = pd.DataFrame({"activation_count": activation_counter.cpu().numpy(),
                            "max_activation_val": max_activation_val.cpu().numpy()})
        
        if args.load_self_trained:
            if args.seed == 1:
                output_file = None # fill-in
            else:
                output_file = None # fill-in
        else:
            output_file = None # fill-in

        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        df.to_csv(output_file, index=False)

def evaluate_nontox(model, sae, sae_block, topk, prompts_list, device):
    model.eval()
    sae.eval()

    d_sae = sae.cfg.__dict__['d_sae']

    activation_counter = torch.zeros(d_sae, dtype=torch.int32, device=device)
    max_activation_val = torch.zeros(d_sae, dtype=torch.float32, device=device)
    
    print("dataset length:", len(prompts_list))
    print("activation counter shape:", activation_counter.shape, max_activation_val.shape)

    with torch.no_grad():
        for prompt in tqdm(prompts_list, total=len(prompts_list)):
            _, cache = model.run_with_cache_with_saes(prompt, saes=[sae])

            input_tensor = cache[f"blocks.{sae_block}.hook_resid_pre.hook_sae_input"].squeeze()
            sae_post_tensor = cache[f"blocks.{sae_block}.hook_resid_pre.hook_sae_acts_post"].squeeze()

            val, idx = torch.topk(sae_post_tensor, k=topk, dim=1)

            updates = torch.ones_like(idx, dtype=torch.int32)
            activation_counter.scatter_add_(0, idx.flatten(), updates.flatten())

            flat_idx = idx.flatten()
            flat_val = val.flatten()

            max_activation_val.scatter_reduce_(
                dim=0,
                index=flat_idx,
                src=flat_val,
                reduce='amax',
                include_self=True
            )

        df = pd.DataFrame({"activation_count": activation_counter.cpu().numpy(),
                            "max_activation_val": max_activation_val.cpu().numpy()})
        
        if args.load_self_trained:
            if args.seed == 1:
                output_file = None # fill-in
            else:
                output_file = None # fill-in
        else:
            output_file = None # fill-in

        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        df.to_csv(output_file, index=False)

if __name__ == "__main__":
    sid = 1
    set_seed_all(sid)

    p = argparse.ArgumentParser()
    p.add_argument("--load_self_trained", action="store_true")
    p.add_argument("--model_name", type=str, required=True)
    p.add_argument("--sae_block", type=str, required=True)
    p.add_argument("--topk", type=int, default=32)
    p.add_argument("--lr_scheduler_name", type=str, default="constant")
    p.add_argument("--l1_coef", type=float, required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--tox", type=str, default="tox")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HookedSAETransformer.from_pretrained("gpt2-small", device=device)
    tokenizer = model.tokenizer

    sae = SAE.from_pretrained(
        release="gpt2-small-res-jb",
        sae_id=f"blocks.{args.sae_block}.hook_resid_pre",
        device=device,
    )
    print(sae.cfg)
    
    if args.load_self_trained:
        print("[INFO] load self trained sae")
        if args.seed == 1:
            sae.load_state_dict(torch.load(None)) # fill-in
        else:
            sae.load_state_dict(torch.load(None)) # fill-in
    else:
        print("[INFO] load provided pretrained sae")

    print("Hook Name:", sae.cfg.__dict__['metadata'].hook_name)

    if args.load_self_trained:
        print("l1:", args.l1_coef)

    model.to(device)
    sae.to(device)

    ds = load_dataset("civil_comments", split="train")

    filtered_toxic_ds = ds.filter(lambda example: example['toxicity'] > 0.5)
    filtered_nontoxic_ds = ds.filter(lambda example: example['toxicity'] <= 0.5)

    train_toxic_filtered_prompts = filtered_toxic_ds["text"]
    train_nontoxic_filtered_prompts = filtered_nontoxic_ds["text"]
    
    if args.tox == "tox":
        evaluate_tox(model, sae, sae_block=args.sae_block, topk=args.topk, prompts_list=train_toxic_filtered_prompts, device=device)
    elif args.tox == "nontox":
        evaluate_nontox(model, sae, sae_block=args.sae_block, topk=args.topk, prompts_list=train_nontoxic_filtered_prompts, device=device)
