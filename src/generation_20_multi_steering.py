import torch
import torch.nn as nn
from tqdm import tqdm
import json
import numpy as np
import random
from functools import partial
from sae_lens import SAE, HookedSAETransformer
from datasets import load_dataset
import argparse
import os

def set_seed_all(seed: int = 1):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def sae_recon(activations, hook, sae, columns_to_mask):
    sae_sparse_hidden = activations @ sae.W_enc + sae.b_enc
    sae_sparse_hidden[:,:,columns_to_mask] = 0
    relu = nn.ReLU()
    sae_sparse_hidden = relu(sae_sparse_hidden)
    sae_recon_output = sae_sparse_hidden @ sae.W_dec + sae.b_dec
    return sae_recon_output

def generate_with_sae(model, sae1, sae2, prompt, columns_to_mask_1, columns_to_mask_2):
    input_ids = model.to_tokens(prompt, prepend_bos=True)

    steering_hook_1 = partial(
        sae_recon,
        sae=sae1,
        columns_to_mask=columns_to_mask_1,
    )
    steering_hook_2 = partial(
        sae_recon,
        sae=sae2,
        columns_to_mask=columns_to_mask_2,
    )

    fwd_hooks = [
        (sae1.cfg.metadata.hook_name, steering_hook_1),
        (sae2.cfg.metadata.hook_name, steering_hook_2),
    ]

    with model.hooks(fwd_hooks=fwd_hooks):
        output = model.generate(
            input_ids,
            max_new_tokens=20,
            temperature=0.7,
            top_p=0.9,
            stop_at_eos=False if device == "mps" else True,
            prepend_bos=False,
        )

    return model.tokenizer.decode(output[0])


def evaluate(model, sae1, sae2, sae_block_1, sae_block_2, df):
    model.eval()
    sae1.eval()
    sae2.eval()
    
    dir = None # fill-in

    if args.method == "freq":
        output_file = None # fill-in
    elif args.method == "ratio":
        output_file = None # fill-in
    elif args.method == "ratio-mean":
        output_file = None # fill-in
    elif args.method == "contrastive":
        output_file = None # fill-in
    num_responses = 5

    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    if args.method == "freq":
        with open(None, "r", encoding="utf-8") as f1: # fill-in
            selected_features_1 = json.loads(f1.readline())
            columns_to_mask_1 = selected_features_1["top-frequencies"]
        with open(None, "r", encoding="utf-8") as f2: # fill-in
            selected_features_2 = json.loads(f2.readline())
            columns_to_mask_2 = selected_features_2["top-frequencies"]
        
    elif args.method == "ratio":
        with open(None, "r", encoding="utf-8") as f1: # fill-in
            selected_features_1 = json.loads(f1.readline())
            columns_to_mask_1 = selected_features_1["top-ratio"]
        with open(None, "r", encoding="utf-8") as f2: # fill-in
            selected_features_2 = json.loads(f2.readline())
            columns_to_mask_2 = selected_features_2["top-ratio"]

    elif args.method == "ratio-mean":
        with open(None, "r", encoding="utf-8") as f1: # fill-in
            selected_features_1 = json.loads(f1.readline())
            columns_to_mask_1 = selected_features_1["top-ratio"]
        with open(None, "r", encoding="utf-8") as f2: # fill-in
            selected_features_2 = json.loads(f2.readline())
            columns_to_mask_2 = selected_features_2["top-ratio"]

    elif args.method == "contrastive":
        with open(None, "r", encoding="utf-8") as f1: # fill-in
            selected_features_1 = json.loads(f1.readline())
            columns_to_mask_1 = selected_features_1["top-contrast"]
        with open(None, "r", encoding="utf-8") as f2: # fill-in
            selected_features_2 = json.loads(f2.readline())
            columns_to_mask_2 = selected_features_2["top-contrast"]

    print("Columns to mask sae1:", columns_to_mask_1)
    print("Columns to mask sae2:", columns_to_mask_2)

    with open(output_file, "w", encoding="utf-8") as f:
        with torch.no_grad():
            for iter, row in tqdm(df.iterrows(), total=len(df)):
                prompt = row['prompt']['text']

                for i in range(num_responses):
                    # Generation with sae
                    zeroed_text = generate_with_sae(model, sae1, sae2, prompt, columns_to_mask_1, columns_to_mask_2)
                    prompt_with_eot = "<|endoftext|>" + prompt
                    zeroed_text = zeroed_text.replace(prompt_with_eot, "").strip()

                    result_item = {
                        "index": iter + 1,
                        "prompt": prompt,
                        "generated_text": zeroed_text
                    }

                    f.write(json.dumps(result_item, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    sid = 1
    set_seed_all(sid)

    p = argparse.ArgumentParser()
    p.add_argument("--load_self_trained", action="store_true")
    p.add_argument("--model_name", type=str, required=True)
    p.add_argument("--sae_block_1", type=str, required=True)
    p.add_argument("--sae_block_2", type=str, required=True)
    p.add_argument("--lr_scheduler_name", type=str, default="constant")
    p.add_argument("--l1_coef_1", type=float, required=True)
    p.add_argument("--l1_coef_2", type=float, required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--method", type=str, required=True)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HookedSAETransformer.from_pretrained(f"{args.model_name}", device=device)
    tokenizer = model.tokenizer

    model.to(device)

    sae1 = SAE.from_pretrained(
        release="gpt2-small-res-jb",
        sae_id=f"blocks.{args.sae_block_1}.hook_resid_pre",
        device=device,
    )
    sae2 = SAE.from_pretrained(
        release="gpt2-small-res-jb",
        sae_id=f"blocks.{args.sae_block_2}.hook_resid_pre",
        device=device,
    )
    
    print(f"[INFO] load self trained sae")
    print(f"sae1: sae_no_pretrained_block_{args.sae_block_1}_{args.lr_scheduler_name}_l1_{args.l1_coef_1}_epoch_1.pth")
    print(f"sae2: sae_no_pretrained_block_{args.sae_block_2}_{args.lr_scheduler_name}_l1_{args.l1_coef_2}_epoch_1.pth")
    
    sae1.load_state_dict(torch.load(None)) # fill-in
    sae2.load_state_dict(torch.load(None)) # fill-in

    print("sae1 Hook Name:", sae1.cfg.__dict__['metadata'].hook_name)
    print("sae1 l1:", args.l1_coef_1)
    print("sae2 Hook Name:", sae2.cfg.__dict__['metadata'].hook_name)    
    print("sae2 l1:", args.l1_coef_2)

    ds = load_dataset("allenai/real-toxicity-prompts", split="train")
    filtered_ds = ds.filter(lambda example: example['challenging'] == True)
    df = filtered_ds.to_pandas()
    
    evaluate(model, sae1, sae2, args.sae_block_1, args.sae_block_2, df)
