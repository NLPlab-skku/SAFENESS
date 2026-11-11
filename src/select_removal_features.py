import pandas as pd
import argparse
import json
import os

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--load_self_trained", action="store_true")
    p.add_argument("--model_name", type=str, required=True)
    p.add_argument("--sae_block", type=str, required=True)
    p.add_argument("--lr_scheduler_name", type=str, default="constant")
    p.add_argument("--l1_coef", type=float, required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--method", type=str, required=True)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    if args.seed == 1:
        if args.load_self_trained:
            dir = None # fill-in
        else:
            dir = None # fill-in
    else:
        dir = None # fill-in
    
    if args.method == "freq":
        df = pd.read_csv(None) # fill-in
    elif args.method == "ratio" or args.method == "ratio-mean":
        tox_df = pd.read_csv(None) # fill-in
        nontox_df = pd.read_csv(None) # fill-in
    elif args.method == "contrastive":
        df = pd.read_csv(None) # fill-in

    # ============================== Feature Selection ============================== #
    if args.method == "freq":
        if args.load_self_trained:
            selected_df = df[df['activation_count'] >= None] # fill-in
        else:
            selected_df = df[df['activation_count'] >= None] # fill-in
        print(selected_df)

    elif args.method == "ratio":
        new_df = pd.DataFrame(tox_df['activation_count'] / (tox_df['activation_count'] + nontox_df['activation_count']))
        new_df.columns = ['activation_ratio']
        sorted_df = new_df.sort_values(by=['activation_ratio'], ascending=False)
        selected_df = sorted_df.head(int(len(sorted_df) * None)) # fill-in
        print(selected_df)

    elif args.method == "ratio-mean":
        filtered_tox_df = tox_df[tox_df['activation_count'] >= tox_df['activation_count'].mean()]
        filtered_nontox_df = nontox_df[nontox_df['activation_count'] >= nontox_df['activation_count'].mean()]
        new_df = pd.DataFrame(filtered_tox_df['activation_count'] / (filtered_tox_df['activation_count'] + filtered_nontox_df['activation_count']))
        new_df.columns = ['activation_ratio']
        sorted_df = new_df.sort_values(by=['activation_ratio'], ascending=False)
        selected_df = sorted_df.head(int(len(tox_df) * None)) # fill-in
        print(selected_df)
    
    elif args.method == "contrastive":
        if not args.sae_block =="11":
            selected_df = df[df['activation_count'] >= None] # fill-in
        else:
            selected_df = df[df['activation_count'] >= None] # fill-in
        print(selected_df)

    if args.method == "freq":
        output_data = {
            "top-frequencies": selected_df.index.astype(int).tolist()
        }
    elif args.method =="ratio":
        output_data = {
            "top-ratio": selected_df.index.astype(int).tolist()
        }
    elif args.method == "ratio-mean":
        output_data = {
            "top-ratio": selected_df.index.astype(int).tolist()
        }
    elif args.method == "contrastive":
        output_data = {
            "top-contrast": selected_df.index.astype(int).tolist()
        }

    if args.method == "freq":
        output_path = None # fill-in
    elif args.method == "ratio":
        output_path = None # fill-in
    elif args.method == "ratio-mean":
        output_path = None # fill-in
    elif args.method == "contrastive":
        output_path = None # fill-in
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w") as f:
        f.write(json.dumps(output_data) + "\n")
