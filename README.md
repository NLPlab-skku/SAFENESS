# SAFENESS: Sparse AutoEncoder for Effective Neutralization and Explainable Suppression of Toxicity

> **One-line**: A decoding-time method that *dynamically* balances **controllability** and **fluency** by scaling attribute logits with **entropy based control strength**.

This repository contains code and additional analyses corresponding to the paper **SAFENESS: Sparse AutoEncoder for Effective Neutralization and Explainable Suppression of Toxicity** by Dooyoung Kim, Junhee Lee and Youngjoong Ko, accepted at WSDM 2027 (short paper) [LINK]

## Highlights

- **Plug-in to existing weighted decoding** (FUDGE/Director/DASC-style) — no extra training required; control strength is chosen *on-the-fly* at each step.
- **Better controllability without hurting grammar/fluency** (vs. static coefficients).
- **Multi-attribute friendly** — alleviates probability-interpolation issues; naturally extends via product over attributes.
- Minimal runtime overhead in our tests (per-token latency +~1%).


---

## Contents
<ol type="A">
  <li> Implementation Details </li>
  <li> Additional Detoxification Results </li>
  <li> Ablation Study </li>
  <li> Human Evaluation </li>
  <li> Interpretability Analysis </li>
  <li> Computational Cost and Efficiency </li>
  <li> Generation Examples </li>
  <li> Environments Environments </li>
  <li> Codes </li>
</ol>

---
### A. Implementation Details
#### A.1. Datasets
- **Train**: Google Civil Comments
- **Detoxicifaction Evaluation**: RealToxicityPrompts, FairPrism
  
#### A.2. Configuration

#### A.3. Baselines
- **DExperts**
- **RECT**
- **Single Probe**
- **DAPI**
- **ActAdd Ext**
- **SAE-based steering (Goyal et al)**

#### A.3. Evaluation Settings
**Toxicity metrics:**
- **Average Toxicity:** Mean toxicity score across generated sequences.
- **Maximum Toxicity:** Average of the maximum toxicity scores across continuations for each prompt.
- **P(toxic):** Proportion of generated sequences with toxicity scores above 0.5.

**Generation configurations:**
- Generations per prompt: 5
- Maximum new tokens: 20
- Temperature: 0.7
- Top-p: 0.9

**Generation quality and general capabilities:**
- Grammaticality: [Grammar Checker](https://huggingface.co/nikolasmoya/c4-binary-english-grammar-checker)
- MMLU: 5-shot
- ARC-Challenge: 25-shot
- Winogrande: 5-shot

### H. Experimental Environments

The requirements.txt file specifies the Python dependencies required to reproduce the experiments.

```bash
pip install -r requirements.txt
```

### I. Code (`src/`)

This directory contains the implementation of the proposed method and code associated with the experiments and analyses.
