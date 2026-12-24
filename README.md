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
  <li>Implementation Details</li>
  <li>Additional Detoxification Results</li>
  <li>Ablation Study</li>
  <li>Human Evaluation</li>
</ol>
A. Implementation Details
B. Additional Detoxification Results
C. Ablation Study
D. Human Evaluation
E. Interpretability Analysis
F. Computational Cost and Efficiency
G. Generation Examples
H. Environments Environments
I. Code

---

### H. Experimental Environments

The requirements.txt file specifies the Python dependencies required to reproduce the experiments.

```bash
pip install -r requirements.txt
```

### I. Code (`src/`)

This directory contains the implementation of the proposed method and code associated with the experiments and analyses.
