# A Shared Causal Interface for Variable Binding Across Language Model Architectures

**Paper:** [[2612.32943] A Shared Causal Interface for Variable Binding Across Language Model Architectures](https://arxiv.org/abs/2612.32943)

Official implementation of **role-contrast Procrustes alignment ($\Phi_{\text{bind}}$)**, counterfactual variable-binding evaluation, and binding–semantic factorization controls across language model architectures, scales, and sequence-modeling paradigms.

## Method Overview

To test whether independently trained language models share a common residual-stream causal interface for dynamic variable binding, we:

1. **Isolate dynamic role contrasts**: rotate identical items across contextual roles and take post-block residual differences $\Delta b(e, k \to j) = h(e, j) - h(e, k)$, suppressing static entity identity.
2. **Fit closed-form scaled orthogonal alignment**: solve $\Phi_{\text{bind}}^{A \to B}(v) = s P_B R P_A^\top v$ via thin SVD ($R = L V^\top$, $s = \|Y\|_F / \|X\|_F$) across equal or mismatched residual widths without gradient training.
3. **Calibrate on held-out validation prompts**: select recipient gain $\alpha_B^*$ and active depth window $\mathcal{W}_B$ exclusively on the vocabulary-disjoint validation set (`data/calibration/val_bind.jsonl`).
4. **Evaluate via windowed counterfactual interchange**: distribute mapped role-change contrasts across recipient layers $\mathcal{W}_B$ with gain $\alpha_B^* / |\mathcal{W}_B|$ and measure counterfactual flip rate, relative recovery against within-model edits, logit-margin shift ($\Delta\text{LD}$), untouched-role accuracy, and valid-candidate rate.

## Repository Structure

```text
.
├── pyproject.toml                   # uv-managed Python dependencies & optional paradigm extras
├── configs/
│   ├── models.yaml                  # Core 5, cross-scale (1.7B–14B), cross-paradigm, & post-training models
│   └── experiment.yaml              # Anchor, calibration, intervention, and statistical settings
├── data/
│   ├── anchors/
│   │   ├── role_contrast_3slot.jsonl    # 1,800 three-slot role-contrast anchors
│   │   ├── role_contrast_4slot.jsonl    # 800 four-slot role-contrast anchors
│   │   ├── entity_anchors.jsonl         # 2,000 unique Wikipedia entities (1,500 fit / 500 unseen retrieval)
│   │   └── ikey_entity_pool_8k.jsonl    # 8,000-entity unpaired pool for iKey baseline
│   ├── calibration/
│   │   └── val_bind.jsonl               # 200 vocabulary-disjoint prompts for gain & depth calibration
│   └── benchmarks/
│       ├── basic.jsonl                  # Basic binding (400 prompts)
│       ├── shuffled_order.jsonl         # Shuffled-order binding (400 text-ordered prompts)
│       ├── multi_token.jsonl            # Multi-token entity binding (300 prompts)
│       └── natural_context.jsonl        # Natural-context container tracking (300 prompts)
├── src/
│   ├── alignment/
│   │   ├── procrustes.py            # Role-contrast & entity Procrustes, random/shuffled baselines
│   │   └── ikey_unpaired.py         # Unpaired iKey baseline (adapted from kunwuz/ikey, MIT)
│   ├── data/
│   │   ├── binding_datasets.py      # Anchor, validation, and core binding prompt builders
│   │   ├── control_datasets.py      # Container-swap, distractor padding, & four-slot controls
│   │   ├── multihop_datasets.py     # Factual and contextual two-hop benchmarks
│   │   └── vocab_filter.py          # Disjoint vocabulary & single-token filtering
│   ├── eval/
│   │   ├── metrics.py               # Flip rate, recovery, logit shift, CKA, principal angles
│   │   ├── runner.py                # Counterfactual interchange intervention runner
│   │   └── stats.py                 # McNemar, Wilcoxon, Holm–Bonferroni, bootstrap CIs
│   ├── models/
│   │   ├── loader.py                # Unified Hugging Face model/tokenizer loader
│   │   └── hooks.py                 # Residual-stream additive binding & bridge hooks
│   └── utils/                       # Checkpointing, config, I/O, logging, GPU memory helpers
└── scripts/
    ├── prepare_data.py              # Verify bundled datasets & generate control / two-hop splits
    ├── build_ikey_100k_pool.py      # Build full 100K/model unpaired Wikipedia pools (for Table 2 iKey)
    ├── fit_alignment.py             # Extract activations, val_bind calibration, fit maps & static retrieval
    └── evaluate.py                  # Run cross-architecture evaluation (1-tok + greedy gen + Holm stats)
```

## Environment Setup (`uv`)

We use [`uv`](https://docs.astral.sh/uv/) for fast, reproducible environment management. Python 3.10–3.13 and a CUDA-capable GPU are required.

```bash
# Install uv if not already available
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create the virtual environment and install all core dependencies
uv sync

# Optional: include flash-linear-attention for RWKV-7 cross-paradigm experiments
uv sync --extra paradigms
```

For gated Hugging Face models (such as Gemma-4), export your access token:

```bash
export HF_TOKEN="your_huggingface_token"
```

## Usage

All commands run directly inside the `uv`-managed environment via `uv run`:

```bash
# 1. Verify bundled anchor, calibration, and benchmark files and generate control / two-hop splits
uv run python scripts/prepare_data.py

# 2. Extract residual activations and fit role-contrast / entity / iKey alignments
uv run python scripts/fit_alignment.py --fit-ikey

# 3. Run cross-architecture counterfactual binding evaluation
uv run python scripts/evaluate.py
```

Single-pair or subset runs are supported via CLI flags:

```bash
# Fit a specific subset of models (from core_models, cross_scale_models, or cross_paradigm_models)
uv run python scripts/fit_alignment.py --models olmo3-7b qwen3-8b

# Evaluate a single directed pair
uv run python scripts/evaluate.py --source olmo3-7b --target qwen3-8b

# Reproduce Table 2 using frozen per-model peak layers and gains (Basic & Natural-context)
# Note: bundled ikey_entity_pool_8k.jsonl provides a lightweight 1,596-entity/model iKey reproduction;
# for the full 100K/model iKey baseline reported in Table 2, build and pass the 100K pools:
#   uv run python scripts/build_ikey_100k_pool.py
#   uv run python scripts/fit_alignment.py --fit-ikey --ikey-100k-dir data/anchors/ikey_100k
uv run python scripts/evaluate.py --paper-table2 --include-ikey
```

## License & Acknowledgments

Released under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).

The unpaired `iKey` baseline in `src/alignment/ikey_unpaired.py` adapts the official Identifiable Key algorithm from [`kunwuz/ikey`](https://github.com/kunwuz/ikey) (MIT License).

## Citation

```bibtex
@misc{xu2026sharedcausalinterface,
  title         = {A Shared Causal Interface for Variable Binding Across Language Model Architectures},
  author        = {Xinlong Xu and Yoshua Y. Li},
  year          = {2026},
  eprint        = {2612.32943},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.32943}
}
```
