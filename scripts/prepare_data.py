"""Verify bundled canonical datasets and build optional mechanism-control & two-hop splits."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data.control_datasets import (
    build_d1_4slot_unseen_extrapolation,
    build_d1_4slot_zeroshot,
    build_d2_distractor_pad,
    build_d4_box_swap_control,
)
from src.data.multihop_datasets import (
    build_paper_full_d5_fact2hop,
    build_paper_full_d6_dynamic2hop,
)
from src.utils.config import set_seed
from src.utils.io import load_jsonl, save_jsonl
from src.utils.logging_utils import get_logger

logger = get_logger("prepare_data")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-controls", type=int, default=200, help="Prompts per mechanism control split")
    parser.add_argument("--n-factual-twohop", type=int, default=2400, help="Candidate factual two-hop chains")
    parser.add_argument("--n-contextual-twohop", type=int, default=200, help="Contextual two-hop prompts")
    parser.add_argument("--skip-factual-twohop", action="store_true", help="Skip HuggingFace download for factual two-hop")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    data_dir = args.data_dir

    # 1. Verify bundled anchor, calibration, and core benchmark files
    expected = [
        "anchors/role_contrast_3slot.jsonl",
        "anchors/role_contrast_4slot.jsonl",
        "anchors/entity_anchors.jsonl",
        "anchors/ikey_entity_pool_8k.jsonl",
        "calibration/val_bind.jsonl",
        "benchmarks/basic.jsonl",
        "benchmarks/shuffled_order.jsonl",
        "benchmarks/multi_token.jsonl",
        "benchmarks/natural_context.jsonl",
    ]
    for rel in expected:
        p = data_dir / rel
        if not p.exists():
            raise FileNotFoundError(f"Expected bundled dataset not found: {p}")
        recs = load_jsonl(p)
        logger.info("Verified %-42s (%d records)", rel, len(recs))

    # 2. Build mechanism control splits
    ctrl_dir = data_dir / "controls"
    ctrl_dir.mkdir(parents=True, exist_ok=True)
    box_all = build_d4_box_swap_control(n=args.n_controls, seed=args.seed)
    save_jsonl([r for r in box_all if r["condition"] == "box_noswap"], ctrl_dir / "container_no_swap.jsonl")
    save_jsonl([r for r in box_all if r["condition"] == "box_swap"], ctrl_dir / "container_swapped.jsonl")
    pad_all = build_d2_distractor_pad(n=args.n_controls, seed=args.seed)
    save_jsonl(pad_all, ctrl_dir / "distractor_padding.jsonl")
    save_jsonl(build_d1_4slot_zeroshot(n=args.n_controls, seed=args.seed), ctrl_dir / "four_slot_seen.jsonl")
    save_jsonl(build_d1_4slot_unseen_extrapolation(n=args.n_controls, seed=args.seed), ctrl_dir / "four_slot_unseen.jsonl")
    logger.info("Saved mechanism control splits -> %s", ctrl_dir)

    # 3. Build contextual (and optionally factual) two-hop splits
    mh_dir = data_dir / "twohop"
    mh_dir.mkdir(parents=True, exist_ok=True)
    save_jsonl(build_paper_full_d6_dynamic2hop(n=args.n_contextual_twohop, seed=args.seed), mh_dir / "contextual_twohop.jsonl")
    if not args.skip_factual_twohop:
        save_jsonl(
            build_paper_full_d5_fact2hop(target_size=args.n_factual_twohop, seed=args.seed),
            mh_dir / "factual_twohop.jsonl",
        )
    logger.info("Saved two-hop splits -> %s", mh_dir)


if __name__ == "__main__":
    main()
