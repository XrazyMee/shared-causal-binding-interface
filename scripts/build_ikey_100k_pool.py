"""Build per-model 100,000-entity unpaired Wikipedia pools for the full Table 2 iKey baseline.

Downloads the English Wikipedia title index, filters out markup and all evaluation/anchor
vocabularies, and writes one disjoint 100,000-entity list per model under data/anchors/ikey_100k/.
"""

from __future__ import annotations

import argparse
import gzip
import random
import re
import urllib.request
from pathlib import Path

from src.data.vocab_filter import extract_vocab_terms
from src.utils.config import load_models_config
from src.utils.io import load_jsonl
from src.utils.logging_utils import get_logger

logger = get_logger("build_ikey_100k")

ENWIKI_TITLES_URL = "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-all-titles-in-ns0.gz"
_BULLET = re.compile(r"^\s*(?:\d{1,4}[\.\):]\s+|[-*•·]\s+|#+\s+)")
_MARKUP = re.compile(r"https?:|www\.|[|=<>\{\}\[\]\\@#_~^]")
_PAGE = re.compile(
    r"^(file|user|category|special|template|wikipedia|wp|help|portal|talk|image|draft|module|mediawiki|book|timedtext|"
    r"hidden category|media|project|wiktionary|commons|w|en)( talk)?\s*:",
    re.I,
)
_FURNITURE = {"main page", "special:random", "name", "link", "title", "example", "article", "list of articles"}


def _clean_title(s: str) -> str | None:
    s = s.replace("_", " ")
    s = re.sub(r"\s+", " ", _BULLET.sub("", s).strip().strip('"').strip())
    bad = (
        not 2 <= len(s) <= 60
        or _MARKUP.search(s) is not None
        or len(s.split()) > 8
        or not re.match(r"[A-Z0-9À-Þ]", s)
        or s.endswith((":", ",", ";"))
        or _PAGE.search(s) is not None
        or s.lower() in _FURNITURE
        or "Ã" in s
        or "Â" in s
        or "(disambiguation)" in s.lower()
        or s.lower().startswith("list of ")
    )
    return None if bad else s


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--n-per-model", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    models = [m["name"] for m in load_models_config(args.models_config)["core_models"]]
    out_dir = args.data_dir / "anchors/ikey_100k"
    out_dir.mkdir(parents=True, exist_ok=True)

    excluded: set[str] = set()
    for p in args.data_dir.rglob("*.jsonl"):
        if "ikey" in p.name:
            continue
        excluded.update(extract_vocab_terms(load_jsonl(p)))
    logger.info("Collected %d excluded evaluation/anchor vocabulary terms", len(excluded))

    gz_path = out_dir / "enwiki-latest-all-titles-in-ns0.gz"
    if not gz_path.exists():
        logger.info("Downloading Wikipedia titles -> %s", gz_path)
        urllib.request.urlretrieve(ENWIKI_TITLES_URL, gz_path)

    need = len(models) * args.n_per_model
    pool: list[str] = []
    seen: set[str] = set()
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        next(f, None)
        for line in f:
            t = _clean_title(line.strip())
            if t is None:
                continue
            tl = t.lower()
            if tl in seen or tl in excluded:
                continue
            seen.add(tl)
            pool.append(t)
            if len(pool) >= need * 2:
                break

    rng = random.Random(args.seed)
    rng.shuffle(pool)
    if len(pool) < need:
        raise RuntimeError(f"Only collected {len(pool)} clean titles; need {need}")

    for i, name in enumerate(models):
        chunk = pool[i * args.n_per_model : (i + 1) * args.n_per_model]
        out_p = out_dir / f"{name}.txt"
        out_p.write_text("\n".join(chunk) + "\n", encoding="utf-8")
        logger.info("Wrote %s (%d unique entities)", out_p, len(chunk))


if __name__ == "__main__":
    main()
