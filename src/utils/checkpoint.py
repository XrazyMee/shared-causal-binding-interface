from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.io import load_json, save_json


class CheckpointStore:
    """Persistent checkpoint & CSV store with automatic Google Drive mirroring."""

    def __init__(
        self,
        local_root: str | Path = "results/paper_full",
        drive_root: str | Path | None = "/content/drive/MyDrive/plato_experiments/results/paper_full",
    ) -> None:
        self.local_root = Path(local_root)
        self.local_root.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = self.local_root / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.drive_root: Path | None = None
        if drive_root is not None and os.path.isdir("/content/drive/MyDrive"):
            self.drive_root = Path(drive_root)
            (self.drive_root / "checkpoints").mkdir(parents=True, exist_ok=True)

    def _local_ckpt_path(self, key: str) -> Path:
        safe = key.replace("/", "__").replace(":", "_")
        return self.ckpt_dir / f"{safe}.json"

    def _drive_ckpt_path(self, key: str) -> Path | None:
        if self.drive_root is None:
            return None
        safe = key.replace("/", "__").replace(":", "_")
        return self.drive_root / "checkpoints" / f"{safe}.json"

    def exists(self, key: str) -> bool:
        lp = self._local_ckpt_path(key)
        if lp.exists():
            return True
        dp = self._drive_ckpt_path(key)
        if dp is not None and dp.exists():
            lp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dp, lp)
            return True
        return False

    def load(self, key: str) -> Any:
        lp = self._local_ckpt_path(key)
        if not lp.exists():
            dp = self._drive_ckpt_path(key)
            if dp is not None and dp.exists():
                shutil.copy2(dp, lp)
        return load_json(lp)

    def save(self, key: str, payload: Any) -> Path:
        lp = save_json(payload, self._local_ckpt_path(key))
        dp = self._drive_ckpt_path(key)
        if dp is not None:
            dp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(lp, dp)
        return lp

    def write_csv(self, rel_path: str, df: pd.DataFrame) -> Path:
        lp = self.local_root / rel_path
        lp.parent.mkdir(parents=True, exist_ok=True)
        tmp = lp.with_suffix(".tmp.csv")
        df.to_csv(tmp, index=False)
        os.replace(tmp, lp)
        self.mirror_file(lp, rel_path=rel_path)
        return lp

    def mirror_file(self, local_path: str | Path, rel_path: str | None = None) -> None:
        if self.drive_root is None:
            return
        lp = Path(local_path)
        if not lp.exists():
            return
        rel = Path(rel_path) if rel_path is not None else lp.relative_to(self.local_root)
        dp = self.drive_root / rel
        dp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(lp, dp)
