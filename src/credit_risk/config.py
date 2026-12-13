"""Configuration loader and compute device detection (local CPU or Colab CUDA GPU)."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def find_repo_root(start: Path | None = None) -> Path:
    """Locate repository root by walking up until configs/config.yaml or pyproject.toml is found."""
    cur = (start or Path(__file__)).resolve()
    if cur.is_file():
        cur = cur.parent
    for candidate in [cur, *cur.parents]:
        if (candidate / "configs" / "config.yaml").exists() or (candidate / "pyproject.toml").exists():
            return candidate
    return Path.cwd().resolve()


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    config_file: Path
    raw_data: Path
    processed_data: Path
    artifacts_dir: Path
    plots_dir: Path


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration dictionary."""
    root = find_repo_root()
    cfg_path = Path(config_path) if config_path else root / "configs" / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_paths(cfg: dict[str, Any], root: Path | None = None) -> ProjectPaths:
    """Resolve all project paths relative to the repository root."""
    repo_root = root or find_repo_root()
    artifacts_dir = repo_root / "artifacts"
    plots_dir = artifacts_dir / "plots"
    raw_data = repo_root / cfg["data"]["raw_path"]
    processed_data = repo_root / cfg["data"]["processed_path"]

    for d in (raw_data.parent, processed_data.parent, artifacts_dir, plots_dir):
        d.mkdir(parents=True, exist_ok=True)

    return ProjectPaths(
        root=repo_root,
        config_file=repo_root / "configs" / "config.yaml",
        raw_data=raw_data,
        processed_data=processed_data,
        artifacts_dir=artifacts_dir,
        plots_dir=plots_dir,
    )


def detect_device(preference: str = "auto") -> str:
    """Return 'cuda' when a CUDA GPU is available and requested, otherwise 'cpu'."""
    pref = preference.lower().strip()
    if pref in ("cpu", "cuda"):
        return pref

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return "cuda"
        except Exception:
            pass
    return "cpu"
