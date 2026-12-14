"""Filesystem locations shared by every depth-as-time script.

All locations can be overridden with environment variables, so nothing in the
code depends on a particular cluster layout:

    FLM_CKPT_DIR  released FLM/FMLM checkpoints, one HF snapshot directory per model
                  (FLM-B-LM1B, FMLM-B-LM1B, FLM-B-OWT, FMLM-B-OWT).
                  Default: <repo>/checkpoints
    FLM_DATA_DIR  held-out text used for MMD references (LM1B test parquet, OWT
                  validation shard). Default: <repo>/data
    FLM_OUT_DIR   where experiments read and write results.
                  Default: depth_as_time/results (the archived paper results)
"""

import os
import sys
from pathlib import Path

DAT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = DAT_ROOT.parent
RESULTS = Path(os.environ.get("FLM_OUT_DIR", DAT_ROOT / "results"))
CKPT_DIR = Path(os.environ.get("FLM_CKPT_DIR", REPO_ROOT / "checkpoints"))
DATA_DIR = Path(os.environ.get("FLM_DATA_DIR", REPO_ROOT / "data"))

# The upstream FLM modules (models.dit, utils) live at the repository root.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
