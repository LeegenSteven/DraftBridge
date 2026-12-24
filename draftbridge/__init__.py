"""DraftBridge: context retrieval for existing speculative decoders."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
# Weights and tokenizers are read from local directories.
os.environ.setdefault('HF_HUB_OFFLINE', '1')
# runtime/ holds the verification kernels and the DFlash backends (packages `model`, `paper`
# and `qwen_bridge`), third_party/ the pinned upstream sources.
for _path in (ROOT / 'third_party/SWIFT', ROOT / 'third_party/EAGLE', ROOT / 'runtime'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
