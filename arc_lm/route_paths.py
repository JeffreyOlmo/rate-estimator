"""Keep the historical caps input law and its traces separate from the corrected law."""
import json
from pathlib import Path


def law_root(reference, name):
    root = Path(reference)
    if name == 'caps':
        return Path(json.loads((root/'caps_correction_pointer.json').read_text())['corrected_root'])
    return root


def trace_root(root, name):
    root = Path(root)
    return root/'corrected-caps' if name == 'caps' else root
