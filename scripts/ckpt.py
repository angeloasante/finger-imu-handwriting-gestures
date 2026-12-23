"""Save and load models as safetensors (weights) + a small JSON file (details)."""
import json
from pathlib import Path
from safetensors.torch import save_file, load_file
def save_ck(path, state, **meta):
    path = Path(path).with_suffix(".safetensors"); save_file({k: v.contiguous() for k, v in state.items()}, str(path)); json.dump(meta, open(path.with_suffix(".json"), "w"), indent=1); return path
def load_ck(path):
    path = Path(path).with_suffix(".safetensors"); return {"state": load_file(str(path)), **json.load(open(path.with_suffix(".json")))}
