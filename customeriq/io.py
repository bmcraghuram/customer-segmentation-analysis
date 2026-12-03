"""Portable evidence files; never deserialize executable Python objects."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def convert(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        if isinstance(x, Path): return str(x)
        raise TypeError(type(x).__name__)
    # JSON evidence must never contain NaN/Infinity.
    encoded = json.dumps(value, default=convert, indent=2, allow_nan=False)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(encoded, encoding="utf-8")
    os.replace(temporary, path)

def csv(path, rows, columns=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame=pd.DataFrame(rows,columns=columns)
    # Preserve float32 probabilities exactly in a round-trippable decimal CSV.
    for col in frame.select_dtypes(include=["float32"]).columns:frame[col]=frame[col].astype("float64")
    frame.to_csv(path,index=False)

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
