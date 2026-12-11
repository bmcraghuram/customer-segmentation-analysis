"""Validate tracked Python/notebooks, execute the evidence walkthrough, write a receipt.

No training, data acquisition, network calls or publication are performed here.
Run from a clean checkout with the lightweight audit dependencies installed.
"""
import argparse
import ast
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import warnings

import nbformat
from IPython.core.inputtransformer2 import TransformerManager
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "RESEARCH_WALKTHROUGH.ipynb"
EXECUTED = "RESEARCH_WALKTHROUGH_EXECUTED.ipynb"
RECEIPT = "RESEARCH_EXECUTION_RECEIPT.json"

def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args]).decode("utf-8")

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def source_audit():
    tracked = sorted(set(git("ls-files", "-z").split("\0")) - {""})
    python_files, notebooks, issues = [], [], []
    transformer = TransformerManager()
    for name in tracked:
        path = ROOT / name
        if name in (EXECUTED, RECEIPT) or path.suffix not in (".py", ".ipynb"):
            continue
        if path.is_symlink() or not path.is_file():
            issues.append({"path": name, "problem": "not an ordinary file"})
            continue
        try:
            if path.suffix == ".py":
                raw = path.read_bytes()
                tree = ast.parse(raw, filename=name)
                compile(raw, name, "exec", dont_inherit=True)
                python_files.append({"path": name, "sha256": digest(path),
                                     "lines": len(raw.splitlines()),
                                     "definitions": sum(isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) for n in ast.walk(tree))})
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=UserWarning)
                    book = nbformat.read(path, as_version=4)
                    nbformat.validate(book)
                codes = [cell for cell in book.cells if cell.cell_type == "code"]
                parsed = 0
                for i, cell in enumerate(book.cells):
                    if cell.cell_type != "code":
                        continue
                    try:
                        transformed = transformer.transform_cell(cell.source)
                        compile(transformed, name + ":cell" + str(i + 1), "exec", dont_inherit=True)
                        parsed += 1
                    except Exception as exc:
                        issues.append({"path": name, "cell": i + 1,
                                       "problem": type(exc).__name__, "line": getattr(exc, "lineno", None)})
                notebooks.append({"path": name, "sha256": digest(path), "cells": len(book.cells),
                                  "code_cells": len(codes), "compiled_cells": parsed})
        except Exception as exc:
            issues.append({"path": name, "problem": type(exc).__name__, "line": getattr(exc, "lineno", None)})
    return {"tracked_files": len(tracked), "python_files": python_files,
            "notebooks": notebooks, "issues": issues,
            "scope": "Parse and compile all tracked Python modules and IPython-transformed code cells; not a semantic, security or training audit. Magic bodies may be opaque to the compiler."}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="research_review")
    parser.add_argument("--kernel", default="python3")
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    out = (ROOT / args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    receipt_path = out / RECEIPT
    book_path = out / EXECUTED
    if book_path.exists():
        raise SystemExit("Output notebook already exists; choose a fresh output directory.")
    before = git("status", "--porcelain", "--untracked-files=no")
    if before.strip():
        raise SystemExit("Tracked checkout is dirty. Commit/stash changes or use a fresh checkout.")
    start = time.monotonic()
    receipt = {"schema_version": 1, "commit": git("rev-parse", "HEAD").strip(),
               "python": sys.version.split()[0], "kernel": args.kernel,
               "packages": {p: metadata.version(p) for p in
                            ("nbformat", "nbclient", "ipykernel", "ipython", "numpy", "pandas", "matplotlib")},
               "source_notebook_sha256": digest(SOURCE),
               "source_audit": source_audit(),
               "scope": "Fresh evidence-walkthrough execution only; no new training, independent inference or external validation."}
    os.environ["RESEARCH_BATCH"] = "1"
    os.environ["PYTHONHASHSEED"] = "0"
    try:
        book = nbformat.read(SOURCE, as_version=4)
        for cell in book.cells:
            if cell.cell_type == "code":
                cell.outputs = []
                cell.execution_count = None
        client = NotebookClient(book, timeout=args.timeout, kernel_name=args.kernel,
                                allow_errors=False, store_widget_state=False,
                                resources={"metadata": {"path": str(ROOT)}})
        client.execute()
        codes = [c for c in book.cells if c.cell_type == "code"]
        if not codes or any(c.execution_count is None for c in codes):
            raise RuntimeError("Unexecuted code cell")
        if any(o.output_type == "error" for c in codes for o in c.outputs):
            raise RuntimeError("Error output in executed notebook")
        if git("status", "--porcelain", "--untracked-files=no") != before:
            raise RuntimeError("Execution changed tracked files")
        nbformat.validate(book)
        nbformat.write(book, book_path)
        receipt["notebook_execution"] = {"status": "passed", "code_cells": len(codes),
            "executed_cells": len(codes), "outputs": sum(len(c.outputs) for c in codes),
            "image_outputs": sum(any(k.startswith("image/") for k in o.get("data", {})) for c in codes for o in c.outputs),
            "sha256": digest(book_path)}
    except Exception as exc:
        receipt["notebook_execution"] = {"status": "failed", "error_type": type(exc).__name__}
        # The actual traceback remains in the local console, not in a public receipt.
        import traceback
        traceback.print_exc()
    receipt["tracked_files_unchanged"] = git("status", "--porcelain", "--untracked-files=no") == before
    receipt["seconds"] = round(time.monotonic() - start, 3)
    receipt["status"] = ("passed" if receipt["notebook_execution"]["status"] == "passed"
                         and not receipt["source_audit"]["issues"] and receipt["tracked_files_unchanged"]
                         else "review_required")
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("Audit:", receipt["status"], "Python files:", len(receipt["source_audit"]["python_files"]),
          "notebooks:", len(receipt["source_audit"]["notebooks"]),
          "issues:", len(receipt["source_audit"]["issues"]),
          "execution:", receipt["notebook_execution"])
    return 0 if receipt["status"] == "passed" else 1

if __name__ == "__main__":
    raise SystemExit(main())
