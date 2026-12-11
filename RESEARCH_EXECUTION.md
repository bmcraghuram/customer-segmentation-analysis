# Evidence execution and source validation

The research walkthrough is an executable reanalysis of archived results and implementation source. Running it does not retrain the models or establish new external evidence. The separately committed `EVIDENCE_REANALYSIS.json` records full-table numerical checks, including source Git blob identities.

## Execute locally

Use a fresh authorized checkout and Python 3.12 or later (3.14 for CustomerIQ's full training environment). Create a separate lightweight virtual environment. In PowerShell:

```powershell
python -m venv .venv-review
.\.venv-review\Scripts\python.exe -m pip install -r requirements-research-review.txt
.\.venv-review\Scripts\python.exe -m ipykernel install --sys-prefix --name research-audit
.\.venv-review\Scripts\python.exe scripts\audit_research.py --kernel research-audit
```

The runner parses every tracked Python source and notebook, records compilation issues, executes the walkthrough in a fresh kernel, checks all selector combinations, and writes a populated notebook and JSON execution receipt in `research_review/`. Use a new output directory for subsequent runs (`--output-dir research_review_2`). It does not modify original source/evidence or automatically publish anything. Inspect the receipt and output before adding only the two reviewed files to Git. Do not commit a failure as a passing result.

For interactive use, install JupyterLab and ipywidgets in this same isolated environment, then open the original walkthrough in JupyterLab. The batch run stores ordinary charts and tables; live controls require a running kernel.

## Validation boundaries

Compilation and numerical reanalysis are not a complete semantic code or security audit, and old notebook magics may invoke other languages that Python compilation cannot inspect. Full training requires the project's original environment, approved datasets, saved weights, and (for VisionTrust) the documented GPU workflow. Follow the original reproduction guide in the README. Keep restricted artifacts, full traces and credentials local. No model, dataset rights, experiment outcome or repository visibility changes are authorized by this runner.
