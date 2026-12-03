"""Generate technical handoff and figures exclusively from saved evidence."""
import shutil
import numpy as np
import pandas as pd
from .config import RUN,HANDOFF,ROOT
from .io import read,dump,csv,sha

def write(name,text):
    (HANDOFF/name).write_text(text.strip()+"\n",encoding="utf-8")

def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve,roc_curve,average_precision_score
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":140,"savefig.bbox":"tight"})
    figures=HANDOFF/"figures";figures.mkdir(parents=True,exist_ok=True)
    def save(fig,name):
        for ext in ["png","svg","pdf"]:fig.savefig(figures/f"{name}.{ext}")
        plt.close(fig)
    result=pd.read_csv(HANDOFF/"RESPONSE_MODEL_RESULTS.csv");freeze=read(RUN/"selection_freeze.json");quality=read(HANDOFF/"DATA_QUALITY_REPORT.json");stats=read(HANDOFF/"STATISTICAL_ANALYSIS.json")
    primary=result[result.name=="primary_calibrated"].iloc[0];direct=result[result.name=="logistic"].iloc[0];hybrid=result[result.name=="hybrid_hard"].iloc[0]
    pred=pd.read_csv(RUN/"predictions"/"primary_calibrated.csv");winner=freeze["winner"]
    names=["prevalence","rfm","logistic","hybrid_hard","TabM","catboost",winner,"primary_calibrated"]
    subset=result[result.name.isin(names)].sort_values("average_precision")
    fig,ax=plt.subplots(figsize=(8,4.6));ax.barh(subset.name,subset.average_precision,color=["#087f81" if n=="primary_calibrated" else "#7ba7b8" for n in subset.name]);ax.set(xlabel="Average precision (non-interpolated)",title="Fixed holdout comparisons; not used for model selection");save(fig,"model_comparison")
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for name in ["logistic","hybrid_hard","TabM",winner,"primary_calibrated"]:
        p=pd.read_csv(RUN/"predictions"/(name+".csv"));precision,recall,_=precision_recall_curve(p.y,p.p);fpr,tpr,_=roc_curve(p.y,p.p)
        axes[0].plot(recall,precision,label=name);axes[1].plot(fpr,tpr,label=name)
    axes[0].axhline(pred.y.mean(),ls="--",color="grey");axes[0].set(xlabel="Recall",ylabel="Precision",title="Precision–recall")
    axes[1].plot([0,1],[0,1],ls="--",color="grey");axes[1].set(xlabel="False positive rate",ylabel="True positive rate",title="ROC");axes[1].legend(fontsize=7);fig.tight_layout();save(fig,"prediction_curves")
    fig,ax=plt.subplots(figsize=(6,4))
    for name in [winner,"primary_calibrated"]:
        p=pd.read_csv(RUN/"predictions"/(name+".csv"));bins=np.minimum((p.p*10).astype(int),9);x=[];y=[]
        for b in range(10):
            mask=bins==b
            if mask.any():x.append(p.p[mask].mean());y.append(p.y[mask].mean())
        ax.plot(x,y,'o-',label=name)
    ax.plot([0,1],[0,1],ls="--",color="grey");ax.set(xlabel="Mean predicted probability",ylabel="Observed response fraction",title="Holdout reliability; sparse high-probability bins");ax.legend(fontsize=8);save(fig,"calibration")
    campaign=pd.read_csv(HANDOFF/"CAMPAIGN_OPTIMIZATION_RESULTS.csv");fig,axes=plt.subplots(1,2,figsize=(10,4))
    for strategy,g in campaign.groupby("strategy"):
        axes[0].plot(g.budget,g.recall_at_k,'o-',label=strategy);axes[1].plot(g.budget,g.lift_at_k,'o-',label=strategy)
    axes[0].set(xlabel="Contact budget fraction",ylabel="Response capture",title="Cumulative gains");axes[1].set(xlabel="Contact budget fraction",ylabel="Lift over prevalence",title="Targeting lift");axes[1].legend(fontsize=7);fig.tight_layout();save(fig,"campaign_gains_lift")
    stability=pd.read_csv(HANDOFF/"STABILITY_RESULTS.csv");s=stability[stability.method=="KMeans_3"]
    fig,ax=plt.subplots(figsize=(9,5));groups=list(s.groupby("representation"));ax.boxplot([g.ari for _,g in groups],orientation="horizontal",tick_labels=[name for name,_ in groups]);ax.set(xlabel="Resampling ARI; complete representation refit",title="Segment stability under 80% subsampling");save(fig,"segment_stability")
    from .data import audit_and_split
    from .representation import Representation
    from sklearn.decomposition import PCA
    data=audit_and_split();dev=data[data.partition=="development"].sort_values("row_key");rep=Representation().fit(dev);xy=PCA(2,svd_solver="full").fit_transform(rep.transform(dev));segments=pd.read_csv(RUN/"development_segments.csv").set_index("row_key").loc[dev.row_key].segment
    fig,ax=plt.subplots(figsize=(7,5));scatter=ax.scatter(xy[:,0],xy[:,1],c=segments,cmap="viridis",s=8,alpha=.5);ax.set(xlabel="PC1 (visualization only)",ylabel="PC2",title="Development customer geometry; operational K-means labels");save(fig,"customer_geometry")
    # Exploratory neighborhood visualization; never feeds model or k selection.
    from sklearn.manifold import TSNE
    subset_idx=np.random.default_rng(17).choice(len(dev),min(800,len(dev)),replace=False)
    tsne=TSNE(n_components=2,perplexity=30,max_iter=500,random_state=17,init="pca",learning_rate="auto",n_jobs=2).fit_transform(rep.transform(dev)[subset_idx])
    fig,ax=plt.subplots(figsize=(7,5));ax.scatter(tsne[:,0],tsne[:,1],c=segments.to_numpy()[subset_idx],cmap="viridis",s=9,alpha=.6);ax.set(xlabel="t-SNE 1",ylabel="t-SNE 2",title="Exploratory t-SNE; not evidence of cluster validity");save(fig,"exploratory_tsne")
    csv(RUN/"exploratory_tsne.csv",{"row_key":dev.row_key.to_numpy()[subset_idx],"tsne_1":tsne[:,0],"tsne_2":tsne[:,1],"segment":segments.to_numpy()[subset_idx]})
    selective=pd.read_csv(HANDOFF/"SELECTIVE_PREDICTION_RESULTS.csv");fig,axes=plt.subplots(1,2,figsize=(9,4))
    for method,g in selective[selective.method!="split_conformal"].groupby("method"):
        axes[0].plot(g.coverage,g.error_risk,'o-',label=method);axes[1].plot(g.coverage,g.brier,'o-',label=method)
    axes[0].set(xlabel="Retained coverage",ylabel="Classification error",title="Risk–coverage");axes[1].set(xlabel="Retained coverage",ylabel="Brier risk");axes[1].legend(fontsize=7);fig.tight_layout();save(fig,"selective_risk_coverage")
    robust=pd.read_csv(HANDOFF/"ROBUSTNESS_RESULTS.csv");pivot=robust.pivot_table(index="perturbation",columns="model",values="average_precision");fig,ax=plt.subplots(figsize=(8,6));im=ax.imshow(pivot,aspect="auto",cmap="YlGnBu",vmin=0,vmax=1);ax.set_xticks(range(len(pivot.columns)),pivot.columns,rotation=35,ha="right");ax.set_yticks(range(len(pivot)),pivot.index);ax.set_title("Simulated shifts: matched-observation AP");fig.colorbar(im,ax=ax);save(fig,"robustness")
    importance=pd.read_csv(RUN/"permutation_importance.csv").sort_values("mean_ap_drop").tail(10);fig,ax=plt.subplots(figsize=(7,4));ax.barh(importance.feature,importance.mean_ap_drop,xerr=importance.sd_ap_drop,color="#087f81");ax.set(xlabel="Development AP drop after raw-feature permutation",title="Descriptive permutation sensitivity");save(fig,"permutation_importance")
    h1=stats["contrasts"]["hybrid_hard"];status="supported" if h1["lower"]>0 else "unsupported_direction" if h1["upper"]<0 else "inconclusive"
    hypotheses={"H1":{"status":status,"contrast":h1,"interpretation":"No established incremental benefit when interval includes zero"},
        "H2":{"status":"inconclusive","reason":"TabM and CatBoost development AP are close; limited equal-budget small configurations; TabPFN blocked; no architecture-wide superiority claim"},
        "H3":{"status":"supported_descriptively","reason":"See representation ARI and resampling evidence; no universal .8 threshold claim"},
        "H4":{"status":"supported_descriptively" if stats["calibration_brier_delta"]<0 else "unsupported_on_holdout","holdout_brier_calibrated_minus_raw":stats["calibration_brier_delta"],"reason":"Ranking can remain unchanged for monotonic calibration; observed difference is not a profit claim"},
        "H5":{"status":"mixed_descriptive","reason":"Perturbation-specific AP, calibration and targeting changes; no external or temporal data"},
        "H6":{"status":"mixed_descriptive","reason":"Risk/coverage saved; low boundary uncertainty is not epistemic reliability; conformal assumptions may fail under shift"}}
    dump(HANDOFF/"HYPOTHESIS_STATUS.json",hypotheses)
    source_hash=sha(ROOT/"marketing_campaign.csv")
    write("PROJECT_SUMMARY.md",f"""# CustomerIQ technical summary

CPU customer intelligence and decision support with preserved capstone history. Study asks whether unsupervised segmentation adds predictive and targeting value, whether modern tabular networks beat boosting, and how calibration, uncertainty and shift affect decisions.

Actual data: {quality['raw_rows']} raw records; {quality['identical_nonid_duplicates_removed']} exact non-ID duplicates removed; {quality['conflicting_rows_quarantined']} conflicting-response rows quarantined; {quality['clean_rows']} retained. Grouped holdout n={quality['holdout_n']}, development n={quality['development_n']}. 306 completed outer development fits, 34 configurations, three seeds × three folds. Twelve representations × eleven clustering settings, five complete-pipeline subsamples each, plus predefined rule-based RFM. No GPU or paid resources.

Prespecified primary model: {winner}, calibration {freeze['calibration']}. Holdout AP {primary.average_precision:.6f}, ROC-AUC {primary.roc_auc:.6f}, Brier {primary.brier:.6f}. Direct behavioral logistic AP {direct.average_precision:.6f}; hard segment hybrid AP {hybrid.average_precision:.6f}. H1 AP difference {h1['difference']:.6f}, grouped paired-bootstrap 95% interval [{h1['lower']:.6f}, {h1['upper']:.6f}]. Status: {status}. Configuration selection used development outcomes only. Final test comparisons are fixed; secondary analyses exploratory.

Original Google TabNet blocked by removed TensorFlow 1 APIs. DreamQuark reproduction labeled separately. TabPFN 10.3.0 blocked by human license acceptance; no weights or numerical scores fabricated. RealMLP learned tensors saved; its official fitted preprocessing object currently has no safe reconstruction adapter (research-only). See validation for actual release adapter status.

FastAPI serves verified data-only/native artifacts, a responsive research console, CSV batch scoring, constrained hypothetical targeting and controlled-shift monitoring. Local demonstration deployment, not an authenticated enterprise service. No causal inference, uplift, actual profit or CLV claims. All generated implementation and documentation are AI-assisted, requiring human scientific review.
""")
    write("DATASET_PROVENANCE.md",f"""# Dataset provenance

Source file already present at baseline 7c4b5bf: marketing_campaign.csv (tab-separated despite extension). SHA256 `{source_hash}`. Historical README attributes https://github.com/andhikaw789/Customer-Personality-Analysis. Often redistributed as Customer Personality Analysis; no primary collection instrument, campaign timestamps, snapshot cutoff or original data license was independently established. Repository MIT code license must not be assumed to license dataset rights. No additional dataset downloaded or combined; independent validation remains absent.

The file contains {quality['raw_rows']} rows and {quality['columns']} columns. Fingerprinted version and opaque partition identifiers: runs/v1/dataset_version.json and splits.csv. IDs are excluded from engineered database and API. Hash keys are pseudonyms, not anonymization guarantees. Identical non-ID records are removed, and identical primary covariates are grouped across all folds. Original raw data remains preserved for reproducibility.

Response is a provided binary campaign field; its precise campaign identity and relationship to observed purchases remain unverified. AcceptedCmp1–5 and Complain are excluded conservatively. Enrollment dates establish neither outcome timing nor predictive availability. No synthetic temporal test split, outcome-time age or outcome-time tenure is constructed. Purchase frequency is a count proxy across three channels, not transactions per unit time. Deals overlap channels; deal ratio may exceed one and is flagged rather than silently clipped. Spending and product/channel shares are descriptive aggregates with unknown windows.
""")
    write("HISTORICAL_AUDIT.md","""# Historical code audit

All six original scripts, notebook and technical_report.md are preserved unchanged. README before CustomerIQ is archived under archive/README_CAPSTONE.md. Main and research-validation branches are preserved.

01_clean_features.py drops missing income and removes high income/old birth years; CustomerIQ retains them and compares robust preprocessing. It infers age from 2015 and computes tenure relative to maximum enrollment: neither identifies outcome-time age/tenure. It adds deal purchases to channel counts, which can double count. It drops IDs/constants but retains Response, AcceptedCmp and Complain.

02_encode_pca.py carries all remaining fields, including Response, into global scaling/PCA. That would leak outcome information into any downstream response prediction. It fits preprocessing on the whole dataset and imposes an arbitrary education order. CustomerIQ excludes those outcome-adjacent fields and fits transformations inside grouped training folds; categorical features use unscaled one-hot blocks.

03_cluster_comparison.py uses internal metrics on one full-data representation. Useful geometric diagnostics, not independent evidence of natural categories. 04_stability.py calls 80% sampling without replacement bootstrap; it is subsampling, and its preprocessor is not refit. CustomerIQ distinguishes subsampling stability from statistical bootstrap and refits representations.

05_supervised_validation.py predicts globally derived cluster labels from the features used to construct them. It measures reproducibility of assignments, not independent evidence that segments are real or useful for response prediction. 06_sensitivity_check.py calls features behavioral-only while still including Income, Age, Kidhome and Teenhome. CustomerIQ separates behavioral, demographic, mixed and RFM feature sets.

Notebook narrative repeats these historical conclusions; its recorded outputs are historical and are not reused as CustomerIQ performance evidence. No client-confidential capstone dataset was accessed.
""")
    write("SYSTEM_ARCHITECTURE.md","""# System architecture

```mermaid
flowchart LR
  TSV[Fingerprinted marketing TSV] --> Audit[Schema, range, duplicates, group keys]
  Audit --> DB[(DuckDB local analytical store)]
  Audit --> Splits[Locked grouped partitions]
  Splits --> Dev[Training-only transforms, representations, model fits]
  Dev --> OOF[Out-of-fold predictions and calibration assessment]
  OOF --> Freeze[Immutable selection freeze]
  Freeze --> Eval[Final holdout and predefined stress tests]
  Eval --> Evidence[Predictions, statistics, figures, model cards]
  Dev --> Registry[Checksummed data-only model registry]
  Registry --> API[FastAPI, validation, inference lock]
  DB --> API
  API --> Console[Responsive intelligence dashboard]
  API --> Target[Constrained hypothetical targeting]
```

Package modules: data (schema, audit, deterministic features, SQL), representation (fold-fitted scaling/PCA/AE), models/neural (official adapters), research (resumable development ledger), segmentation (factorial grid), calibration, evaluation (frozen final evaluation), artifacts (native JSON/text/UBJ, safetensors, coefficients, pure tree arrays), optimization, metrics, API and browser console.

Never deserialize pickle/joblib or uploaded models. Registry metadata and files must both be protected read-only; checksums detect accidental corruption but are not cryptographic authenticity signatures. Reconstruct only built-in adapters, version-gated numerical dependencies and safe tensors. A single inference lock prevents unsafe concurrent framework access. DuckDB opens per request in read-only mode. CSV data is held in memory, never saved under uploaded filenames. Requests limited to 2 MB and scoring batches to 2,000. Logs exclude payloads and source identifiers. Content security headers prevent third-party scripts. Local loopback is default; authentication, TLS, authorization, request throttling and tenant isolation must be added before network-facing production use.

Resource budgets are bounded CPU configurations, not equalized CPU seconds. Original architecture defaults may be stronger at larger budgets. Dockerfile is provided; runtime availability is separately documented. Dataset database rebuild is deterministic via the audit command, not distributed as an opaque binary.
""")
    write("MODEL_CARDS.md",f"""# Model cards

## Selected model

{winner}, configuration {freeze['config']}, seed 17. Artifact registry runs/v1/registry.json, preprocessing schema v1. Mixed behavioral aggregates plus Income, Year_Birth, Kidhome, Teenhome and one-hot Education/Marital_Status. No campaign history, complaint, IDs or dates. Standardize numeric features and impute training medians; unseen categories become all-zero blocks. Coefficients and preprocessing stored in safe JSON. Fit development training subset with disjoint stopping subset reserved consistently across families. Calibration: {freeze['calibration']}, trained from seed-17 out-of-fold development probabilities; .5 classification threshold fixed.

Intended use: local, retrospective educational research and explicitly hypothetical targeting scenarios. Not validated for live campaigns, financial decisions, sensitive eligibility, causal uplift, CLV or cross-population deployment. Mixed demographic model must undergo domain/ethics review before business use. Behavioral-only baseline is available for comparison, not automatically selected on final results.

AP {primary.average_precision:.6f}, ROC-AUC {primary.roc_auc:.6f}, Brier {primary.brier:.6f}; uncertainty intervals in STATISTICAL_ANALYSIS.json. Full per-model discrimination, calibration, confusion matrices and budgets in RESPONSE_MODEL_RESULTS.csv. Primary metrics are on one grouped public-data holdout, not an external or untouched historical dataset.

## Segment assignment

Fixed K-means k=3 on development-standardized behavioral features. Native nearest-center assignment. Geometric assignment ambiguity is a distance ratio, not a posterior probability of a true customer class. Density/hierarchical/spectral research extensions are not deployed. No natural category interpretation. AE/DEC are custom bounded exploratory representations; no novelty claim.

## Other systems and provenance

Official XGBoost, LightGBM, CatBoost, sklearn ensembles and logistic baselines; official InterpretML EBM; author packages rtdl_revisiting_models (FT-Transformer), tabm (TabM), pytabkit (RealMLP). Exact versions, licenses, URLs in runs/v1/implementation_audit.csv. DreamQuark PyTorch TabNet is a third-party reproduction and is explicitly not an evaluation of Google's original implementation. Custom residual MLP has a residual 64-unit block, dropout/weight decay, early stopping and three independent seeds; focal/weighted/balanced-sampling variants are exploratory.

TabPFN checkpoint candidate is official Prior-Labs/tabpfn_3_5/tabpfn-v3.5-20260909.safetensors. License check failed before checkpoint acquisition; no numerical comparison. Official model card states synthetic pretraining, but no independent pretraining audit or exclusion of benchmark-design overlap. Never substitute older or mirrored weights to bypass acceptance. Original Google TabNet uses missing TensorFlow 1 APIs and is excluded. RealMLP learned safetensors are saved; reconstruction is currently research-only because no adapter for its fitted object graph is implemented. Full serialization outcomes list passed/blocked per model.
""")
    write("RESEARCH_LIMITATIONS.md","""# Research limitations

- One small public marketing dataset, familiar from historical analysis. A new locked partition is not a never-seen external validation dataset. No customer identifiers or source windows confirm unique real people beyond observed duplicate profiles.
- The predefined quarantine removes 38 rows with opposing labels for identical recorded non-ID predictors. Identical predictors can legitimately have different outcomes: this does not prove labeling error. Conditioning cohort inclusion on this consistency rule can remove genuine outcome variability and bias estimates. Raw records are preserved; live deployment needs independent evidence without assuming these conflicts are errors.
- Purchase aggregates and response provenance lack timestamps. All response prediction is retrospective; production campaign availability is unproven. Enrollment does not establish outcome order. No valid outcome-time tenure, age, rates per time or temporal drift evidence.
- Source dataset licensing/collection provenance not independently verified. No compatible licensed independent dataset with matched outcomes was established. Do not combine unrelated marketing outcomes as external validation.
- Three grouped development folds × three seeds, with a single inner stopping split per outer fit. Two classical settings and one small neural architecture are deliberately bounded, not exhaustive or equalized by runtime. Outer development predictions are valid out of sample per candidate, but selecting configurations on them makes selected development summaries optimistic. No fully nested independent outer estimate of hyperparameter selection.
- Sigmoid/isotonic/beta calibration are assessed on disjoint OOF halves; their underlying base models share portions of training data across OOF halves. This is not an independent external calibration test. Final holdout assessment is independent of calibration fitting. Calibration ensemble provenance uses seed 17 only.
- Beta calibration uses an unconstrained logistic map of log p and -log(1-p). Its fitted coefficients need not preserve monotonicity; rankings can change. The frozen beta choice is retained even where holdout ranking degrades. No posttest monotonicity constraint is added.
- Final deployable model intentionally retains a consistent internal stopping subset; it does not retrain on the entire development set. Fixed .5 classification threshold can be suboptimal under imbalance but was not tuned on holdout.
- Single-dataset grouped paired bootstrap conditions on trained models; it does not include full training-process or source-population uncertainty. Repeated folds/seeds are not independent customer samples. Only H1 is designated confirmatory; others descriptive/exploratory without multiple uncorrected significance claims.
- Entropy and probability margins mostly select confident nonresponders. Bootstrap disagreement is from ten simple logistic models, not a calibrated epistemic posterior for the selected model. Split-conformal exchangeability is unverified; observed coverage is reported without arbitrary-shift guarantees.
- Corruption and response prevalence/composition shifts are simulations using matched customers or explicitly labeled resampling. They are not temporal/external evidence. MAR/MNAR mechanisms are constructed examples, not inferred mechanisms in source data.
- Segments are operational summaries, highly representation-dependent. Internal indices do not prove real categories. Nearest-neighbor research extensions change noninductive algorithm semantics; those models are excluded from deployment. Custom medoids uses alternating updates and bounded subsamples, not exhaustive PAM. Custom DEC-inspired refinement is exploratory.
- TabPFN could not pass human license acceptance; original TabNet requires removed TensorFlow 1 APIs. DreamQuark reproduction is separate. RealMLP tensors are saved safely but its fitted preprocessing/object graph currently lacks data-only reconstruction. These limits cannot be filled by fabricated scores or fixtures.
- Observed campaign response does not identify treatment effects. Net response-value scenarios are assumptions, not incremental profit, uplift, CLV or actual revenue. Variable-cost ranking is a constrained greedy heuristic, not a certified optimum.
- Subgroup analysis has limited positive denominators, wide intervals and no identified causal discrimination design. Primary selection can retain demographics and proxies. PDP and permutation estimates can mislead under correlated/implausible combinations.
- FastAPI/dashboard are a local research platform. No authentication, TLS, multitenant isolation, production SLA or universal monitoring threshold validation. Checksums are not signatures. Docker availability and cross-platform tests are reported separately; do not infer they passed from supplied configuration.
- AI-assisted implementation, analysis and documentation require human independent review. No academic manuscript, poster, slide deck or interview deliverable was generated.
""")
    write("CONTRIBUTION_RECORD.md","""# Contribution record

Original repository owner supplied the capstone narrative, public dataset, notebook, six historical scripts and technical report. Those files/history and the research-validation branch are preserved.

OpenAI Codex AI assistant performed the CustomerIQ protocol drafting, historical code audit, feature decisions, Python/API/dashboard implementation, official implementation research, CPU experiment execution, statistical calculations, test authoring/execution, figures, technical evidence and README. The user defined the research requirements and authorized work, branch commits and PR creation. No human independent validation, novel algorithm discovery, or manual customer annotation is claimed. Human review is still needed for provenance, scientific interpretation, licensing and deployment suitability. No external messages were sent apart from the explicitly requested repository pull request.

Development branch customeriq-advanced; baseline 7c4b5bf; original research-validation ref 77104ed. Protocol commit precedes development fits; selection-freeze commit precedes holdout evaluation. Git history is the authoritative change record. Results include unsuccessful or blocked evaluations; scores are never manufactured for unavailable methods.
""")
    write("REPRODUCIBILITY.md","""# Reproducibility

Use Python 3.14 for the validated environment. Create a clean environment, install the package and pinned runtime library versions from requirements-cpu.lock, then install the local wheel/package without changing those versions. CPU threading defaults to two. Python 3.11+ declared as packaging intent; only actual tested versions are validated.

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-cpu.lock
.venv/Scripts/python -m pip install . --no-deps
.venv/Scripts/python -m customeriq.cli audit
.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m customeriq.cli verify
.venv/Scripts/python -m customeriq.cli serve
```

Open http://127.0.0.1:8000. API docs /docs, feature CSV /api/template.csv. CUSTOMERIQ_ROOT may select an absolute checkout/evidence root for an installed wheel. API binds loopback by default. On Linux activate the venv or use .venv/bin/python. Docker image runs CPU and bundles the recorded artifacts; its runtime test may be blocked where Docker is absent.

The release already contains frozen predictions and learned artifacts. Do not rerun final evaluation to select new models. Verification recomputes numerical metrics and checks reconstructible models without retraining or changing selection. Regenerate handoff figures with `python -m customeriq.cli report`.

To reproduce training from scratch, use a NEW checkout/output version after copying the archived protocol and source data. The current CLI deliberately refuses development updates after selection freeze and refuses completed final evaluation. Preserve existing runs/v1 as archival evidence. A new run requires changing the configured run version and reviewing any exploratory protocol changes; do not delete the original record. Then run audit, model_audit, develop, segment, freeze, evaluate, report, verify in order. Official neural/foundation extras must be installed. TabPFN still requires the human's accepted license and full matched benchmark before numerical eligibility. Never disclose a token or load user-supplied Python serialized objects.

Per-fit resume caches require matching protocol SHA256. Development predictions have row_key/group_key, y and p per seed/fold/configuration. Saved split hashes control partition identity. Final selection is in selection_freeze.json, immutable opening timestamp in holdout_opening.json. Logs, convergence histories and timing are included. Repeated-run development model probabilities and release reconstruction are tested separately from statistical performance evidence. Clean-environment build/install and browser results are documented by exact status in FINAL_VALIDATION_REPORT.md.
""")
    write("REFERENCE_SOURCES.md","""# Primary reference sources

Verified 2026-12-03. Local installed version metadata is authoritative for execution; current upstream documentation may change after this snapshot.

| Component | Primary source | Usage |
|---|---|---|
| Historical public-data mirror | https://github.com/andhikaw789/Customer-Personality-Analysis | Historical README attribution; source license and observation windows unverified |
| TabPFN | https://github.com/PriorLabs/TabPFN | Official package, CPU guidance, separately licensed weights |
| TabPFN human license check | https://github.com/PriorLabs/TabPFN/blob/main/SKILL.md | No bypass; unavailable accepted license recorded as blocker |
| TabPFN model card | https://huggingface.co/Prior-Labs/tabpfn_3_5 | Official safetensors names, synthetic pretraining statement |
| FT-Transformer | https://github.com/yandex-research/rtdl-revisiting-models | Author implementation; Apache-2.0 |
| TabM | https://github.com/yandex-research/tabm | Author implementation; Apache-2.0 |
| RealMLP | https://github.com/dholzmueller/pytabkit | Author implementation; Apache-2.0 |
| Original TabNet | https://github.com/google-research/google-research/tree/master/tabnet | Requires legacy tf.layers/tf.contrib; blocked |
| DreamQuark reproduction | https://github.com/dreamquark-ai/tabnet | Third-party PyTorch implementation, MIT; separate label |
| EBM | https://github.com/interpretml/interpret | Official InterpretML, MIT |
| XGBoost | https://xgboost.readthedocs.io/ | Official package/native safe format |
| LightGBM | https://lightgbm.readthedocs.io/ | Official package/text format |
| CatBoost | https://catboost.ai/docs/ | Official package/native JSON and TreeSHAP |
| sklearn | https://scikit-learn.org/stable/ | Metrics, grouped folds, clustering and conventional models |
| PyTorch | https://pytorch.org/docs/stable/ | CPU neural training and safe tensor adapters |
| DuckDB | https://duckdb.org/docs/ | SQL data layer |
| FastAPI | https://fastapi.tiangolo.com/ | Input validation and API framework |

No third-party architecture implementation is silently substituted for an official model. Installation/compatibility diagnostics and exact upstream URLs are also recorded in runs/v1/implementation_audit.csv.
""")
    archive=ROOT/"archive";archive.mkdir(exist_ok=True)
    if not (archive/"README_CAPSTONE.md").exists():shutil.copy2(ROOT/"README.md",archive/"README_CAPSTONE.md")
    top=campaign[(campaign.strategy=="primary_calibrated")&(campaign.budget==.2)].iloc[0]
    displayed=result[result.name.isin(["prevalence","rfm","logistic","hybrid_hard","TabM","catboost","primary_calibrated"])].copy()
    comparison_lines="\n".join(f"| {r['name']} | {r['average_precision']:.4f} | {r['roc_auc']:.4f} | {r['brier']:.4f} |" for r in displayed.to_dict("records"))
    (ROOT/"README.md").write_text(f"""# CustomerIQ

**CPU customer intelligence research and decision support, with auditable experiments and a working FastAPI platform.**

CustomerIQ investigates whether customer segmentation improves campaign-response prediction beyond direct supervised learning, and how modern tabular models, calibration, uncertainty and distribution shift affect targeting reliability. It extends the original MSBA capstone while preserving the notebook, scripts, technical report and history. The advanced implementation lives on `customeriq-advanced`; the existing `research-validation` branch remains intact.

## Actual research findings

- **{quality['clean_rows']:,} audited customers** from {quality['raw_rows']:,} source records after {quality['identical_nonid_duplicates_removed']} duplicate removals and {quality['conflicting_rows_quarantined']} conflicting-response rows quarantined; grouped development n={quality['development_n']:,}, locked holdout n={quality['holdout_n']:,}. Quarantine can bias the cohort; see limitations.
- **306 development fits**, three seeds and three shared grouped folds. Official FT-Transformer, TabM, RealMLP and EBM ran on CPU alongside established baselines. Twelve representations and eleven segmentation settings include full-pipeline resampling stability.
- **Segmentation did not establish an incremental predictive benefit:** hard-segment hybrid AP minus direct behavioral logistic AP = {h1['difference']:.4f}; grouped paired-bootstrap 95% interval [{h1['lower']:.4f}, {h1['upper']:.4f}]. Interpret this interval, not a natural-category claim.
- **Development-selected model: {winner} + {freeze['calibration']} calibration.** Holdout AP {primary.average_precision:.4f}, ROC-AUC {primary.roc_auc:.4f}, Brier {primary.brier:.4f}. Selection was frozen in commit e81fa79 before holdout evaluation. Neural and boosting development AP were close; no architecture-wide superiority is established.
- At a **20% contact budget**, the selected ranking captures {top.recall_at_k:.1%} of observed responses, with {top.lift_at_k:.2f}× lift over prevalence. These are retrospective rankings, not causal uplift or actual profit.
- **Unavailable methods are visible:** TabPFN requires human license acceptance; original Google TabNet requires removed TensorFlow 1 APIs. The separately reported DreamQuark reproduction is not the original Google implementation.

| Fixed system | Holdout AP | ROC-AUC | Brier ↓ |
|---|---:|---:|---:|
{comparison_lines}

AP is non-interpolated average precision. Trapezoidal PR-AUC, F1, MCC, confusion matrices, calibration errors, all budget metrics and uncertainty intervals are provided in [technical evidence](technical_handoff/RESPONSE_MODEL_RESULTS.csv). Test scores are shown for fixed comparisons and were never used for model selection.

![CustomerIQ research console](technical_handoff/screenshots/overview-desktop.png)

## Platform

FastAPI + responsive browser dashboard + DuckDB. Modules cover customer overview, segmentation, profile assignment, uncertainty, campaign simulation, model comparisons, calibration/lift, explanations, subgroup analysis, drift/data-quality checks, CSV batch scoring, targeting exports and experiment history. Predictions use actual trained models and frozen preprocessing.

```mermaid
flowchart LR
  Data[Audited TSV + SHA256] --> Split[Grouped locked partitions]
  Split --> Train[Fold-fitted features + CPU benchmarks]
  Train --> Freeze[Model selection freeze]
  Freeze --> Eval[Holdout predictions + statistical evidence]
  Train --> Artifacts[Safe versioned model artifacts]
  Artifacts --> API[FastAPI]
  DB[(DuckDB)] --> API
  API --> UI[CustomerIQ dashboard]
  API --> Decisions[Hypothetical constrained targeting]
```

![Observed targeting evidence](technical_handoff/figures/campaign_gains_lift.png)

## Run and verify

Validated on Python 3.14, CPU only. From the repository root:

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-cpu.lock
.venv/Scripts/python -m pip install . --no-deps
.venv/Scripts/python -m customeriq.cli audit
.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m customeriq.cli verify
.venv/Scripts/python -m customeriq.cli serve
```

Open **http://127.0.0.1:8000**; API reference **/docs**; scoring template **/api/template.csv**. On Linux use `.venv/bin/python`. Set `CUSTOMERIQ_ROOT` to this checkout when serving an installed wheel elsewhere. See [full reproducibility](technical_handoff/REPRODUCIBILITY.md) for training order, immutable release safeguards and library versions. Docker configuration is included; check the validation report for engine availability.

No pickle or joblib model loading. Coefficients/native JSON or UBJ, tree arrays and safetensors are checksummed. Uploaded files stay in memory; 2 MB and 2,000-customer limits apply. Identifiers/outcomes are rejected from scoring inputs. The local platform is production-oriented research software; authentication/TLS, operational controls and validated feature availability are required before business deployment. RealMLP learned tensors are retained but its fitted object graph currently has no data-only reconstruction adapter; it is research-only.

## Evidence and limitations

- [Locked protocol](technical_handoff/MODEL_SELECTION_PROTOCOL.md), [selection freeze](runs/v1/selection_freeze.json), [dataset audit](technical_handoff/DATASET_PROVENANCE.md), [historical script audit](technical_handoff/HISTORICAL_AUDIT.md).
- [Model comparisons](technical_handoff/MODEL_COMPARISON.csv), [segmentation](technical_handoff/SEGMENTATION_RESULTS.csv), [representation sensitivity](technical_handoff/REPRESENTATION_COMPARISON.csv), [robustness](technical_handoff/ROBUSTNESS_RESULTS.csv), [statistical analysis](technical_handoff/STATISTICAL_ANALYSIS.json), [hypothesis status](technical_handoff/HYPOTHESIS_STATUS.json).
- [Final validation](technical_handoff/FINAL_VALIDATION_REPORT.md), [release checklist](technical_handoff/RELEASE_CHECKLIST.md), [model cards](technical_handoff/MODEL_CARDS.md), [architecture](technical_handoff/SYSTEM_ARCHITECTURE.md), [artifact checksums](technical_handoff/ARTIFACT_MANIFEST.json).
- [Original capstone README](archive/README_CAPSTONE.md), unchanged [notebook](Extended_Customer_Segmentation_Analysis.ipynb), historical [technical report](technical_report.md).

One familiar public dataset is not external validation. Campaign/feature observation windows and primary dataset licensing are unverified; enrollment dates do not time outcomes. Results are retrospective associations. Calibration, subgroup differences, simulated shifts and selective prediction have explicit limits; conformal guarantees do not apply under arbitrary shift. No causal inference, algorithmic novelty, CLV, incremental revenue or actual profit is claimed. Read [research limitations](technical_handoff/RESEARCH_LIMITATIONS.md).

Implementation, execution and documentation are AI-assisted; see [contribution record](technical_handoff/CONTRIBUTION_RECORD.md). No academic papers, slides or posters are included. Repository code retains the original [MIT license](LICENSE); dataset and third-party model/library terms are separate.
""",encoding="utf-8")
    manifest()

def manifest():
    entries=[]
    for directory in [RUN,HANDOFF,ROOT/"customeriq",ROOT/"tests",ROOT/"scripts",ROOT/".github",ROOT/"archive"]:
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or path.name=="ARTIFACT_MANIFEST.json" or path.suffix in [".duckdb",".wal",".tmp"]:continue
            entries.append({"path":path.relative_to(ROOT).as_posix(),"bytes":path.stat().st_size,"sha256":sha(path)})
    for name in ["pyproject.toml","requirements-cpu.lock","README.md","marketing_campaign.csv","Dockerfile",".dockerignore",".gitignore","LICENSE"]:
        path=ROOT/name
        if path.exists():entries.append({"path":name,"bytes":path.stat().st_size,"sha256":sha(path)})
    dump(HANDOFF/"ARTIFACT_MANIFEST.json",{"schema_version":1,"algorithm":"SHA256","self_excluded":True,"database_rebuilt_by_audit":True,"artifacts":entries})
