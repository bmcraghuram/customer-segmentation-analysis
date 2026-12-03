"""Audit handoff completeness and pretest-freeze semantic preservation."""
import json
import hashlib
from pathlib import Path
import subprocess
from customeriq.io import dump,read
from customeriq.config import ROOT,RUN,HANDOFF

required='''PROJECT_SUMMARY.md EXPERIMENT_INVENTORY.csv DATASET_PROVENANCE.md DATA_QUALITY_REPORT.json FEATURE_REGISTRY.csv SEGMENTATION_RESULTS.csv SEGMENT_PROFILES.csv STABILITY_RESULTS.csv REPRESENTATION_COMPARISON.csv RESPONSE_MODEL_RESULTS.csv MODEL_COMPARISON.csv MODEL_SELECTION_PROTOCOL.md FOUNDATION_MODEL_EVALUATION.csv NEURAL_MODEL_EVALUATION.csv ABLATION_RESULTS.csv CALIBRATION_RESULTS.csv CAMPAIGN_OPTIMIZATION_RESULTS.csv SELECTIVE_PREDICTION_RESULTS.csv SUBGROUP_ANALYSIS.csv ROBUSTNESS_RESULTS.csv STATISTICAL_ANALYSIS.json HYPOTHESIS_STATUS.json APPLICATION_TEST_RESULTS.json SYSTEM_ARCHITECTURE.md MODEL_CARDS.md RESEARCH_LIMITATIONS.md CONTRIBUTION_RECORD.md REPRODUCIBILITY.md REFERENCE_SOURCES.md ARTIFACT_MANIFEST.json FINAL_VALIDATION_REPORT.md RELEASE_CHECKLIST.md'''.split()
missing=[name for name in required if not (HANDOFF/name).exists()]
original=json.loads(subprocess.check_output(['git','show','e81fa79:runs/v1/selection_freeze.json'],cwd=ROOT))
preserved=original==read(RUN/'selection_freeze.json')
baseline_dataset=subprocess.check_output(['git','show','main:marketing_campaign.csv'],cwd=ROOT)
dataset_equal=hashlib.sha256(baseline_dataset).hexdigest()==hashlib.sha256((ROOT/'marketing_campaign.csv').read_bytes()).hexdigest()
original_files=['01_clean_features.py','02_encode_pca.py','03_cluster_comparison.py','04_stability.py','05_supervised_validation.py','06_sensitivity_check.py','Extended_Customer_Segmentation_Analysis.ipynb','technical_report.md','requirements.txt','LICENSE']
unchanged=subprocess.check_output(['git','diff','main','--',*original_files],cwd=ROOT)==b''
result={'status':'passed' if not missing and preserved and dataset_equal and unchanged else 'failed','required_handoff_files':len(required),'missing':missing,'pretest_freeze_semantics_unchanged':preserved,'freeze_commit':'e81fa79','baseline_dataset_bytes_unchanged':dataset_equal,'original_capstone_content_unchanged':unchanged,'figures':{ext:len(list((HANDOFF/'figures').glob('*.'+ext))) for ext in ['png','svg','pdf']},'screenshots':len(list((HANDOFF/'screenshots').glob('*.png'))),'byte_preservation_note':'gitattributes disables automatic text conversion for evidence SHA256; earlier freeze commit may differ only in CRLF serialization; parsed semantic equality explicitly verified'}
dump(RUN/'release_completeness.json',result)
print(json.dumps(result,indent=2))
assert result['status']=='passed'
