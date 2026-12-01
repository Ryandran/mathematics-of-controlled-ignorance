"""python run.py <id> [<id> ...]  — build & execute research notebooks; print text outputs."""
import sys, json, os, importlib, hashlib
from common import build, text_outputs
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "research-notebooks")
NAMES = {"001": "MCI-001_Discovery_Quality_Score.ipynb", "002": "MCI-002_Discovery_Landscape.ipynb",
         "003": "MCI-003_Discovery_Gradient.ipynb", "004": "MCI-004_Residual_Driven_Discovery.ipynb", "005": "MCI-005_Adaptive_Representation_Expansion.ipynb", "006": "MCI-006_Discovery_Invariance.ipynb", "007": "MCI-007_Law_Distinguishability.ipynb", "008": "MCI-008_Open_Space_Discovery.ipynb", "009": "MCI-009_Minimum_Predictive_Representation_Dimension.ipynb", "010": "MCI-010_Law_Complexity_and_Chaotic_Dynamics.ipynb", "011": "MCI-011_Information_Theoretic_Lower_Bound.ipynb", "012": "MCI-012_Discovery_Gain.ipynb", "013": "MCI-013_Autonomous_Hypothesis_Generation.ipynb", "014": "MCI-014_Discovery_Geometry.ipynb", "015": "MCI-015_Adaptive_Contradiction_Search.ipynb", "016": "MCI-016_Collective_Anomaly_Discovery.ipynb", "017": "MCI-017_Collective_Blindness.ipynb", "018": "MCI-018_Unknown_Blind_Spots.ipynb", "019": "MCI-019_Adaptive_Epistemic_Expansion.ipynb", "020": "MCI-020_Boundary_of_Knowability.ipynb", "021": "MCI-021_Systematic_vs_Random_Discovery.ipynb", "022": "MCI-022_Dimension_Reduction_Paradox.ipynb", "023": "MCI-023_Exploration_Allocation.ipynb", "024": "MCI-024_Discovery_Leverage.ipynb", "025": "MCI-025_Structural_Knowledge_Transfer.ipynb", "026": "MCI-026_Universal_Structural_Basis.ipynb", "027": "MCI-027_Missing_Law_Prediction.ipynb", "028": "MCI-028_Meta_Law_Discovery.ipynb", "029": "MCI-029_Latent_Meta_Law_Discovery.ipynb", "030": "MCI-030_Universal_Invariants.ipynb"}
for nid in sys.argv[1:]:
    I = json.load(open(f"interp_{nid}.json")) if os.path.exists(f"interp_{nid}.json") else {}
    nb = build(importlib.import_module(f"nb{nid}").cells(I), OUT, NAMES[nid])
    txt = text_outputs(nb); open(f"out_{nid}.txt", "w").write(txt)
    print(f"=== {nid} ({len(I)} interpretations) sha={hashlib.sha256(txt.encode()).hexdigest()[:12]}"); print(txt)
