"""Shared pieces for the MCI research notebooks."""
import os, json, nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

REPO = "Ryandran/mathematics-of-controlled-ignorance"
FOLDER = "research-notebooks"

def M(s): return new_markdown_cell(s.strip("\n"))
def C(s): return new_code_cell(s.strip("\n"))

def identity(nb_id, title, file, question, original, date="2026-11-30"):
    colab = f"https://colab.research.google.com/github/{REPO}/blob/main/{FOLDER}/{file}"
    return M(f"""
# {nb_id} — {title}

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab})

**Mathematics of Controlled Ignorance (MCI) · Self-contained research notebook**

| | |
|---|---|
| **Research ID** | {nb_id} |
| **Author** | Ryandra Narlan (independent researcher) |
| **Version / date** | 1.0 · {date} |
| **Research question** | {question} |
| **Programme pillar** | {original['pillar']} |
| **Provenance** | {original['provenance']} |
| **Research status** | Exploratory · **not peer-reviewed** · no original contribution claimed |
| **AI disclosure** | Prepared with AI assistance (Claude). Code was executed; every number shown is produced by the cells below. AI-generated reasoning is provisional until independently checked. |
| **Repository** | https://github.com/{REPO} |
| **License** | Code MIT · text CC BY 4.0 |

**How to use.** Open in Google Colab and choose *Runtime → Run all*. No external data are needed; all results regenerate from fixed seeds. Saved outputs are already visible without running.

**Contents.** 1 Background and hypotheses · 2 Mathematical formulation · 3 Conceptual illustration · 4 Experimental code · 5 Results tables · 6 Figures and interpretation · 7 Counterexamples · 8 Scientific audit and limitations · 9 Conclusion · 10 References
""")

SETUP = r'''
import sys, os, platform, warnings
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
%matplotlib inline
warnings.filterwarnings("ignore", category=RuntimeWarning)
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})
print("Python", sys.version.split()[0], "| NumPy", np.__version__, "| pandas", pd.__version__, "| matplotlib", matplotlib.__version__, "|", platform.system())
def pct_se(p, n):
    """Standard error of a percentage estimated from n independent trials."""
    return 100*np.sqrt(p*(1-p)/n)
def savefig(name):
    plt.tight_layout(); plt.savefig(f"figures/{name}.png", dpi=150, bbox_inches="tight"); plt.show()
'''

def interp(key, INTERP):
    return M(INTERP.get(key, f"**Interpretation ({key}).** _pending_"))

def build(cells, outdir, filename, timeout=3600):
    os.makedirs(outdir, exist_ok=True)
    nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                             "language_info": {"name": "python"}, "colab": {"provenance": []}})
    NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": outdir}}).execute()
    nbformat.write(nb, os.path.join(outdir, filename))
    return nb

def text_outputs(nb):
    out = []
    for i, c in enumerate(nb.cells):
        if c.cell_type != "code": continue
        for o in c.get("outputs", []):
            if o.get("output_type") == "error": out.append(f"[cell {i}] ERROR {o['ename']}: {o['evalue']}")
            t = o.get("text") or o.get("data", {}).get("text/plain")
            if t: out.append(f"[cell {i}]\n" + ("".join(t) if isinstance(t, list) else t))
    return "\n".join(out)

CHECKLIST = """
### D-011 experiment checklist
| Item | Status |
|---|---|
{rows}
"""
