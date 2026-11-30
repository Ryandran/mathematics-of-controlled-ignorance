# MCI research notebooks

Each notebook is a self-contained research document. It has 10 numbered sections (background and hypotheses, mathematical derivation, conceptual illustration, experimental code, results tables, figures with interpretation, counterexamples, scientific audit and limitations, conclusion, references). All outputs and figures are saved inside the notebook. Open one in Google Colab and choose *Runtime → Run all* to regenerate everything from fixed seeds.

| ID | Title | Main result | Colab |
|---|---|---|---|
| MCI-001 | Discovery Quality Score | Training-only product score fails at moderate noise and does not improve with data (H1, H2 rejected) | [Open](https://colab.research.google.com/github/Ryandran/mathematics-of-controlled-ignorance/blob/main/research-notebooks/MCI-001_Discovery_Quality_Score.ipynb) |
| MCI-002 | Discovery Landscape: Two-Part Description Length | MDL principle illustrated; hand-built code loses to BIC; linear–sine confusion resolved by a wider observation range | [Open](https://colab.research.google.com/github/Ryandran/mathematics-of-controlled-ignorance/blob/main/research-notebooks/MCI-002_Discovery_Landscape.ipynb) |
| MCI-003 | Discovery Gradient | Faithful G(a) equals Mallows' Cp; beats original greedy; stricter rules predict better | [Open](https://colab.research.google.com/github/Ryandran/mathematics-of-controlled-ignorance/blob/main/research-notebooks/MCI-003_Discovery_Gradient.ipynb) |
| MCI-004 | Residual-Driven Discovery | Structure identifiable but greedy search misses it; best-subset BIC recovers it; exploratory signal of a missing term | [Open](https://colab.research.google.com/github/Ryandran/mathematics-of-controlled-ignorance/blob/main/research-notebooks/MCI-004_Residual_Driven_Discovery.ipynb) |
| MCI-005 | Adaptive Representation Expansion | Adaptive grammar = heredity principle; loses to a fixed list under a neutral distribution of truths; full search most accurate at 7.7× cost | [Open](https://colab.research.google.com/github/Ryandran/mathematics-of-controlled-ignorance/blob/main/research-notebooks/MCI-005_Adaptive_Representation_Expansion.ipynb) |
| MCI-006 | Discovery Invariance | Invariance rules out a varying proxy but cannot identify the mechanism unless environments perturb upstream variables; ICP names the proxy when the mechanism changes | [Open](https://colab.research.google.com/github/Ryandran/mathematics-of-controlled-ignorance/blob/main/research-notebooks/MCI-006_Discovery_Invariance.ipynb) |

Status of all notebooks: exploratory, not peer-reviewed, no original contribution claimed. Figures are also saved in `figures/`. Built by `tools/notebook-builder/`.
