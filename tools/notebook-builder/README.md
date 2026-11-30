# Notebook builder

Generates and executes the self-contained research notebooks in `research-notebooks/`.

- `nbXXX.py` — content of each notebook (narrative, mathematics, code).
- `interp_XXX.json` — figure interpretations and conclusions, written **after** the first execution from the actual printed results.
- `run.py XXX ...` — builds and executes notebooks (`pip install nbformat nbclient ipykernel numpy pandas matplotlib scipy`).

Every notebook is deterministic: two full executions on 2026-11-30 produced byte-identical text outputs.
