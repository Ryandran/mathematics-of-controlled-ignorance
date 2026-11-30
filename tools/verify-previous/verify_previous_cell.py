# ── Reproduction check of the preceding notebook (MCI decision D-012) ─────────
# Re-executes the previous notebook in a fresh kernel and compares its printed
# text and plain-text tables with the outputs stored in that file. The result below is
# computed, not asserted. Images and rich display outputs are not compared.
PREVIOUS = "__PREVIOUS__"
GITHUB_FALLBACK = "https://raw.githubusercontent.com/Ryandran/mathematics-of-controlled-ignorance/main/quarantine/__QDIR__/__PREVIOUS__"
TAG = "mci-reproduction-check"
import os, re, sys, difflib, platform, tempfile, importlib, urllib.request
if os.environ.get("MCI_NESTED_CHECK") == "1":
    print("Reproduction check skipped: this notebook is being re-executed inside another check.")
else:
    try:
        import nbformat
        from nbclient import NotebookClient
    except ImportError:
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nbformat", "nbclient", "ipykernel"], check=True)
        import nbformat
        from nbclient import NotebookClient
    if os.path.exists(PREVIOUS):
        path, source = os.path.abspath(PREVIOUS), "local file"
    else:
        path = os.path.join(tempfile.mkdtemp(), PREVIOUS); urllib.request.urlretrieve(GITHUB_FALLBACK, path); source = "GitHub copy (quarantine)"
    stored, rerun = nbformat.read(path, as_version=4), nbformat.read(path, as_version=4)
    def text_lines(nb):     # printed text + plain-text tables of all code cells, except reproduction-check cells and figures
        parts = []
        for c in nb.cells:
            if c.cell_type != "code" or TAG in c.metadata.get("tags", []): continue
            for o in c.get("outputs", []):
                if o.get("output_type") == "stream": parts.append(o.get("text", ""))
                elif o.get("output_type") in ("execute_result", "display_data"):
                    t = o.get("data", {}).get("text/plain", "")
                    t = "".join(t) if isinstance(t, list) else t
                    if t and not t.startswith("<Figure"): parts.append(t + "\n")
        return "".join(parts).splitlines()
    VERSION = re.compile(r"\d+\.\d+\.\d+")
    is_version_line = lambda l: len(VERSION.findall(l)) >= 2    # e.g. "3.13.5 2.3.5 1.17.0": environment report, expected to differ
    os.environ["MCI_NESTED_CHECK"] = "1"
    try:
        NotebookClient(rerun, timeout=3600, kernel_name="python3", resources={"metadata": {"path": os.path.dirname(path)}}).execute()
        status = "executed without error"
    except Exception as e:
        status = f"execution FAILED: {type(e).__name__}: {str(e).strip().splitlines()[-1][:200]}"
    finally:
        os.environ.pop("MCI_NESTED_CHECK", None)
    a, b = text_lines(stored), text_lines(rerun)
    diff = [l for l in difflib.unified_diff(a, b, "stored", "rerun", lineterm="", n=0) if not l.startswith(("---", "+++", "@@"))]
    vers = {m: getattr(importlib.import_module(m), "__version__", "?") for m in ["numpy", "scipy", "pandas", "matplotlib"] if importlib.util.find_spec(m)}
    print(f"Previous notebook : {PREVIOUS} ({source})")
    print(f"Environment       : Python {platform.python_version()} on {platform.system()}; " + ", ".join(f"{k} {v}" for k, v in vers.items()))
    print(f"Re-execution      : {status}")
    rest = [l for l in diff if not is_version_line(l[1:])]
    NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
    def close(x, y, rtol=1e-6, atol=1e-12):     # same words, numbers equal within tolerance (floating-point round-off)
        if NUM.sub("#", x) != NUM.sub("#", y): return False
        return all(abs(float(u) - float(v)) <= atol + rtol*abs(float(v)) for u, v in zip(NUM.findall(x), NUM.findall(y)))
    a2 = [l for l in a if not is_version_line(l)]; b2 = [l for l in b if not is_version_line(l)]
    within_tol = len(a2) == len(b2) and all(close(x, y) for x, y in zip(a2, b2))
    print(f"Text lines        : stored {len(a)}, re-run {len(b)}")
    print(f"Identical         : {not diff} (all lines)")
    print(f"Identical         : {not rest} (excluding environment/version-report lines: lines with two or more x.y.z tokens)")
    print(f"Equal within tol. : {within_tol} (also allowing numerical differences ≤ 1e-12 + 1e-6·|value|, i.e. floating-point round-off)")
    if diff:
        print(f"Differing lines   : {sum(l.startswith('-') for l in diff)} stored vs {sum(l.startswith('+') for l in diff)} re-run (first 20 shown)")
        for l in diff[:20]: print("   " + l[:160])
    print("Scope: internal reproduction of printed text and tables only (figures not compared); not an independent replication.")
