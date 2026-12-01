from common import *

def cells(I):
    return [
identity("MCI-033", "Canonical Representation and Equivalence Classes", "MCI-033_Canonical_Representation_and_Equivalence_Classes.ipynb",
         "Can canonical keys compress a law library without merging distinct equivalence classes, and under which conditions is a key trustworthy?",
         {"pillar": "III — Expanding knowledge (organising a library of laws by equivalence)",
          "provenance": "Stage 33 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-033 proposes to store a library of linear laws by **equivalence class** rather than by raw representation. For the five 4×4 Jordan structures with eigenvalue −1, the nullity pair $(d_1, d_2)$ of $A + I$ is a complete key. The original:
- generates 1000 matrices by random integer unimodular shears (5 per matrix);
- finds 746 distinct raw matrices but only 5 keys, and reports a 99.3% "reduction" and 1,024,000 vs 8,120 bits;
- shows that a fixed rank tolerance fails under noise (the same design as MCI-032);
- notes that equivalence depends on the transformation group and that Jordan canonicalisation is discontinuous.

It states that the storage comparison is lossy and that the rank was checked numerically, not certified. Three questions follow:
- What does a *fair*, lossless comparison look like?
- When does numerical canonicalisation fail even without noise?
- Is the key complete for *any* query, or only within the assumed family?

The noise experiment repeats MCI-032's design; its threshold artefact is analysed there (MCI-032, H1) and not repeated here.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *Fair coding.* Most of the reported compression comes from discarding the coordinate change and from an int64 baseline. A lossless code (class + generating word) still beats an entropy-coded raw library, but by tens of percent, not 99%. | Test |
| **H2** | *Certified keys.* Floating-point rank keys fail without any noise once the integer coordinate changes are long enough (large entries); exact integer (fraction-free) rank never fails. | Test |
| **H3** | *Completeness is relative to the family.* The key $(d_1, d_2)$ assumes eigenvalue −1 with multiplicity 4. Out-of-family laws (other spectra) can produce the same key and are then silently merged with a library class. Adding the exact characteristic polynomial removes these collisions. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Original (established)
$[A] = \{TAT^{-1}: T \in GL(d)\}$. For $N = A + I$ nilpotent of size 4, $d_j = \dim\ker N^j = \sum_b \min(j, b)$ and $(d_1, d_2)$ separates the five partitions. Integer unimodular $T$ (products of elementary shears) keep integer entries, so exact arithmetic is available.

### 2.2 Description length (H1)
A lossless library must allow reconstruction of each stored matrix. Two codes are compared, with a fixed, shared decoder:
- **raw:** 16 integer entries per matrix, coded (i) as int64 (the original's baseline), (ii) at the empirical i.i.d. entropy of the entries (an idealised entropy coder), (iii) by LZMA on int16 bytes;
- **canonical + word:** class index ($\log_2 5$ bits) plus the generating word: 5 shears, each a position pair (12 options) and a multiplier (4 options), i.e. $5\log_2 48 = 27.9$ bits. Also coded by LZMA.

Dropping the word (the original's 8,120 bits) is a lossy code: it keeps the class and loses the coordinates. Code lengths for words are upper bounds, because different words can give the same $T$.

### 2.3 Exact vs floating rank (H2)
Repeated shears make entries of $TAT^{-1}$ grow roughly geometrically with the number of shears, and $T$ becomes ill-conditioned. A floating-point SVD computes singular values with errors of order $\varepsilon_{\mathrm{mach}}\|M\|$. Two failure modes follow:
- with an **absolute** tolerance (1e-8, as in the original), the computed "zero" singular values exceed the tolerance once $\|M\|$ is large, so nullities are underestimated;
- with a **relative** tolerance (NumPy's default, $\varepsilon_{\mathrm{mach}}\cdot\max(\text{dim})\cdot\sigma_{\max}$), the genuinely nonzero but small singular values of an ill-conditioned $TNT^{-1}$ can fall below it. Fraction-free Gaussian elimination (Bareiss, 1968) computes the rank of an integer matrix exactly using only integer arithmetic with bounded intermediate sizes.

### 2.4 Family-relative completeness (H3)
$(d_1, d_2)$ of $A + I$ only describes the eigenvalue −1. If −1 has algebraic multiplicity $m < 4$, the remaining spectrum is invisible to the key. For example, $\mathrm{diag}(J_2(-1), -2, -3)$ gives $(d_1, d_2) = (1, 2)$, the key of the regular class (4). A key that also contains the characteristic polynomial (exact integer coefficients) plus the nullity sequence of $A + I$ separates these. In general, completeness requires the nullity (Weyr/Segre) data for *every* eigenvalue.

*Status: §2.1, §2.3 (Bareiss) and §2.4 are established linear algebra; §2.2 is standard coding; the computations quantify them here.*
"""),
M("## 3. Conceptual illustration\nLeft: where the original's 126× storage reduction comes from. Right: an out-of-family law whose key coincides with a library class."),
C(SETUP),
C(r'''
import sys, scipy, lzma, math
from collections import Counter
import sympy as sp
print(sys.version.split()[0], np.__version__, scipy.__version__, matplotlib.__version__, sp.__version__)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.9))
lab_ = ["raw int64\n(original baseline)", "raw entropy-coded\n(lossless)", "class + word\n(lossless)", "class only\n(lossy)"]; v_ = [1024000, 47500, 30250, 2322]
ax[0].bar(lab_, v_, color=["#999999", "#4C72B0", "#55A868", "#C44E52"]); ax[0].set_yscale("log"); ax[0].set_ylabel("bits for 1000 matrices (illustrative)"); ax[0].set_title("Which baseline, which losses?")
ax[1].axis("off"); ax[1].set_title("Same key (d₁, d₂) = (1, 2)")
ax[1].text(.02, .55, "Library class (4):\n\n-1  1  0  0\n 0 -1  1  0\n 0  0 -1  1\n 0  0  0 -1", family="monospace", fontsize=10, va="center")
ax[1].text(.52, .55, "Out-of-family law:\n\n-1  1  0  0\n 0 -1  0  0\n 0  0 -2  0\n 0  0  0 -3", family="monospace", fontsize=10, va="center", color="#C44E52")
savefig("MCI-033_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-033 experiment (H0)
Code copied from the original (seeds 33 and 3301), with plot commands moved to Figure 1.
"""),
C(r'''
rng=np.random.default_rng(33)
parts=[(4,),(3,1),(2,2),(2,1,1),(1,1,1,1)]
def jordan(part):
 N=np.zeros((4,4),dtype=np.int64); j=0
 for b in part:
  for k in range(j,j+b-1): N[k,k+1]=1
  j+=b
 return N-np.eye(4,dtype=np.int64)
def key(A):
 N=A+np.eye(4); return tuple(4-np.linalg.matrix_rank(np.linalg.matrix_power(N,j),tol=1e-8) for j in (1,2))
refs=[jordan(p) for p in parts]; keys=[key(A) for A in refs]
assert len(set(keys))==5
def transform(A):
 T=np.eye(4,dtype=np.int64); I=T.copy()
 for _ in range(5):
  i,j=rng.choice(4,2,replace=False); s=int(rng.choice([-2,-1,1,2])); E=np.eye(4,dtype=np.int64); E[i,j]=s; Ei=np.eye(4,dtype=np.int64); Ei[i,j]=-s
  T=E@T; I=I@Ei
 assert np.array_equal(T@I,np.eye(4)); return T@A@I
labels=np.repeat(np.arange(5),200); mats=np.array([transform(refs[i]) for i in labels]); pred=[key(A) for A in mats]
assert all(k==keys[i] for k,i in zip(pred,labels))
raw=len({tuple(A.ravel()) for A in mats}); unique=[raw,1,len(set(pred))]
print('Classes, keys:',list(zip(parts,keys)))
print('Representations:',len(mats),'unique raw / spectrum / canonical:',unique)
print('Canonical reduction vs raw unique:',1-5/raw)
print('Fixed length code: 16 signed int64 entries per matrix =',len(mats)*16*64,'bits; 5 matrices + 3-bit IDs =',5*16*64+len(mats)*3,'bits (fixed known dimensions and record count; no reconstruction of original coordinates)')
rng=np.random.default_rng(3301); labels2=np.repeat(np.arange(5),1000)
Q,_=np.linalg.qr(rng.normal(size=(len(labels2),4,4))); base=Q@np.array(refs)[labels2]@Q.transpose(0,2,1); Z=rng.normal(size=base.shape)
levels=[0,.001,.01,.05,.1]; rows=[]
for s in levels:
 N=base+s*Z+np.eye(4); a=(np.linalg.svd(N,compute_uv=False)<=.1).sum(axis=1); b=(np.linalg.svd(N@N,compute_uv=False)<=.1).sum(axis=1)
 pred2=np.array([keys.index((i,j)) if (i,j) in keys else -1 for i,j in zip(a,b)])
 ok=pred2==labels2; accepted=pred2>=0; wrong=accepted&~ok
 rows.append([ok.mean(),wrong.mean(),(~accepted).mean(),wrong.sum()/accepted.sum() if accepted.any() else np.nan]); print(f'noise={s:g}: correct, wrong, abstain, conditional error = {np.round(rows[-1],6)}')
eps=np.logspace(-12,-1,12); A=-np.eye(2); B=np.broadcast_to(A,(12,2,2)).copy(); B[:,0,1]=eps
rawdist=np.linalg.norm(B-A,axis=(1,2)); J=A.copy(); J[0,1]=1
assert all(np.allclose(np.diag([e,1])@J@np.diag([1/e,1]),b,rtol=1e-14,atol=0) for e,b in zip(eps,B))
print('Raw distance range:',rawdist.min(),rawdist.max(),'canonical Jordan distance:',np.linalg.norm(J-A))
'''),
M(r"""
### 4.2 Part B — a fair, lossless storage comparison (H1)
Seed 3321. 1000 matrices with **uniform random** classes, generated exactly as in the original (5 shears, multipliers ±1, ±2), but the generating word is recorded. Reconstruction from (class, word) is verified for every matrix. Code lengths as in §2.2. The comparison is repeated for words of length 5, 10 and 20.
"""),
C(r'''
PAIRS = [(i_, j_) for i_ in range(4) for j_ in range(4) if i_ != j_]; SV = [-2, -1, 1, 2]
def apply_word(A_, word):
    T_ = np.eye(4, dtype=np.int64); Ti_ = T_.copy()
    for (pi_, si_) in word:
        i_, j_ = PAIRS[pi_]; s_ = SV[si_]; E_ = np.eye(4, dtype=np.int64); E_[i_, j_] = s_; Ei_ = np.eye(4, dtype=np.int64); Ei_[i_, j_] = -s_; T_ = E_@T_; Ti_ = Ti_@Ei_
    return T_@A_@Ti_
rng = np.random.default_rng(3321); rowsB = []
for L_ in [5, 10, 20]:
    recs = [(int(rng.integers(5)), [(int(rng.integers(12)), int(rng.integers(4))) for _ in range(L_)]) for _ in range(1000)]
    M_ = np.array([apply_word(refs[c_], w_) for c_, w_ in recs]); assert all(np.array_equal(apply_word(refs[c_], w_), m_) for (c_, w_), m_ in zip(recs, M_))
    cnt = Counter(M_.ravel().tolist()); p_ = np.array(list(cnt.values()))/M_.size; H_ = -(p_*np.log2(p_)).sum()
    dt = np.int16 if np.abs(M_).max() < 2**15 else (np.int32 if np.abs(M_).max() < 2**31 else np.int64)
    rec_bytes = bytes([c_ for c_, _ in recs]) + bytes([4*pi_ + si_ for _, w_ in recs for pi_, si_ in w_])
    rowsB.append(dict(word_length=L_, max_abs_entry=int(np.abs(M_).max()), distinct_raw=len({m_.tobytes() for m_ in M_}), raw_int64=M_.size*64, raw_iid_entropy=round(M_.size*H_), raw_lzma=8*len(lzma.compress(M_.astype(dt).tobytes(), preset=9)),
                      class_word_ideal=round(1000*(math.log2(5) + L_*math.log2(48))), class_word_lzma=8*len(lzma.compress(rec_bytes, preset=9)), class_only_lossy=round(1000*math.log2(5))))
TB = pd.DataFrame(rowsB); TB["lossless_saving_vs_entropy"] = 1 - TB.class_word_ideal/TB.raw_iid_entropy; TB["original_style_saving"] = 1 - (5*16*64 + 1000*3)/TB.raw_int64
print("Table B — code lengths in bits for 1000 matrices (reconstruction verified for all)"); print(TB.round(3).to_string(index=False))
'''),
M(r"""
### 4.3 Part C — floating vs exact canonical keys (H2)
Seed 3322. No noise. Word lengths 5–100, 200 matrices per length (40 per class), computed with Python integers (no overflow). Keys: (i) NumPy rank with the original absolute tolerance 1e-8; (ii) NumPy rank with its default relative tolerance; (iii) exact fraction-free (Bareiss) rank, validated against SymPy on 200 random integer matrices.
"""),
C(r'''
def bareiss_rank(M_):
    M_ = [[int(x) for x in row] for row in M_]; n_, m_ = len(M_), len(M_[0]); r_ = 0; prev = 1
    for c_ in range(m_):
        piv = next((i_ for i_ in range(r_, n_) if M_[i_][c_] != 0), None)
        if piv is None: continue
        M_[r_], M_[piv] = M_[piv], M_[r_]
        for i_ in range(r_ + 1, n_):
            for j_ in range(c_ + 1, m_): M_[i_][j_] = (M_[i_][j_]*M_[r_][c_] - M_[i_][c_]*M_[r_][j_])//prev
            M_[i_][c_] = 0
        prev = M_[r_][c_]; r_ += 1
        if r_ == n_: break
    return r_
rng = np.random.default_rng(3322)
for _ in range(200):
    X_ = rng.integers(-3, 4, size=(4, 4)); X_[:, 3] = X_[:, 0]*int(rng.integers(-2, 3)) if rng.random() < .5 else X_[:, 3]
    assert bareiss_rank(X_.tolist()) == sp.Matrix(X_.tolist()).rank()
print("Bareiss rank agrees with SymPy on 200 random integer matrices")
def int_word_apply(A_, word):
    T_ = [[int(i_ == j_) for j_ in range(4)] for i_ in range(4)]; Ti_ = [r_[:] for r_ in T_]
    for (pi_, si_) in word:
        i_, j_ = PAIRS[pi_]; s_ = SV[si_]
        T_ = [[T_[r_][c_] + (s_*T_[j_][c_] if r_ == i_ else 0) for c_ in range(4)] for r_ in range(4)]
        Ti_ = [[Ti_[r_][c_] - (s_*Ti_[r_][i_] if c_ == j_ else 0) for c_ in range(4)] for r_ in range(4)]
    A_ = [[int(x) for x in row] for row in A_]
    return [[sum(T_[r_][k_]*A_[k_][l_]*Ti_[l_][c_] for k_ in range(4) for l_ in range(4)) for c_ in range(4)] for r_ in range(4)]
def keys_three(B_):
    N_ = [[B_[i_][j_] + (1 if i_ == j_ else 0) for j_ in range(4)] for i_ in range(4)]; N2 = [[sum(N_[i_][k_]*N_[k_][j_] for k_ in range(4)) for j_ in range(4)] for i_ in range(4)]
    Nf, N2f = np.array(N_, dtype=float), np.array(N2, dtype=float)
    return ((4 - np.linalg.matrix_rank(Nf, tol=1e-8), 4 - np.linalg.matrix_rank(N2f, tol=1e-8)), (4 - np.linalg.matrix_rank(Nf), 4 - np.linalg.matrix_rank(N2f)), (4 - bareiss_rank(N_), 4 - bareiss_rank(N2)), max(abs(x) for row in N2 for x in row))
rowsC = []
for L_ in [5, 10, 20, 30, 40, 50, 60, 80, 100]:
    hit = np.zeros(3); mx = []
    for t_ in range(200):
        c_ = t_ % 5; B_ = int_word_apply(refs[c_], [(int(rng.integers(12)), int(rng.integers(4))) for _ in range(L_)]); kf, kd, ke, m2 = keys_three(B_)
        hit += [tuple(kf) == keys[c_], tuple(kd) == keys[c_], tuple(ke) == keys[c_]]
        if c_ in (0, 1): mx.append(float(m2))   # N² = 0 for the other three classes
    rowsC.append(dict(word_length=L_, float_tol_1e8=hit[0]/200, float_default_tol=hit[1]/200, exact_bareiss=hit[2]/200, median_max_entry_N2_classes_4_31=np.median(mx)))
TC = pd.DataFrame(rowsC); print("Table C — key accuracy without noise (200 matrices per word length)"); print(TC.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
'''),
M(r"""
### 4.4 Part D — is the key complete outside the family? (H3)
Seed 3323. **D1:** enumerate 4×4 integer block-diagonal laws in which −1 has algebraic multiplicity $m$ ∈ {0, 1, 2, 3} with every Jordan partition of $m$, completed by $4 - m$ other eigenvalues from a fixed list (−2, −3, −4, or a rotation block with eigenvalues ±i). For each: the original key $(d_1, d_2)$ and whether it equals a library key. **D2:** 1000 random out-of-family laws (uniform over the D1 structures, 5 random shears each) and 1000 in-family laws, keyed by the original key and by an augmented key = (exact characteristic polynomial, $d_1, \dots, d_4$), all in exact arithmetic.
"""),
C(r'''
def part_list(m_):
    return {0: [()], 1: [(1,)], 2: [(2,), (1, 1)], 3: [(3,), (2, 1), (1, 1, 1)]}[m_]
def build(part, others):
    A_ = np.zeros((4, 4), dtype=np.int64); k_ = 0
    for b_ in part:
        for i_ in range(k_, k_ + b_): A_[i_, i_] = -1
        for i_ in range(k_, k_ + b_ - 1): A_[i_, i_ + 1] = 1
        k_ += b_
    for o_ in others:
        if o_ == "rot": A_[k_:k_ + 2, k_:k_ + 2] = [[0, -1], [1, 0]]; k_ += 2
        else: A_[k_, k_] = o_; k_ += 1
    assert k_ == 4; return A_
OTHER = {0: [[-2, -3, -4, 2], ["rot", "rot"]], 1: [[-2, -3, -4], ["rot", -2]], 2: [[-2, -3], ["rot"]], 3: [[-2]]}
STRUCT = [(p_, o_) for m_ in range(4) for p_ in part_list(m_) for o_ in OTHER[m_]]
def exact_d(B_, upto=4):
    N_ = sp.Matrix(B_) + sp.eye(4); return tuple(4 - (N_**j_).rank() for j_ in range(1, upto + 1))
LIBKEYS = set(keys); rowsD1 = []
for p_, o_ in STRUCT:
    A_ = build(p_, o_); k2 = exact_d(A_.tolist(), 2)
    rowsD1.append(dict(partition_of_minus1=str(p_) if p_ else "—", other_eigenvalues=str(o_), key_d1_d2=k2, collides_with_library=k2 in LIBKEYS,
                       library_class=str(parts[keys.index(k2)]) if k2 in LIBKEYS else "—"))
TD1 = pd.DataFrame(rowsD1); print("Table D1 — original key of out-of-family laws"); print(TD1.to_string(index=False))
print("Out-of-family structures colliding with a library key:", int(TD1.collides_with_library.sum()), "of", len(TD1))
def aug_key(B_):
    M_ = sp.Matrix(B_); return (tuple(M_.charpoly().all_coeffs()), exact_d(B_, 4))
LIBAUG = {aug_key(r_.tolist()) for r_ in refs}
rng = np.random.default_rng(3323); rowsD2 = []
for fam in ["in-family", "out-of-family"]:
    for _ in range(1000):
        if fam == "in-family": c_ = int(rng.integers(5)); A_ = refs[c_]; truth_ = keys[c_]
        else: p_, o_ = STRUCT[int(rng.integers(len(STRUCT)))]; A_ = build(p_, o_); truth_ = None
        B_ = int_word_apply(A_, [(int(rng.integers(12)), int(rng.integers(4))) for _ in range(5)])
        k2 = exact_d(B_, 2); ka = aug_key(B_)
        rowsD2.append(dict(family=fam, orig_match=k2 in LIBKEYS, orig_correct=(k2 == truth_) if truth_ else not (k2 in LIBKEYS), aug_match=ka in LIBAUG, aug_correct=(ka in LIBAUG) if truth_ else not (ka in LIBAUG)))
TD2 = pd.DataFrame(rowsD2)
print("\nTable D2 — 1000 laws per family, exact arithmetic"); print(TD2.groupby("family")[["orig_match", "orig_correct", "aug_match", "aug_correct"]].mean().round(3).to_string())
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary of Parts B and C:"),
C(r'''
print(TB[["word_length", "raw_int64", "raw_iid_entropy", "class_word_ideal", "lossless_saving_vs_entropy", "original_style_saving"]].round(3).to_string(index=False)); print()
print(TC[["word_length", "float_tol_1e8", "float_default_tol", "exact_bareiss"]].to_string(index=False))
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(17, 3.8))
ax[0].bar(["raw unique", "spectrum", "canonical"], unique, color=["#999999", "#C44E52", "#55A868"]); ax[0].set(ylabel="distinct stored keys", title="Library deduplication")
R_ = np.array(rows); [ax[1].plot(levels, R_[:, k_], "o-", label=l_) for k_, l_ in enumerate(["correct", "wrong", "abstain"])]; ax[1].set(xlabel="noise SD", ylabel="fraction", title="Closed-library lookup (tolerance 0.1)"); ax[1].legend(fontsize=8)
ax[2].loglog(eps, rawdist, "o-", label="raw distance"); ax[2].loglog(eps, np.ones_like(eps), "s-", label="canonical Jordan distance"); ax[2].set(xlabel="coupling ε", ylabel="Frobenius distance", title="Discontinuity of canonicalisation"); ax[2].legend(fontsize=8)
fig.suptitle("Fig. 1 — MCI-033 as originally executed"); savefig("MCI-033_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — What a lossless library costs (H1)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4)); xx_ = np.arange(len(TB)); w_ = .16
for k_, (col_, lb_, cc_) in enumerate([("raw_int64", "raw int64", "#999999"), ("raw_iid_entropy", "raw, entropy-coded", "#4C72B0"), ("raw_lzma", "raw, LZMA", "#8172B3"), ("class_word_ideal", "class + word (lossless)", "#55A868"), ("class_only_lossy", "class only (lossy)", "#C44E52")]):
    ax[0].bar(xx_ + (k_ - 2)*w_, TB[col_], w_, color=cc_, label=lb_)
ax[0].set_yscale("log"); ax[0].set_xticks(xx_, [f"{L_} shears" for L_ in TB.word_length]); ax[0].set_ylabel("bits for 1000 matrices"); ax[0].legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.12)); ax[0].set_title("Code lengths")
ax[1].plot(TB.word_length, 100*TB.lossless_saving_vs_entropy, "o-", color="#55A868", label="lossless: class+word vs entropy-coded raw"); ax[1].plot(TB.word_length, 100*TB.original_style_saving, "s--", color="#C44E52", label="original: lossy vs int64")
ax[1].set(xlabel="shears per matrix", ylabel="saving (%)", ylim=(0, 105), title="Saving depends on what is kept and on the baseline"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 2 — Canonical storage, honestly costed"); savefig("MCI-033_fig2_coding")
'''),
interp("F2", I),
M("### Figure 3 — Certified versus floating keys (H2)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for col_, lb_, mk_ in [("float_tol_1e8", "float, tol 1e-8 (original)", "o-"), ("float_default_tol", "float, NumPy default tol", "s--"), ("exact_bareiss", "exact (Bareiss)", "^-")]: ax[0].plot(TC.word_length, TC[col_], mk_, label=lb_)
ax[0].set(xlabel="shears per matrix", ylabel="key accuracy (no noise)", ylim=(0, 1.05), title="Canonical key without any noise"); ax[0].legend(fontsize=8)
ax[1].semilogy(TC.word_length, TC.median_max_entry_N2_classes_4_31, "o-", color="#8172B3", label="median max |entry| of N²"); ax[1].semilogy(TC.word_length, 1e-8/2.2e-16*np.ones(len(TC)), "k--", label="‖M‖ at which ε‖M‖ reaches 1e-8")
ax[1].set(xlabel="shears per matrix", ylabel="median max |entry| of N² (classes (4), (3,1))", title="Entry growth"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 3 — A key is only as reliable as the arithmetic that computes it"); savefig("MCI-033_fig3_exact")
'''),
interp("F3", I),
M("### Figure 4 — Family-relative completeness (H3)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
cnt_ = TD1.groupby("collides_with_library").size(); ax[0].bar(["unique key / abstain", "collides with a library class"], [cnt_.get(False, 0), cnt_.get(True, 0)], color=["#55A868", "#C44E52"])
for i_, r_ in TD1[TD1.collides_with_library].reset_index(drop=True).iterrows(): ax[0].text(1, .5 + i_*.9, f"{r_.partition_of_minus1}+{r_.other_eigenvalues} → {r_.library_class}", ha="center", fontsize=6.5, color="white")
ax[0].set(ylabel="out-of-family structures", title="Original key on out-of-family laws (D1)")
g_ = TD2.groupby("family")[["orig_correct", "aug_correct"]].mean(); xx_ = np.arange(2)
ax[1].bar(xx_ - .2, g_.orig_correct, .4, color="#4C72B0", label="original key (d₁, d₂)"); ax[1].bar(xx_ + .2, g_.aug_correct, .4, color="#55A868", label="augmented key (charpoly + d₁…d₄)")
ax[1].set_xticks(xx_, g_.index); ax[1].set_ylim(0, 1.05); ax[1].set_ylabel("correct decision rate"); ax[1].legend(fontsize=8, loc="lower left"); ax[1].set_title("1000 laws per family (D2)")
fig.suptitle("Fig. 4 — A complete key is complete only for the family it assumes"); savefig("MCI-033_fig4_family")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's counterexamples remain valid (spectrum merges classes; group-dependent equivalence; discontinuity of the Jordan representative). Added: a 99% storage saving that is mostly discarded information; a canonical key that fails without noise; an out-of-family law silently merged with a library class."),
C(r'''
print(TB[["word_length", "raw_iid_entropy", "class_word_ideal", "class_only_lossy"]].to_string(index=False)); print()
print(TC[TC.word_length.isin([50, 80, 100])].to_string(index=False, float_format=lambda v: f"{v:.3g}")); print()
print(TD1[TD1.collides_with_library].to_string(index=False))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1; original 3.13.5, 2.3.5, 1.17.0) matched every printed value exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- Clear distinction between canonical representative and complete key; explicit statement that the storage example is lossy and that rank was not certified.
- Exact integer unimodular transformations with verified inverses.
- Group-dependence and discontinuity of canonical forms stated with exact examples.

**Findings**
1. *The storage comparison overstates compression.* Against an entropy-coded raw baseline, a lossless canonical code saves about a third, not 99%; the rest of the reported saving is discarded coordinate information and int64 padding.
2. *Numerical canonicalisation fails without noise* once entries grow; exact integer arithmetic does not. The original's "not certified" caveat matters.
3. *The key is complete only within the assumed family.* Out-of-family laws can share a key with a library class; an augmented key removes the collisions found here.
4. *The noise experiment duplicates MCI-032's design* (fixed rank tolerance 0.1); see MCI-032 H1 for the threshold analysis.
5. *Text-only audit statement* about MCI-032. The vault copy now contains the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim; original key reused in C–D) |
| No oracle in selection | Keys are computed from the matrix only; family membership is not given to the classifier in D2 |
| Standard baseline | Entropy and LZMA coding of raw data; exact (Bareiss) rank; characteristic polynomial |
| Misses and false discoveries | Collisions (false merges) and in-family recognition both reported |
| Uncertainty, seeds, saved figures | 200–1000 matrices per cell; seeds 33, 3301, 3321–3323 |

**Limitations.**
- 4×4 integer matrices; word code lengths are upper bounds (distinct words may give the same T); the i.i.d. entropy baseline ignores dependence between entries.
- D1 uses a small hand-chosen set of other eigenvalues; the augmented key is complete in general only with nullity data for every eigenvalue, which is not implemented here.
- No noisy out-of-family experiment (exact arithmetic only in Parts C–D).
"""),
interp("CONC", I),
M(r"""
## 10. References

- Bareiss, E. H. (1968). Sylvester's identity and multistep integer-preserving Gaussian elimination. *Mathematics of Computation, 22*(103), 565–578. https://doi.org/10.1090/S0025-5718-1968-0226829-0

**MCI records.** Audit: `quarantine/MCI-033/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-026 (MDL two-part codes), MCI-030 (invariants under noise), MCI-032 (threshold artefact, closure order).
"""),
]
