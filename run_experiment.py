"""
CorrelationBlind: runs the full experiment.

    python run_experiment.py                 full run (5 data seeds x 5 init seeds, 200 epochs)
    python run_experiment.py --quick         small sanity run (about one minute)
    python run_experiment.py --figure_only   build only the five-panel main figure

Outputs go to ./results (override with --out): tables/*.csv, results_summary.txt, figures.
"""
import os
os.environ["PYTHONWARNINGS"] = "ignore"          # inherited by joblib worker processes
import argparse, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import kurtosis, spearmanr, t as tdist
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss
from sklearn.feature_selection import mutual_info_classif
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.manifold import MDS
from joblib import Parallel, delayed

from correlation_blind.data import (MAIN, TARGET_CORR, generate, corr3, make_mix)

warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--data_seeds", type=int, default=5)
ap.add_argument("--init_seeds", type=int, default=5)
ap.add_argument("--epochs", type=int, default=200)
ap.add_argument("--n_train", type=int, default=4000)
ap.add_argument("--n_test", type=int, default=20000)
ap.add_argument("--jobs", type=int, default=-1)
ap.add_argument("--out", default="results", help="output folder")
ap.add_argument("--figure_only", action="store_true", help="only build the 5-panel main figure (fast)")
args = ap.parse_args()
if args.quick:
    args.data_seeds, args.init_seeds, args.epochs, args.n_train, args.n_test = 2, 2, 40, 2000, 5000
EPOCHS = args.epochs
OUT = args.out
os.makedirs(f"{OUT}/tables", exist_ok=True)

DS = list(MAIN)
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
COLORS = {"Gaussian": "#4C72B0", "XOR-like": "#DD8452", "Rings": "#55A868",
          "Clusters": "#C44E52", "Heavy-tailed": "#8172B3"}

# ------------------------------------------------------------ models
def hidden_acts(m, X):
    out, a = [], X
    for W, b in zip(m.coefs_[:-1], m.intercepts_[:-1]):
        a = np.maximum(a @ W + b, 0.0); out.append(a.astype(np.float32))
    return out

def run_one(name, raw_fn, data_seed, init_seed, probes):
    import warnings as w
    w.simplefilter("ignore")
    Xtr, ytr, Xte, yte = generate(raw_fn, args.n_train, args.n_test, data_seed)
    m = MLPClassifier(hidden_layer_sizes=(32, 32), activation="relu", solver="adam",
                      batch_size=128, learning_rate_init=1e-3, alpha=0.0,
                      max_iter=EPOCHS, tol=0.0, n_iter_no_change=EPOCHS + 1,
                      random_state=init_seed)
    m.fit(Xtr, (ytr > 0).astype(int))
    yb = (yte > 0).astype(int)
    p = m.predict_proba(Xte)[:, 1]; pred = (p > .5).astype(int)
    lc = np.asarray(m.loss_curve_)
    drop = lc[0] - lc[-1]
    e90 = int(np.argmax(lc <= lc[0] - .9 * drop)) + 1 if drop > 0 else len(lc)
    return {"dataset": name, "data_seed": data_seed, "init_seed": init_seed,
            "acc": float((pred == yb).mean()), "f1": float(f1_score(yb, pred)),
            "test_logloss": float(log_loss(yb, np.clip(p, 1e-7, 1 - 1e-7))),
            "epochs_to_90pct_loss_drop": e90, "total_loss_drop": float(drop),
            "late_improvement": float(lc[-21] - lc[-1]),   # loss change over final 20 epochs
            "loss_curve": lc.tolist(),
            "acts": {k: hidden_acts(m, P) for k, P in probes.items()},
            "model": m if (init_seed == 0 and data_seed == 0) else None}

def cka_matrix(acts):
    Xc = [a.astype(np.float64) - a.astype(np.float64).mean(0) for a in acts]
    sn = [np.linalg.norm(x.T @ x, "fro") for x in Xc]
    N = len(Xc); M = np.eye(N)
    for i in range(N):
        for j in range(i + 1, N):
            M[i, j] = M[j, i] = np.linalg.norm(Xc[i].T @ Xc[j], "fro") ** 2 / (sn[i] * sn[j] + 1e-12)
    return M

def ci95(vals):
    v = np.asarray(vals, float)
    if len(v) < 2:
        return np.nan
    return tdist.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))

lines = []
def log(s=""):
    print(s); lines.append(s)

# ================================================================== run
log(f"CorrelationBlind | data_seeds={args.data_seeds} init_seeds={args.init_seeds} "
    f"epochs={EPOCHS} n_train={args.n_train}")

# ---- STEP 1: matching check (first data seed shown + worst case over all data seeds)
log("\n=== STEP 1: Pearson matrix (x1, x2, y) matching ===")
worst_train, worst_test, worst_pair = 0.0, 0.0, 0.0
data0 = {}
for ds_i in range(args.data_seeds):
    mats = []
    for k, f in MAIN.items():
        Xtr, ytr, Xte, yte = generate(f, args.n_train, args.n_test, ds_i)
        C = corr3(Xtr, ytr); mats.append(C)
        worst_train = max(worst_train, np.abs(C - TARGET_CORR).max())
        worst_test = max(worst_test, np.abs(corr3(Xte, yte) - TARGET_CORR).max())
        if ds_i == 0:
            data0[k] = (Xtr, ytr, Xte, yte)
    worst_pair = max(worst_pair, max(np.abs(a - b).max() for a in mats for b in mats))
log(f"Worst |train corr - TARGET| over all {len(MAIN) * args.data_seeds} generated datasets: {worst_train:.2e}")
log(f"Worst pairwise train-matrix difference between datasets: {worst_pair:.2e}")
log(f"Worst |independent TEST corr - TARGET| (frozen transform, fresh draw): {worst_test:.3f}")
rows = []
for k, (Xtr, ytr, Xte, yte) in data0.items():
    C = corr3(Xtr, ytr)
    rows.append({"dataset": k, "corr_x1x2": C[0, 1], "corr_x1y": C[0, 2], "corr_x2y": C[1, 2],
                 "var_x1": Xtr[:, 0].var(ddof=1), "var_x2": Xtr[:, 1].var(ddof=1)})
pd.DataFrame(rows).set_index("dataset").to_csv(f"{OUT}/tables/pearson_matched.csv")
log(pd.DataFrame(rows).set_index("dataset").round(10).to_string())

# ---- STEP 2: beyond correlation
log("\n=== STEP 2: What the matched correlation matrix does not capture (data seed 0) ===")
rows = []
for k, (Xtr, ytr, Xte, yte) in data0.items():
    sp = [spearmanr(Xtr[:, 0], ytr)[0], spearmanr(Xtr[:, 1], ytr)[0], spearmanr(Xtr[:, 0], Xtr[:, 1])[0]]
    mi = mutual_info_classif(Xtr, (ytr > 0).astype(int), random_state=0)
    ku = np.mean([kurtosis(Xtr[ytr == c], axis=0).mean() for c in (-1.0, 1.0)])
    rows.append({"dataset": k, "spearman_x1y": sp[0], "spearman_x2y": sp[1], "spearman_x1x2": sp[2],
                 "MI_x1_y": mi[0], "MI_x2_y": mi[1], "mean_excess_kurtosis": ku})
tab_hidden = pd.DataFrame(rows).set_index("dataset")
log(tab_hidden.round(3).to_string())

# ---- probes
g = np.linspace(-3, 3, 40); GX, GY = np.meshgrid(g, g)
GRID = np.c_[GX.ravel(), GY.ravel()]
POOL = np.vstack([d[2][:300] for d in data0.values()])        # real test points from all 5 datasets
PROBES = {"grid": GRID, "pooled": POOL}

def main_figure(model_by_ds, path):
    """Article centrepiece: points, learned boundary, identical correlation matrix, accuracy."""
    fig, axs = plt.subplots(3, 5, figsize=(20, 11.5), gridspec_kw={"height_ratios": [3, 3, 1.8]})
    for c, k in enumerate(DS):
        Xtr, ytr, Xte, yte = data0[k]
        r = model_by_ds[k]
        idx = np.random.default_rng(0).choice(len(ytr), min(1200, len(ytr)), replace=False)
        a = axs[0, c]
        a.scatter(*Xtr[idx][ytr[idx] > 0].T, s=5, alpha=.55, c="#C44E52")
        a.scatter(*Xtr[idx][ytr[idx] < 0].T, s=5, alpha=.55, c="#4C72B0")
        a.set_xlim(-3.5, 3.5); a.set_ylim(-3.5, 3.5); a.set_aspect("equal"); a.set_title(k, fontsize=13, fontweight="bold")
        a = axs[1, c]
        Pg = r["model"].predict_proba(GRID)[:, 1].reshape(GX.shape)
        a.contourf(GX, GY, Pg, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=.85)
        a.set_xlim(-3, 3); a.set_ylim(-3, 3); a.set_aspect("equal")
        lin = LogisticRegression().fit(Xtr, ytr).score(Xte, yte)
        a.set_title(f"MLP {r['acc']:.1%}   |   linear {lin:.1%}", fontsize=11)
        a = axs[2, c]
        C = corr3(Xtr, ytr); a.imshow(C, vmin=-1, vmax=1, cmap="RdBu_r")
        for i in range(3):
            for j in range(3):
                a.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=10)
        a.set_xticks(range(3)); a.set_xticklabels(["x1", "x2", "y"]); a.set_yticks(range(3)); a.set_yticklabels(["x1", "x2", "y"])
    axs[0, 0].set_ylabel("Training data", fontsize=12); axs[1, 0].set_ylabel("What the MLP learned", fontsize=12)
    axs[2, 0].set_ylabel("Pearson matrix", fontsize=12)
    fig.suptitle("Same correlation matrix. Different learning problems.", fontsize=16, y=0.995)
    fig.tight_layout(); fig.savefig(path, dpi=170, bbox_inches="tight"); plt.close(fig)

if args.figure_only:
    fr = Parallel(n_jobs=args.jobs)(delayed(run_one)(k, f, 0, 0, {"grid": GRID}) for k, f in MAIN.items())
    main_figure({r["dataset"]: r for r in fr}, f"{OUT}/fig0_main_figure.png")
    print(f"Saved {OUT}/fig0_main_figure.png"); raise SystemExit

# ---- STEP 3: train
n_fits = len(MAIN) * args.data_seeds * args.init_seeds
log(f"\n=== STEP 3: Training {n_fits} networks ===")
jobs = [(k, f, ds_i, ii) for k, f in MAIN.items()
        for ds_i in range(args.data_seeds) for ii in range(args.init_seeds)]
res = Parallel(n_jobs=args.jobs)(delayed(run_one)(k, f, ds_i, ii, PROBES) for k, f, ds_i, ii in jobs)
df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("loss_curve", "acts", "model")} for r in res])
df.to_csv(f"{OUT}/tables/per_fit_results.csv", index=False)

# baselines: logistic, decision tree, RBF-SVM (hyper-parameters chosen by CV on TRAIN only)
def baselines(name, f, ds_i):
    import warnings as w
    w.simplefilter("ignore")
    Xtr, ytr, Xte, yte = generate(f, args.n_train, args.n_test, ds_i)
    tree = GridSearchCV(DecisionTreeClassifier(random_state=0), {"max_depth": [3, 5, 8, 12]}, cv=3).fit(Xtr, ytr)
    svm = GridSearchCV(SVC(kernel="rbf", gamma="scale"), {"C": [1, 10]}, cv=3).fit(Xtr, ytr)
    return {"dataset": name, "data_seed": ds_i,
            "logistic_acc": LogisticRegression().fit(Xtr, ytr).score(Xte, yte),
            "tree_acc": tree.score(Xte, yte), "svm_acc": svm.score(Xte, yte)}
lr = pd.DataFrame(Parallel(n_jobs=args.jobs)(
    delayed(baselines)(k, f, ds_i) for k, f in MAIN.items() for ds_i in range(args.data_seeds)))

# ---- STEP 4: summary with seed-variance decomposition
unit = df.groupby(["dataset", "data_seed"]).agg(acc=("acc", "mean"), acc_init_std=("acc", "std"),
                                                f1=("f1", "mean"), ll=("test_logloss", "mean"),
                                                e90=("epochs_to_90pct_loss_drop", "mean"),
                                                drop=("total_loss_drop", "mean"),
                                                late=("late_improvement", "mean")).reset_index()
unit = unit.merge(lr, on=["dataset", "data_seed"])
rows = []
for k in DS:
    u = unit[unit.dataset == k]
    rows.append({"dataset": k, "mlp_acc": u.acc.mean(), "mlp_acc_ci95": ci95(u.acc),
                 "std_from_init": u.acc_init_std.mean(), "std_from_data_draw": u.acc.std(ddof=1) if len(u) > 1 else np.nan,
                 "f1": u.f1.mean(), "test_logloss": u.ll.mean(), "logistic_acc": u.logistic_acc.mean(),
                 "logistic_ci95": ci95(u.logistic_acc), "tree_acc": u.tree_acc.mean(), "svm_acc": u.svm_acc.mean(), "mlp_minus_logistic": (u.acc - u.logistic_acc).mean(),
                 "epochs_to_90pct_loss_drop": u.e90.mean(), "total_loss_drop": u["drop"].mean(),
                 "late_improvement": u.late.mean()})
summ = pd.DataFrame(rows).set_index("dataset")
summ.to_csv(f"{OUT}/tables/summary_by_dataset.csv")
log("\n=== STEP 4: Predictive behaviour (mean over data draws; CI across data draws) ===")
log(summ[["mlp_acc", "mlp_acc_ci95", "std_from_init", "std_from_data_draw", "f1", "test_logloss",
          "logistic_acc", "logistic_ci95", "tree_acc", "svm_acc", "mlp_minus_logistic"]].round(4).to_string())
log("\n=== STEP 4b: Learning-curve diagnostics ===")
log(summ[["epochs_to_90pct_loss_drop", "total_loss_drop", "late_improvement"]].round(4).to_string())
log("(epochs_to_90pct_loss_drop = first epoch where training loss has completed 90% of its own total drop;"
    " it is unreliable when total_loss_drop is tiny, e.g. Gaussian."
    f" late_improvement = loss change over the last 20 of {EPOCHS} epochs; values >~0.005 mean still improving.)")
spread = summ.mlp_acc.max() - summ.mlp_acc.min()
log(f"\nMLP accuracy spread between datasets: {spread:.4f}; "
    f"largest seed-driven std (init or data): {np.nanmax(summ[['std_from_init', 'std_from_data_draw']].values):.4f}")

# ---- STEP 5: CKA
ds_lab = np.array([r["dataset"] for r in res])
units = np.array([f"{r['dataset']}|{r['data_seed']}" for r in res])
uniq = list(dict.fromkeys(units))
unit_id = np.array([uniq.index(u) for u in units])
unit_ds = np.array([u.split("|")[0] for u in uniq])
has_cross = args.data_seeds > 1
N = len(res); iu = np.triu_indices(N, 1)
same_unit_mat = (unit_id[:, None] == unit_id[None, :])[iu]
rng = np.random.default_rng(123)
log("\n=== STEP 5: Representation similarity (linear CKA) ===")
cka_rows, pairmats, Mstore = [], {}, {}
for probe in PROBES:
    for L in (0, 1):
        M = cka_matrix([r["acts"][probe][L] for r in res]); Mstore[(probe, L + 1)] = M
        v = M[iu]
        same_ds = (ds_lab[:, None] == ds_lab[None, :])[iu]
        w_init = v[same_unit_mat].mean()
        w_data = v[same_ds & ~same_unit_mat].mean() if has_cross else np.nan
        b = v[~same_ds].mean()
        mask = ~same_unit_mat if has_cross else np.ones_like(same_unit_mat)
        obs = (w_data if has_cross else w_init) - b
        perm = []
        for _ in range(2000):
            lab = rng.permutation(unit_ds)[unit_id]
            s = (lab[:, None] == lab[None, :])[iu]
            perm.append(v[mask & s].mean() - v[mask & ~s].mean())
        p = (np.sum(np.array(perm) >= obs) + 1) / 2001
        ptxt = "<0.001" if p < 0.001 else f"{p:.3f}"
        log(f"[{probe:6s}] layer {L + 1}: same data sample/diff init = {w_init:.3f} | "
            f"same dataset/diff data draw = {w_data:.3f} | different dataset = {b:.3f} | "
            f"gap = {obs:.3f} | permutation p {ptxt}")
        cka_rows.append({"probe": probe, "layer": L + 1, "within_same_sample": w_init,
                         "within_diff_draw": w_data, "between": b, "gap": obs, "perm_p": p})
        P = pd.DataFrame(index=DS, columns=DS, dtype=float)
        for a in DS:
            for c in DS:
                ia, ic = np.where(ds_lab == a)[0], np.where(ds_lab == c)[0]
                P.loc[a, c] = np.mean([M[i, j] for i in ia for j in ic if i != j])
        pairmats[(probe, L + 1)] = P
        P.to_csv(f"{OUT}/tables/cka_pairs_{probe}_layer{L + 1}.csv")
pd.DataFrame(cka_rows).to_csv(f"{OUT}/tables/cka_within_vs_between.csv", index=False)
for key in [("pooled", 2), ("grid", 2)]:
    log(f"\nMean CKA between dataset pairs, {key[0]} probe, hidden layer {key[1]} "
        "(diagonal = same dataset, different network):")
    log(pairmats[key].round(3).to_string())

# per-dataset consistency: is within-dataset similarity actually higher than similarity to others?
P = pairmats[("pooled", 2)]
log("\nPer-dataset check (pooled probe, layer 2): within-dataset CKA vs mean CKA to the other four datasets")
for k in DS:
    others = P.loc[k, [c for c in DS if c != k]].mean()
    near = P.loc[k, [c for c in DS if c != k]]
    log(f"  {k:13s} within = {P.loc[k, k]:.3f} | to others (avg) = {others:.3f} | "
        f"closest other: {near.idxmax()} {near.max():.3f} | margin over closest = {P.loc[k, k] - near.max():+.3f}")

# ---- STEP 6: dial
log("\n=== STEP 6: Dial - strength of hidden XOR-like structure (data seed 0) ===")
djobs = [(f"alpha={a}", make_mix(a), 0, ii) for a in ALPHAS for ii in range(max(3, args.init_seeds))]
dres = Parallel(n_jobs=args.jobs)(delayed(run_one)(k, f, ds_i, ii, {"pooled": POOL}) for k, f, ds_i, ii in djobs)
dl = np.array([r["dataset"] for r in dres]); ref_idx = np.where(dl == "alpha=0.0")[0]
drows = []
for a in ALPHAS:
    idx = np.where(dl == f"alpha={a}")[0]
    Xtr, ytr, Xte, yte = generate(make_mix(a), args.n_train, args.n_test, 0)
    c = np.mean([cka_matrix([dres[i]["acts"]["pooled"][1], dres[j]["acts"]["pooled"][1]])[0, 1]
                 for i in idx for j in ref_idx if i != j])
    drows.append({"alpha": a, "mlp_acc": np.mean([dres[i]["acc"] for i in idx]),
                  "mlp_acc_std": np.std([dres[i]["acc"] for i in idx], ddof=1),
                  "logistic_acc": LogisticRegression().fit(Xtr, ytr).score(Xte, yte),
                  "cka_to_alpha0_layer2": c,
                  "train_corr_gap": np.abs(corr3(Xtr, ytr) - TARGET_CORR).max()})
dial = pd.DataFrame(drows); dial.to_csv(f"{OUT}/tables/dial.csv", index=False)
log(dial.round(4).to_string(index=False))
log("(Accuracy rises steadily with alpha. CKA need not be monotonic - read the curve, don't force a story on it.)")

# ================================================================ figures
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 5, figsize=(20, 4))
for a, k in zip(ax, DS):
    Xtr, ytr = data0[k][0], data0[k][1]
    idx = np.random.default_rng(0).choice(len(ytr), min(1500, len(ytr)), replace=False)
    a.scatter(*Xtr[idx][ytr[idx] > 0].T, s=5, alpha=.5, c="#C44E52", label="y=+1")
    a.scatter(*Xtr[idx][ytr[idx] < 0].T, s=5, alpha=.5, c="#4C72B0", label="y=-1")
    a.set_xlim(-4.5, 4.5); a.set_ylim(-4.5, 4.5); a.set_title(k); a.set_aspect("equal")
ax[0].legend(markerscale=3)
fig.suptitle("Five datasets - one identical correlation matrix", y=1.02, fontsize=13)
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_datasets.png", dpi=170, bbox_inches="tight"); plt.close(fig)

fig, ax = plt.subplots(1, 5, figsize=(20, 4))
for a, k in zip(ax, DS):
    C = corr3(data0[k][0], data0[k][1]); a.imshow(C, vmin=-1, vmax=1, cmap="RdBu_r")
    for i in range(3):
        for j in range(3):
            a.text(j, i, f"{C[i, j]:.4f}", ha="center", va="center", fontsize=9)
    a.set_xticks(range(3)); a.set_xticklabels(["x1", "x2", "y"]); a.set_yticks(range(3)); a.set_yticklabels(["x1", "x2", "y"]); a.set_title(k)
fig.suptitle("The correlation matrices are indistinguishable", y=1.02, fontsize=13)
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_identical_correlations.png", dpi=170, bbox_inches="tight"); plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5)); x = np.arange(5)
ax.bar(x - .2, summ.mlp_acc, .4, yerr=summ.mlp_acc_ci95, capsize=4, color=[COLORS[k] for k in DS], label="MLP (95% CI across data draws)")
ax.bar(x + .2, summ.logistic_acc, .4, yerr=summ.logistic_ci95, capsize=4, color="lightgrey", label="Logistic regression")
ax.set_xticks(x); ax.set_xticklabels(DS); ax.set_ylabel("Test accuracy"); ax.axhline(.5, color="k", lw=.5, ls=":")
ax.set_ylim(.45, 1.02); ax.legend(); ax.set_title("Same correlations, very different learnability")
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_accuracy.png", dpi=170); plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5))
for k in DS:
    cs = np.array([r["loss_curve"] for r in res if r["dataset"] == k]); mu, sd = cs.mean(0), cs.std(0)
    ax.plot(mu, color=COLORS[k], label=k); ax.fill_between(range(len(mu)), mu - sd, mu + sd, color=COLORS[k], alpha=.2)
ax.set_xlabel("Epoch"); ax.set_ylabel("Training loss"); ax.legend(); ax.set_title("Learning curves (mean ± std over all fits)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_loss_curves.png", dpi=170); plt.close(fig)

fig, ax = plt.subplots(1, 5, figsize=(20, 4))
for a, k in zip(ax, DS):
    r = next(r for r in res if r["dataset"] == k and r["data_seed"] == 0 and r["init_seed"] == 0)
    Pg = r["model"].predict_proba(GRID)[:, 1].reshape(GX.shape)
    a.contourf(GX, GY, Pg, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=.8)
    Xtr, ytr = data0[k][0], data0[k][1]
    idx = np.random.default_rng(1).choice(len(ytr), 400, replace=False)
    a.scatter(*Xtr[idx].T, c=np.where(ytr[idx] > 0, "#8B0000", "#00008B"), s=4)
    a.set_xlim(-3, 3); a.set_ylim(-3, 3); a.set_title(f"{k}\nacc={r['acc']:.3f}"); a.set_aspect("equal")
fig.suptitle("What each network actually learned (decision boundaries)", y=1.04, fontsize=13)
fig.tight_layout(); fig.savefig(f"{OUT}/fig5_decision_boundaries.png", dpi=170, bbox_inches="tight"); plt.close(fig)

fig, axs = plt.subplots(2, 2, figsize=(13, 11))
for a, key in zip(axs.ravel(), [("pooled", 1), ("pooled", 2), ("grid", 1), ("grid", 2)]):
    V = pairmats[key].values.astype(float); im = a.imshow(V, vmin=0, vmax=1, cmap="viridis")
    a.set_xticks(range(5)); a.set_xticklabels(DS, rotation=30, ha="right"); a.set_yticks(range(5)); a.set_yticklabels(DS)
    for i in range(5):
        for j in range(5):
            a.text(j, i, f"{V[i, j]:.2f}", ha="center", va="center", color="w" if V[i, j] < .6 else "k")
    a.set_title(f"{key[0]} probe, hidden layer {key[1]}")
fig.colorbar(im, ax=axs, shrink=.6); fig.savefig(f"{OUT}/fig6_cka_heatmaps.png", dpi=170, bbox_inches="tight"); plt.close(fig)

cr = pd.DataFrame(cka_rows); fig, ax = plt.subplots(figsize=(10, 5)); x = np.arange(len(cr))
ax.bar(x - .27, cr.within_same_sample, .27, label="Same data sample, different init", color="#55A868")
ax.bar(x, cr.within_diff_draw.fillna(0), .27, label="Same dataset, different data draw", color="#4C72B0")
ax.bar(x + .27, cr.between, .27, label="Different dataset", color="#C44E52")
ax.set_xticks(x); ax.set_xticklabels([f"{r.probe}\nlayer {r.layer}" for r in cr.itertuples()])
ax.set_ylabel("Mean linear CKA"); ax.set_ylim(0, 1.05); ax.legend(fontsize=8); ax.set_title("Seed noise vs dataset effect on representations")
fig.tight_layout(); fig.savefig(f"{OUT}/fig7_within_vs_between_cka.png", dpi=170); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ax[0].errorbar(dial.alpha, dial.mlp_acc, dial.mlp_acc_std, marker="o", capsize=4, label="MLP")
ax[0].plot(dial.alpha, dial.logistic_acc, marker="s", color="grey", label="Logistic regression")
ax[0].set_xlabel("Strength of hidden XOR-like structure (alpha)"); ax[0].set_ylabel("Test accuracy"); ax[0].legend()
ax[0].set_title("Hidden structure vs accuracy (correlations fixed)")
ax[1].plot(dial.alpha, dial.cka_to_alpha0_layer2, marker="o", color="#C44E52")
ax[1].set_xlabel("Strength of hidden XOR-like structure (alpha)"); ax[1].set_ylabel("CKA to alpha=0 networks (layer 2)")
ax[1].set_title("Hidden structure vs representation similarity")
fig.tight_layout(); fig.savefig(f"{OUT}/fig8_dial.png", dpi=170); plt.close(fig)

main_figure({r["dataset"]: r for r in res if r["data_seed"] == 0 and r["init_seed"] == 0}, f"{OUT}/fig0_main_figure.png")

# fig9: every trained network as a point; distance = 1 - CKA (pooled probe, layer 2)
D = np.clip(1 - Mstore[("pooled", 2)], 0, None); np.fill_diagonal(D, 0); D = (D + D.T) / 2
emb = MDS(n_components=2, dissimilarity="precomputed", random_state=0, n_init=4).fit_transform(D)
fig, ax = plt.subplots(figsize=(8, 6.5))
for k in DS:
    m = ds_lab == k
    ax.scatter(emb[m, 0], emb[m, 1], s=45, color=COLORS[k], label=k, alpha=.85, edgecolor="white", linewidth=.5)
ax.set_title("Each dot is one trained network (closer = more similar representation)")
ax.set_xlabel("Embedding axis 1"); ax.set_ylabel("Embedding axis 2"); ax.legend()
fig.tight_layout(); fig.savefig(f"{OUT}/fig9_network_map.png", dpi=170); plt.close(fig)

log("\n=== KEY NUMBERS FOR THE STORY ===")
log(f"1. Worst pairwise train-matrix difference: {worst_pair:.1e}")
log("2. MLP test accuracy (95% CI across data draws): " + "; ".join(
    f"{k} {summ.loc[k, 'mlp_acc']:.3f}±{summ.loc[k, 'mlp_acc_ci95']:.3f}" for k in DS))
log("3. Logistic accuracy: " + "; ".join(f"{k} {summ.loc[k, 'logistic_acc']:.3f}" for k in DS))
log("3b. Tree / RBF-SVM accuracy: " + "; ".join(f"{k} {summ.loc[k, 'tree_acc']:.3f}/{summ.loc[k, 'svm_acc']:.3f}" for k in DS))
r2 = cr[(cr.probe == "pooled") & (cr.layer == 2)].iloc[0]
log(f"4. Pooled-probe layer-2 CKA: same sample/diff init {r2.within_same_sample:.3f}, "
    f"diff data draw {r2.within_diff_draw:.3f}, different dataset {r2['between']:.3f}")
with open(f"{OUT}/results_summary.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines))
print(f"\nDone. Everything is in ./{OUT}/")
