import os, sys, json, glob, numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
# Kaggle inputs are read only, so results are then written to /kaggle/working
OUT = "/kaggle/working/safeterrain" if HERE.startswith("/kaggle/input") else HERE


def find(path):
    """The file at its usual place, or else the file of the same name among the Kaggle inputs."""
    hits = [] if os.path.exists(path) else glob.glob("/kaggle/input/**/" + os.path.basename(path), recursive=True)
    return hits[0] if hits else path


MAIN = ROOT + "/main_model/terraflow_det"
RES = OUT + "/results"
os.makedirs(RES, exist_ok=True)


def notebook_file(name):
    """Return the text of a file that the main notebook writes (so the model code lives in one place: the notebook)."""
    import ast
    cells = json.load(open(MAIN + "/terraflow-det-final-main.ipynb", encoding="utf8"))["cells"]
    found = None
    for c in cells:
        src = "".join(c["source"])
        if c["cell_type"] != "code" or name not in src:
            continue
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "write" and name in ast.get_source_segment(src, node.func.value):
                found = eval(compile(ast.Expression(node.args[0]), "<nb>", "eval"), {"__builtins__": {}})
    return found


g = {"__name__": "terraflow_lib", "__file__": MAIN + "/lib_main.py"}
exec(notebook_file("lib_main.py"), g)
exec(notebook_file("02_model.py"), g)
globals().update({k: g[k] for k in ("splits", "DS", "collate", "TerraFlow", "add_lora", "sample", "nms", "iou_mat", "cxcywh2xyxy", "Dinov2Model")})

dev = "cuda"
IOU = 0.3  # an obstacle counts as seen if a detection of any class overlaps it with IoU >= 0.3
rows = [r for r in json.load(open(find(ROOT + "/data/rugd-boxes/rugd_boxes.json")))["rows"] if r["boxes"]]
tr, va, ca, tgt = splits(rows)
CK = os.environ.get("CKPT") or find(MAIN + "/results/ckpt.pt")
sd = torch.load(CK, map_location="cpu")
rank = next(v.shape[0] for k, v in sd.items() if k.endswith(".A.weight"))
vit = Dinov2Model.from_pretrained("facebook/dinov2-base")
add_lora(vit, rank)
model = TerraFlow(vit, nq=300)
model.load_state_dict(sd, strict=False)
model.to(dev).eval()


def need_margin(gt, pb):
    """Smallest relative margin m so that box pb widened by m*width / m*height on every side contains gt."""
    w = (pb[:, 2] - pb[:, 0]).clamp(min=1e-4)
    h = (pb[:, 3] - pb[:, 1]).clamp(min=1e-4)
    m = torch.stack([(pb[:, 0] - gt[0]) / w, (pb[:, 1] - gt[1]) / h, (gt[2] - pb[:, 2]) / w, (gt[3] - pb[:, 3]) / h, torch.zeros_like(w)], 1)
    return m.max(1).values


@torch.no_grad()
def collect(rs):
    dl = torch.utils.data.DataLoader(DS(rs), batch_size=4, num_workers=0, collate_fn=collate)
    imgs, zs, terr = [], [], []
    for img, bl, cl, ter in dl:
        with torch.autocast("cuda", dtype=torch.float16):
            x = img.to(dev)
            out = sample(model, x)
            z = model.encode(x)[1]
            tp = model.tcls(z.float()).argmax(1).cpu().tolist()
            zc = z.float().cpu().numpy()
        bx, sc = out["flow"]
        for i in range(img.shape[0]):
            s, _ = sc[i].max(1)
            keep = nms(bx[i], s, 0.6)[:300]
            kb, ks = bx[i][keep].float().cpu(), s[keep].float().cpu()
            gb = cxcywh2xyxy(bl[i])
            io = iou_mat(gb, kb) if len(kb) and len(gb) else torch.zeros(len(gb), len(kb))
            gts = []
            for j in range(len(gb)):
                ok = io[j] >= IOU
                best = float(ks[ok].max()) if ok.any() else -1.0
                cand = io[j] > 0.05
                cm = need_margin(gb[j], kb[cand]).numpy() if cand.any() else np.zeros(0)
                gts.append({"best": best, "cs": ks[cand].numpy(), "cm": cm})
            matched = (io.max(0).values >= IOU).numpy() if len(gb) and len(kb) else np.zeros(len(kb), dtype=bool)
            imgs.append({"gts": gts, "ks": ks.numpy(), "matched": matched})
            zs.append(zc[i])
            terr.append(tp[i])
    return imgs, np.array(terr), np.stack(zs)


import time
from scipy.cluster.vq import kmeans2
t0 = time.time()
pool = ca + va  # source-scene frames the model never trained on (calibration + validation)
import pickle
CACHE = OUT + "/.cache/safeterrain_" + os.path.basename(os.path.dirname(CK)) + "_" + os.path.basename(CK) + ".pkl"
if os.path.exists(CACHE):
    cal, cal_t, cal_z, tst, tst_t, tst_z = pickle.load(open(CACHE, "rb"))
else:
    cal, cal_t, cal_z = collect(pool)
    tst, tst_t, tst_z = collect(tgt)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    pickle.dump((cal, cal_t, cal_z, tst, tst_t, tst_z), open(CACHE, "wb"))
cal_s = np.array([r["scene"] for r in pool]); tst_s = np.array([r["scene"] for r in tgt])
print("collected", len(cal), len(tst), round(time.time() - t0), "s", flush=True)
LAM = np.linspace(0, 1, 201)
MARG = np.linspace(0, 1.5, 151)


def mats(imgs):
    L, F, A = [], [], []
    for im in imgs:
        b = np.array([g_["best"] for g_ in im["gts"]])
        L.append([(b < l).mean() for l in LAM])
        F.append([float((b < l).any()) for l in LAM])
        u = np.sort(im["ks"][~im["matched"]])
        A.append(len(u) - np.searchsorted(u, LAM, side="left"))
    return np.array(L), np.array(F), np.array(A, dtype=float)


Lc, Fc, Ac = mats(cal); Lt, Ft, At = mats(tst)


def score_stats(imgs):
    """Per-frame summary of the model's own confidence profile: max score, counts above 0.3 / 0.5, mean of top-5."""
    o = []
    for im in imgs:
        k = np.sort(im["ks"])[::-1]
        o.append([k[0] if len(k) else 0.0, float((k >= 0.3).sum()), float((k >= 0.5).sum()), float(k[:5].mean()) if len(k) else 0.0])
    return np.array(o)


# richer shift features: 10 principal components of the terrain embedding + the confidence profile (the loss depends on both)
_zz = np.concatenate([cal_z, tst_z]); _mu = _zz.mean(0)
_V = np.linalg.svd(_zz - _mu, full_matrices=False)[2][:10]
_S = np.concatenate([score_stats(cal), score_stats(tst)])
_X = np.concatenate([(_zz - _mu) @ _V.T, _S], 1)
_X = (_X - _X.mean(0)) / (_X.std(0) + 1e-6)
Xcal, Xtst = _X[: len(cal)], _X[len(cal):]


def box_loss(im, lam):
    need = []
    for g_ in im["gts"]:
        v = g_["cm"][g_["cs"] >= lam]
        need.append(v.min() if len(v) else np.inf)
    need = np.array(need)
    return np.array([(need > m).mean() for m in MARG])


def fit_weights(zc, zt, l2=0.05):
    """Logistic domain classifier (calibration vs unlabeled test) -> density-ratio weights, clipped for stability."""
    mu, sd_ = zc.mean(0), zc.std(0) + 1e-6
    X = torch.tensor(np.concatenate([(zc - mu) / sd_, (zt - mu) / sd_]), dtype=torch.float32)
    y = torch.tensor([0.0] * len(zc) + [1.0] * len(zt))
    lin = torch.nn.Linear(X.shape[1], 1)
    opt = torch.optim.LBFGS(lin.parameters(), max_iter=100)
    def cl():
        opt.zero_grad()
        l = torch.nn.functional.binary_cross_entropy_with_logits(lin(X).squeeze(1), y) + l2 * (lin.weight ** 2).sum()
        l.backward()
        return l
    opt.step(cl)
    with torch.no_grad():
        p = torch.sigmoid(lin(X).squeeze(1)).numpy()
    r = np.clip(p / (1 - p + 1e-6) * (len(zc) / len(zt)), 0.05, 20.0)
    w = r[: len(zc)]
    return w, float(r[len(zc):].mean()), float(((p > 0.5) == y.numpy()).mean())


def ess(w):
    return float(w.sum() ** 2 / (w ** 2).sum())


def crc_cutoff(L, w, wt, alpha):
    """Weighted conformal risk control with the test-point term wt: largest feasible cut-off (index) or None."""
    risk = ((w[:, None] * L).sum(0) + wt) / (w.sum() + wt)
    ok = np.where(risk <= alpha)[0]
    return int(ok.max()) if len(ok) else None


def crc_margin(L, w, wt, alpha):
    risk = ((w[:, None] * L).sum(0) + wt) / (w.sum() + wt)
    ok = np.where(risk <= alpha)[0]
    return int(ok.min()) if len(ok) else None


DELTA = 0.2  # scene-level: with prob >= 1-DELTA a NEW scene has miss rate <= alpha


def scene_cutoff(L, sc, alpha, delta=DELTA):
    """Scene-level conformal risk control: scenes (not frames) are the exchangeable units. Pick the largest cut-off whose
    finite-sample (1-delta) quantile of per-scene miss rates is <= alpha."""
    names = sorted(set(sc)); n = len(names)
    M = np.stack([L[sc == u].mean(0) for u in names])  # scenes x cutoffs
    r = min(n, int(np.ceil((n + 1) * (1 - delta)))) - 1
    q = np.sort(M, 0)[r]
    ok = np.where(q <= alpha)[0]
    return int(ok.max()) if len(ok) else None


KC = 4
def cluster_cutoffs(z_cal, L, z_test, alpha, min_n=30):
    """Fallback: per terrain-cluster cut-off from plain conformal risk control inside each cluster; returns cut-off index per test frame."""
    cen, lab = kmeans2(z_cal, KC, minit="++", seed=0)
    glob = crc_cutoff(L, np.ones(len(L)), 1.0, alpha)
    ks = []
    for c in range(KC):
        m = lab == c
        k = crc_cutoff(L[m], np.ones(m.sum()), 1.0, alpha) if m.sum() >= min_n else None
        ks.append(k if k is not None else glob)
    tl = ((z_test[:, None, :] - cen[None]) ** 2).sum(2).argmin(1)
    return np.array([ks[c] if ks[c] is not None else -1 for c in tl])


def realised(L, ks):
    return float(np.mean([L[i, k] if k >= 0 else 1.0 for i, k in enumerate(ks)]))


def run_methods(cal_idx, test_L, test_z, alpha, tst_zz, test_X):
    """Three methods for one calibration subset -> realised miss on the test set: plain, weighted, cluster fallback, auto (weights unless unreliable)."""
    zc = cal_z[cal_idx]; L = Lc[cal_idx]
    out = {}
    k = crc_cutoff(L, np.ones(len(L)), 1.0, alpha)
    out["plain"] = float(test_L[:, k].mean()) if k is not None else 1.0
    w, wt, acc = fit_weights(zc, tst_zz)
    e = ess(w) / len(w)
    k = crc_cutoff(L, w, wt, alpha)
    out["weighted"] = float(test_L[:, k].mean()) if k is not None else 1.0
    ks = cluster_cutoffs(zc, L, test_z, alpha)
    out["cluster"] = realised(test_L, ks)
    w2, wt2, _ = fit_weights(Xcal[cal_idx], test_X, l2=0.5)
    e2 = ess(w2) / len(w2)
    k = crc_cutoff(L, w2, wt2, alpha)
    out["weighted_v2"] = float(test_L[:, k].mean()) if k is not None else 1.0
    k = scene_cutoff(L, cal_s[cal_idx], alpha)
    out["scene_crc"] = float(test_L[:, k].mean()) if k is not None else 1.0
    out["auto"] = out["weighted_v2"] if e2 >= 0.3 else out["cluster"]
    out["ess_fraction"] = e2
    return out


report = {"checkpoint": os.path.basename(CK), "lora_rank": int(rank), "iou_for_seen": IOU,
          "n_calibration_frames": len(cal), "n_source_scenes": int(len(set(cal_s))), "n_shifted_frames": len(tst), "shifted_scenes": sorted(set(tst_s))}

# ---- 1. headline numbers: calibrate on all source scenes, test on shifted scenes ----
w_all, wt_all, acc = fit_weights(cal_z, tst_z)
report["domain_classifier_accuracy"] = acc
report["weights"] = {"clip": [0.05, 20.0], "effective_sample_size": ess(w_all), "effective_sample_fraction": ess(w_all) / len(w_all), "mean_test_weight": wt_all,
                     "reliable": bool(ess(w_all) / len(w_all) >= 0.3)}
print("domain acc", round(acc, 3), "ESS", round(ess(w_all), 1), "of", len(w_all), flush=True)
w2_all, wt2_all, acc2 = fit_weights(Xcal, Xtst, l2=0.5)
report["weights_v2"] = {"effective_sample_fraction": ess(w2_all) / len(w2_all), "domain_classifier_accuracy": acc2}
W = {"plain": (np.ones(len(cal)), 1.0), "shift_weighted": (w_all, wt_all), "shift_weighted_v2": (w2_all, wt2_all)}
report["methods"] = {}
for name, (w, wt) in W.items():
    out = {"obstacle_miss": [], "frame_miss": [], "box_margin": []}
    for a in (0.2, 0.3, 0.4):
        k = crc_cutoff(Lc, w, wt, a)
        if k is None:
            out["obstacle_miss"].append({"alpha": a, "feasible": False}); continue
        lam = float(LAM[k])
        pt_ = {"terrain_%d" % t: float(Lt[tst_t == t][:, k].mean()) for t in np.unique(tst_t) if (tst_t == t).sum() >= 15}
        ps_ = {s: float(Lt[tst_s == s][:, k].mean()) for s in sorted(set(tst_s))}
        out["obstacle_miss"].append({"alpha": a, "feasible": True, "cutoff": lam, "obstacles_covered_test": float(1 - Lt[:, k].mean()), "miss_rate_test": float(Lt[:, k].mean()), "miss_rate_cal": float(Lc[:, k].mean()), "alarms_per_frame_test": float(At[:, k].mean()), "miss_rate_per_predicted_terrain_test": pt_, "miss_rate_per_shifted_scene": ps_})
    for a in (0.5, 0.6, 0.7):
        k = crc_cutoff(Fc, w, wt, a)
        if k is None:
            out["frame_miss"].append({"alpha": a, "feasible": False}); continue
        out["frame_miss"].append({"alpha": a, "feasible": True, "cutoff": float(LAM[k]), "frames_with_every_obstacle_seen_test": float(1 - Ft[:, k].mean()), "frame_miss_rate_test": float(Ft[:, k].mean()), "alarms_per_frame_test": float(At[:, k].mean())})
    k0 = crc_cutoff(Lc, w, wt, 0.3)
    if k0 is not None:
        lam0 = float(LAM[k0])
        Bc = np.stack([box_loss(i, lam0) for i in cal]); Bt = np.stack([box_loss(i, lam0) for i in tst])
        for a in (0.2, 0.3, 0.4):
            km = crc_margin(Bc, w, wt, a)
            if km is None:
                out["box_margin"].append({"alpha": a, "base_cutoff": lam0, "feasible": False}); continue
            m = float(MARG[km])
            out["box_margin"].append({"alpha": a, "base_cutoff": lam0, "feasible": True, "margin_fraction_of_box_size": m, "obstacles_inside_widened_box_test": float(1 - Bt[:, km].mean()), "uncovered_rate_test": float(Bt[:, km].mean()), "extra_box_area_factor": float((1 + 2 * m) ** 2)})
    report["methods"][name] = out
    print(name, [(e["alpha"], round(e.get("miss_rate_test", -1), 3)) for e in out["obstacle_miss"]], flush=True)

report["scene_level_crc"] = {"delta": DELTA, "results": []}
for a in (0.2, 0.3, 0.4):
    k = scene_cutoff(Lc, cal_s, a)
    if k is None:
        report["scene_level_crc"]["results"].append({"alpha": a, "feasible": False}); continue
    ps = {u: float(Lt[tst_s == u][:, k].mean()) for u in sorted(set(tst_s))}
    report["scene_level_crc"]["results"].append({"alpha": a, "feasible": True, "cutoff": float(LAM[k]), "miss_rate_test": float(Lt[:, k].mean()), "miss_rate_per_shifted_scene": ps, "shifted_scenes_within_target": float(np.mean([v <= a for v in ps.values()])), "alarms_per_frame_test": float(At[:, k].mean())})
    print("scene_crc", report["scene_level_crc"]["results"][-1], flush=True)

# ---- 2. repeated random calibration subsets (random 70% of source scenes), error bars, shifted scenes as test ----
rng = np.random.RandomState(0)
scenes = sorted(set(cal_s))
ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5]
REP = 30
rep = {m: {a: [] for a in ALPHAS} for m in ("plain", "weighted", "weighted_v2", "cluster", "scene_crc", "auto")}
for r in range(REP):
    sub = rng.choice(scenes, size=max(2, int(0.7 * len(scenes))), replace=False)
    idx = np.where(np.isin(cal_s, sub))[0]
    for a in ALPHAS:
        o = run_methods(idx, Lt, tst_z, a, tst_z, Xtst)
        for m in rep:
            rep[m][a].append(o[m])
    print("repeat", r, round(time.time() - t0), "s", flush=True)
report["repeated_subsets_shifted"] = {"repeats": REP, "alphas": ALPHAS, "mean": {m: [float(np.mean(rep[m][a])) for a in ALPHAS] for m in rep}, "std": {m: [float(np.std(rep[m][a])) for a in ALPHAS] for m in rep}}

# ---- 3. leave-one-scene-out on the source scenes (honest across-scene check) ----
loso = {m: {a: [] for a in (0.2, 0.3, 0.4)} for m in ("plain", "weighted", "weighted_v2", "cluster", "scene_crc", "auto")}
for s in scenes:
    te = np.where(cal_s == s)[0]; tr_ = np.where(cal_s != s)[0]
    for a in (0.2, 0.3, 0.4):
        o = run_methods(tr_, Lc[te], cal_z[te], a, cal_z[te], Xcal[te])
        for m in loso:
            loso[m][a].append(o[m])
report["leave_one_scene_out"] = {"scenes": scenes, "alphas": [0.2, 0.3, 0.4],
    "mean_realised_miss": {m: [float(np.mean(loso[m][a])) for a in (0.2, 0.3, 0.4)] for m in loso},
    "share_of_scenes_within_target": {m: [float(np.mean(np.array(loso[m][a]) <= a)) for a in (0.2, 0.3, 0.4)] for m in loso},
    "per_scene_realised_miss": {m: {str(a): dict(zip(scenes, map(float, loso[m][a]))) for a in (0.2, 0.3, 0.4)} for m in loso}}
print("LOSO mean", report["leave_one_scene_out"]["mean_realised_miss"], flush=True)

# ---- 4. safety-versus-false-alarm trade-off (per predicted terrain) ----
tt = {"all": {"miss": Lt.mean(0).tolist(), "alarms": At.mean(0).tolist()}}
for t in np.unique(tst_t):
    m = tst_t == t
    if m.sum() >= 15:
        tt["terrain_%d" % t] = {"miss": Lt[m].mean(0).tolist(), "alarms": At[m].mean(0).tolist(), "frames": int(m.sum())}
report["tradeoff"] = {"cutoffs": LAM.tolist(), "curves": tt}

os.makedirs(OUT + "/figures", exist_ok=True)
json.dump(report, open(RES + "/safeterrain_report.json", "w"), indent=1)

# ---- figures ----
cols = {"plain": "#7f7f7f", "weighted": "#ff7f0e", "weighted_v2": "#d62728", "cluster": "#1f77b4", "scene_crc": "#9467bd", "auto": "#2ca02c"}
lab = {"plain": "Plain conformal", "weighted": "Shift-weighted (terrain vector)", "weighted_v2": "SafeTerrain v2 (terrain + confidence profile)", "cluster": "Terrain-cluster fallback", "scene_crc": "Scene-level CRC", "auto": "SafeTerrain auto (weights or fallback)"}
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
rp = report["repeated_subsets_shifted"]
for m in rep:
    ax[0].errorbar(ALPHAS, rp["mean"][m], yerr=rp["std"][m], fmt="-o", color=cols[m], lw=2, capsize=3, label=lab[m])
ax[0].plot([0.1, 0.5], [0.1, 0.5], "k--", label="Target")
ax[0].set_title("Shifted scenes: realised miss vs target (30 random scene subsets)")
lo = report["leave_one_scene_out"]
for m in loso:
    ax[1].plot(lo["alphas"], lo["mean_realised_miss"][m], "-o", color=cols[m], lw=2, label=lab[m])
ax[1].plot([0.2, 0.4], [0.2, 0.4], "k--", label="Target")
ax[1].set_title("Leave-one-scene-out on source scenes")
for k_, v in tt.items():
    ax[2].plot(v["alarms"], v["miss"], lw=2.6 if k_ == "all" else 1.2, color="k" if k_ == "all" else None, label=k_)
ax[2].set_xlabel("False alarms per frame"); ax[2].set_ylabel("Missed obstacles"); ax[2].set_title("Safety vs false-alarm trade-off (shifted scenes)")
for a_ in ax[:2]:
    a_.set_xlabel("Target miss rate alpha"); a_.set_ylabel("Realised miss rate (lower is safer)")
for a_ in ax:
    a_.grid(alpha=0.3); a_.legend(fontsize=7)
plt.tight_layout()
plt.savefig(os.path.dirname(RES) + "/figures/safeterrain_guarantees.png", dpi=300)
print("DONE", round(time.time() - t0), "s", flush=True)
