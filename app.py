"""
Jet Engine Hospital — Early-Warning Dashboard
Machine Learning Capstone | NASA C-MAPSS (FD001 + FD002)

Inference-only app: loads whatever artifacts each dataset's notebook actually exported and
adapts the UI to what's available, rather than assuming both datasets have identical artifact
sets. FD001's notebook (local_FD001_stage1_v3.ipynb) exports a full set (scaler, RUL model,
3 classifiers, 4 anomaly detectors, conformal q, persistence rule, metadata.json). FD002's
notebook (local_FD002_stage2.ipynb) currently only exports the regime clustering, per-regime
scalers, and the RUL regressor — no classifiers, anomaly detectors, conformal interval, or
metadata.json — so this app detects that and shows a reduced (RUL-only) dashboard for FD002
instead of crashing or faking the missing pieces.

Feature engineering matches each dataset's notebook exactly:
  - FD001: rolling mean/std (windows 5/10/20) + first difference + rolling OLS slope
  - FD002: rolling mean/std (windows 5/10/20) + first difference (no slope)
"""

import json
import os
import warnings

# Cosmetic-only: LocalOutlierFactor's internal neighbor search doesn't propagate pandas
# column names through its own kneighbors() call even when fit on a DataFrame and scored
# with one, so it warns on every call. The returned score is correct regardless; this
# just keeps the app's logs from being dominated by a false-alarm warning.
warnings.filterwarnings("ignore", message="X does not have valid feature names")

import gradio as gr
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WINDOWS = [5, 10, 20]
COLS = ["engine_id", "cycle", "op1", "op2", "op3"] + [f"sensor_{i}" for i in range(1, 22)]
OP_COLS = ["op1", "op2", "op3"]

FD001_ARTIFACT_DIR = os.environ.get("FD001_ARTIFACT_DIR", "./artifacts_v2")
FD002_ARTIFACT_DIR = os.environ.get("FD002_ARTIFACT_DIR", "./artifacts_fd002")
DATA_DIR = os.environ.get("DATA_DIR", "./cmapss_data")


# ─────────────────────────────────────────────────────────────────────────
# Feature engineering — copied verbatim from each notebook so inference
# features match training features exactly.
# ─────────────────────────────────────────────────────────────────────────
def rolling_slope(arr, w):
    """Closed-form OLS slope of the last w points (or fewer, at the start of a series)."""
    n = len(arr)
    out = np.empty(n)
    for i in range(n):
        lo = max(0, i - w + 1)
        y = arr[lo:i + 1]
        k = len(y)
        if k < 2:
            out[i] = 0.0
            continue
        x = np.arange(k, dtype=float)
        x_mean, y_mean = x.mean(), y.mean()
        denom = ((x - x_mean) ** 2).sum()
        out[i] = 0.0 if denom == 0 else ((x - x_mean) * (y - y_mean)).sum() / denom
    return out


def add_causal_features_fd001(df, sensor_cols, windows=WINDOWS):
    """FD001: rolling mean/std + diff + rolling slope."""
    df = df.sort_values(["engine_id", "cycle"]).copy()
    g = df.groupby("engine_id", group_keys=False)
    blocks = [df]
    for w in windows:
        roll = g[sensor_cols].rolling(window=w, min_periods=1).agg(["mean", "std"])
        roll.columns = [f"{c}_roll{w}_{stat}" for c, stat in roll.columns]
        roll = roll.reset_index(level=0, drop=True)
        blocks.append(roll)
    diffs = g[sensor_cols].diff().fillna(0.0)
    diffs.columns = [f"{c}_diff1" for c in sensor_cols]
    blocks.append(diffs)

    def slope_block(gg, w):
        out = {f"{s}_slope{w}": rolling_slope(gg[s].values, w) for s in sensor_cols}
        return pd.DataFrame(out, index=gg.index)

    for w in windows:
        slope_w = df.groupby("engine_id", group_keys=False).apply(lambda gg, w=w: slope_block(gg, w))
        blocks.append(slope_w)

    out = pd.concat(blocks, axis=1)
    std_cols = [c for c in out.columns if c.endswith("_std")]
    out[std_cols] = out[std_cols].fillna(0.0)
    return out


def add_causal_features_fd002(df, sensor_cols, windows=WINDOWS):
    """FD002: rolling mean/std + diff (no slope)."""
    df = df.sort_values(["engine_id", "cycle"]).copy()
    g = df.groupby("engine_id", group_keys=False)
    blocks = [df]
    for w in windows:
        roll = g[sensor_cols].rolling(window=w, min_periods=1).agg(["mean", "std"])
        roll.columns = [f"{c}_roll{w}_{stat}" for c, stat in roll.columns]
        roll = roll.reset_index(level=0, drop=True)
        blocks.append(roll)
    diffs = g[sensor_cols].diff().fillna(0.0)
    diffs.columns = [f"{c}_diff1" for c in sensor_cols]
    blocks.append(diffs)
    out = pd.concat(blocks, axis=1)
    std_cols = [c for c in out.columns if c.endswith("_std")]
    out[std_cols] = out[std_cols].fillna(0.0)
    return out


def try_load(path):
    return joblib.load(path) if os.path.exists(path) else None


# ─────────────────────────────────────────────────────────────────────────
# Dataset profiles — each loads whatever its notebook actually exported and
# records what's available, so the UI can adapt per dataset.
# ─────────────────────────────────────────────────────────────────────────
class DatasetProfile:
    def __init__(self, name):
        self.name = name
        self.ok = False
        self.error = None
        self.has_classifiers = False
        self.has_anomaly = False
        self.has_conformal = False
        self.has_persistence = False
        self.engine_ids = []
        self.test_feat = None
        self.feature_cols = None

    def summary(self):
        if not self.ok:
            return f"{self.name}: not loaded ({self.error})"
        parts = ["RUL regression"]
        if self.has_classifiers:
            parts.append("failure-horizon classification")
        if self.has_anomaly:
            parts.append("anomaly detection")
        if self.has_conformal:
            parts.append("conformal uncertainty")
        if self.has_persistence:
            parts.append("early-warning persistence rule")
        return f"{self.name}: {', '.join(parts)} available ({len(self.engine_ids)} test engines)"


def load_fd001():
    prof = DatasetProfile("FD001")
    try:
        meta_path = os.path.join(FD001_ARTIFACT_DIR, "metadata.json")
        if not os.path.exists(meta_path):
            prof.error = f"metadata.json not found in {FD001_ARTIFACT_DIR}"
            return prof
        with open(meta_path) as f:
            meta = json.load(f)

        scaler = joblib.load(os.path.join(FD001_ARTIFACT_DIR, "scaler.joblib"))
        rul_model = joblib.load(os.path.join(FD001_ARTIFACT_DIR, "rul_model.joblib"))

        clf = {}
        for h in (10, 20, 30):
            m = try_load(os.path.join(FD001_ARTIFACT_DIR, f"clf_h{h}.joblib"))
            if m is not None:
                clf[h] = m
        prof.has_classifiers = len(clf) == 3

        anom_iso = try_load(os.path.join(FD001_ARTIFACT_DIR, "anomaly_isoforest.joblib"))
        anom_lof = try_load(os.path.join(FD001_ARTIFACT_DIR, "anomaly_lof.joblib"))
        anom_svm = try_load(os.path.join(FD001_ARTIFACT_DIR, "anomaly_ocsvm.joblib"))
        anom_pca = try_load(os.path.join(FD001_ARTIFACT_DIR, "anomaly_pca.joblib"))
        prof.has_anomaly = all(x is not None for x in (anom_iso, anom_lof, anom_svm, anom_pca))

        prof.has_conformal = "conformal_q" in meta
        prof.has_persistence = "persistence_m" in meta and "alert_threshold_pct" in meta

        test_path = os.path.join(DATA_DIR, "test_FD001.txt")
        rul_path = os.path.join(DATA_DIR, "RUL_FD001.txt")
        test_raw = pd.read_csv(test_path, sep=r"\s+", header=None, names=COLS)
        rul_test = pd.read_csv(rul_path, header=None, names=["RUL_final"])

        feature_cols = meta["feature_cols"]
        keep_sensors = meta["keep_sensors"]
        test_feat = add_causal_features_fd001(test_raw, keep_sensors)
        test_feat[feature_cols] = scaler.transform(test_feat[feature_cols])

        prof.scaler = scaler
        prof.rul_model = rul_model
        prof.clf = clf
        prof.anom = {"iso": anom_iso, "lof": anom_lof, "svm": anom_svm, "pca": anom_pca}
        prof.meta = meta
        prof.feature_cols = feature_cols
        prof.keep_sensors = keep_sensors
        prof.test_feat = test_feat
        prof.engine_ids = sorted(test_raw["engine_id"].unique().tolist())
        prof.ok = True
    except Exception as e:
        prof.error = str(e)
    return prof


def load_fd002():
    prof = DatasetProfile("FD002")
    try:
        kmeans = joblib.load(os.path.join(FD002_ARTIFACT_DIR, "regime_kmeans.joblib"))
        regime_scalers = joblib.load(os.path.join(FD002_ARTIFACT_DIR, "regime_scalers.joblib"))
        rul_model = joblib.load(os.path.join(FD002_ARTIFACT_DIR, "rul_model_fd002.joblib"))

        # Derive KEEP_SENSORS and FEATURE_COLS from the fitted objects themselves —
        # no metadata.json is exported by FD002's current notebook, so this app
        # self-configures from sklearn's feature_names_in_ instead of assuming a schema.
        any_regime_scaler = next(iter(regime_scalers.values()))
        keep_sensors = list(any_regime_scaler.feature_names_in_)
        feature_cols = list(rul_model.feature_names_in_)

        clf = {}
        for h in (10, 20, 30):
            m = try_load(os.path.join(FD002_ARTIFACT_DIR, f"clf_h{h}.joblib"))
            if m is not None:
                clf[h] = m
        prof.has_classifiers = len(clf) == 3

        anom_iso = try_load(os.path.join(FD002_ARTIFACT_DIR, "anomaly_isoforest.joblib"))
        anom_lof = try_load(os.path.join(FD002_ARTIFACT_DIR, "anomaly_lof.joblib"))
        anom_svm = try_load(os.path.join(FD002_ARTIFACT_DIR, "anomaly_ocsvm.joblib"))
        anom_pca = try_load(os.path.join(FD002_ARTIFACT_DIR, "anomaly_pca.joblib"))
        prof.has_anomaly = all(x is not None for x in (anom_iso, anom_lof, anom_svm, anom_pca))

        meta_path = os.path.join(FD002_ARTIFACT_DIR, "metadata_fd002.json")
        meta = {}
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
        prof.has_conformal = "conformal_q" in meta
        prof.has_persistence = "persistence_m" in meta and "alert_threshold_pct" in meta

        test_path = os.path.join(DATA_DIR, "test_FD002.txt")
        rul_path = os.path.join(DATA_DIR, "RUL_FD002.txt")
        test_raw = pd.read_csv(test_path, sep=r"\s+", header=None, names=COLS)
        rul_test = pd.read_csv(rul_path, header=None, names=["RUL_final"])

        test_raw = test_raw.copy()
        test_raw["regime"] = kmeans.predict(test_raw[OP_COLS])
        test_norm = test_raw.copy()
        test_norm[keep_sensors] = test_norm[keep_sensors].astype(float)
        for r in sorted(test_raw["regime"].unique()):
            mask_r = test_norm["regime"] == r
            test_norm.loc[mask_r, keep_sensors] = regime_scalers[r].transform(test_raw.loc[mask_r, keep_sensors])

        test_feat = add_causal_features_fd002(test_norm, keep_sensors)

        prof.kmeans = kmeans
        prof.regime_scalers = regime_scalers
        prof.rul_model = rul_model
        prof.clf = clf
        prof.anom = {"iso": anom_iso, "lof": anom_lof, "svm": anom_svm, "pca": anom_pca}
        prof.meta = meta
        prof.feature_cols = feature_cols
        prof.keep_sensors = keep_sensors
        prof.test_feat = test_feat
        prof.engine_ids = sorted(test_raw["engine_id"].unique().tolist())
        prof.ok = True
    except Exception as e:
        prof.error = str(e)
    return prof


PROFILES = {"FD001": load_fd001(), "FD002": load_fd002()}
print("Dataset load status:")
for name, prof in PROFILES.items():
    print(" ", prof.summary())


# ─────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────
def percentile_rank_against_ref(value, ref_values):
    return float((ref_values < value).mean() * 100)


def recommend(prof, rul_pt, rul_lo, rul_hi, probs, fused_pct, persistent_alert):
    """Traceable CONTINUE / INSPECT / STOP. Degrades gracefully when a dataset's
    notebook didn't export classifiers/anomaly detectors — falls back to a
    RUL-threshold-only rule and says so explicitly, rather than pretending the
    missing signals were checked."""
    meta = prof.meta
    stop_rul = meta.get("stop_rul_lower", 15)
    wide_interval = meta.get("wide_interval", 40)
    alert_pct = meta.get("alert_threshold_pct", 95)

    if not prof.has_classifiers and not prof.has_anomaly:
        if rul_lo is not None and rul_lo < stop_rul:
            return "STOP", f"RUL lower bound {rul_lo:.1f} < {stop_rul} (RUL-only rule — this dataset's notebook did not export classifiers or anomaly detectors)"
        if rul_pt < stop_rul * 1.5:
            return "INSPECT", f"Point RUL estimate {rul_pt:.1f} is getting low (RUL-only rule — classifiers/anomaly not available for this dataset)"
        return "CONTINUE", "RUL estimate healthy (RUL-only rule — classifiers/anomaly not available for this dataset)"

    p10 = probs.get(10)
    if (rul_lo is not None and rul_lo < stop_rul) or (p10 is not None and prof.has_classifiers and p10 >= prof.thresholds.get(10, 1.1)):
        reason = []
        if rul_lo is not None and rul_lo < stop_rul:
            reason.append(f"RUL lower bound {rul_lo:.1f} < {stop_rul}")
        if p10 is not None and p10 >= prof.thresholds.get(10, 1.1):
            reason.append(f"P(fail\u226410)={p10:.2f} \u2265 {prof.thresholds.get(10):.2f}")
        return "STOP", " or ".join(reason)

    reasons = []
    if persistent_alert:
        reasons.append(f"persistent anomaly (fused pct={fused_pct:.1f} \u2265 {alert_pct:.0f})")
    for h in (20, 30):
        if h in probs and h in prof.thresholds and probs[h] >= prof.thresholds[h]:
            reasons.append(f"P(fail\u2264{h})={probs[h]:.2f} \u2265 {prof.thresholds[h]:.2f}")
    if rul_lo is not None and rul_hi is not None and (rul_hi - rul_lo) > wide_interval:
        reasons.append(f"wide RUL interval ({rul_hi - rul_lo:.0f} cycles)")
    if reasons:
        return "INSPECT", "; ".join(reasons)
    return "CONTINUE", "no rule triggered — engine appears healthy"


def run_inference(dataset, engine_id, cycle):
    prof = PROFILES[dataset]
    if not prof.ok:
        return None, f"{dataset} artifacts not found or failed to load: {prof.error}"

    sub = prof.test_feat[prof.test_feat.engine_id == engine_id].sort_values("cycle")
    if len(sub) == 0:
        return None, "No data for this engine."
    cycle = min(cycle, int(sub["cycle"].max()))
    row = sub[sub["cycle"] == cycle]
    if len(row) == 0:
        row = sub.iloc[[-1]]
        cycle = int(row["cycle"].iloc[0])
    feat_row = row[prof.feature_cols].iloc[0]
    x2 = feat_row.to_frame().T

    rul_pt = float(prof.rul_model.predict(x2)[0])
    rul_lo = rul_hi = None
    if prof.has_conformal:
        q = prof.meta["conformal_q"]
        rul_lo, rul_hi = rul_pt - q, rul_pt + q

    probs = {}
    prof.thresholds = {int(k): v for k, v in prof.meta.get("clf_thresholds", {}).items()}
    if prof.has_classifiers:
        for h in (10, 20, 30):
            probs[h] = float(prof.clf[h].predict_proba(x2)[0, 1])

    fused_pct = 0.0
    persistent_alert = False
    if prof.has_anomaly:
        # Anomaly detectors were fit on pandas DataFrames in the notebook, so they carry
        # feature_names_in_ and expect DataFrame input here too (avoids sklearn's
        # "fitted with feature names" warning and keeps column order unambiguous).
        s_iso = -prof.anom["iso"].score_samples(x2)[0]
        s_lof = -prof.anom["lof"].decision_function(x2)[0]
        s_svm = -prof.anom["svm"].decision_function(x2)[0]
        x_rec = prof.anom["pca"].inverse_transform(prof.anom["pca"].transform(x2))
        s_pca = float(np.mean((x2.values - x_rec) ** 2))

        hist = sub[sub["cycle"] <= cycle]
        hist_feat = hist[prof.feature_cols]
        ref_iso = -prof.anom["iso"].score_samples(hist_feat)
        ref_lof = -prof.anom["lof"].decision_function(hist_feat)
        ref_svm = -prof.anom["svm"].decision_function(hist_feat)
        hist_rec = prof.anom["pca"].inverse_transform(prof.anom["pca"].transform(hist_feat))
        ref_pca = np.mean((hist_feat.values - hist_rec) ** 2, axis=1)

        pct_iso = percentile_rank_against_ref(s_iso, ref_iso)
        pct_lof = percentile_rank_against_ref(s_lof, ref_lof)
        pct_svm = percentile_rank_against_ref(s_svm, ref_svm)
        pct_pca = percentile_rank_against_ref(s_pca, ref_pca)
        fused_pct = float(np.mean([pct_iso, pct_lof, pct_svm, pct_pca]))

        if prof.has_persistence:
            n_recent = prof.meta.get("persistence_n", 5)
            m_needed = prof.meta.get("persistence_m", 3)
            alert_thr = prof.meta.get("alert_threshold_pct", 95)
            recent = hist.tail(n_recent)
            n_alerts = 0
            for _, r in recent.iterrows():
                rf_ = r[prof.feature_cols].to_frame().T
                si = -prof.anom["iso"].score_samples(rf_)[0]
                sl = -prof.anom["lof"].decision_function(rf_)[0]
                ss = -prof.anom["svm"].decision_function(rf_)[0]
                rrec = prof.anom["pca"].inverse_transform(prof.anom["pca"].transform(rf_))
                sp = float(np.mean((rf_.values - rrec) ** 2))
                fp = np.mean([
                    percentile_rank_against_ref(si, ref_iso),
                    percentile_rank_against_ref(sl, ref_lof),
                    percentile_rank_against_ref(ss, ref_svm),
                    percentile_rank_against_ref(sp, ref_pca),
                ])
                if fp >= alert_thr:
                    n_alerts += 1
            persistent_alert = n_alerts >= m_needed

    rec, reason = recommend(prof, rul_pt, rul_lo, rul_hi, probs, fused_pct, persistent_alert)

    return {
        "dataset": dataset, "engine_id": engine_id, "cycle": cycle,
        "rul_pt": rul_pt, "rul_lo": rul_lo, "rul_hi": rul_hi,
        "probs": probs, "fused_pct": fused_pct, "persistent_alert": persistent_alert,
        "recommendation": rec, "reason": reason, "history": sub,
    }, None


# ─────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────
def make_timeline_plot(result, prof):
    hist = result["history"]
    sensor0 = prof.keep_sensors[0]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(hist["cycle"], hist[sensor0], color="#1f77b4", lw=1.5)
    ax.axvline(result["cycle"], color="red", ls="--", lw=1.2, label=f'cycle {result["cycle"]}')
    ax.set_xlabel("cycle")
    ax.set_ylabel(f"{sensor0} (normalized)")
    ax.set_title(f'Engine {result["engine_id"]} — sensor timeline ({result["dataset"]})')
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def make_risk_plot(result, prof):
    if not result["probs"]:
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.text(0.5, 0.5, "No classifiers available\nfor this dataset", ha="center", va="center", fontsize=11, color="#888")
        ax.axis("off")
        fig.tight_layout()
        return fig
    fig, ax = plt.subplots(figsize=(5, 3.2))
    horizons = [f"{h} cy" for h in (10, 20, 30)]
    probs = [result["probs"].get(h, 0) for h in (10, 20, 30)]
    thrs = [prof.thresholds.get(h, 0.5) for h in (10, 20, 30)]
    colors = ["#d62728" if pv >= t else "#2ca02c" for pv, t in zip(probs, thrs)]
    ax.bar(horizons, probs, color=colors)
    for i, t in enumerate(thrs):
        ax.plot([i - 0.4, i + 0.4], [t, t], "k--", lw=1)
    ax.set_ylim(0, 1)
    ax.set_ylabel("calibrated failure probability")
    ax.set_title("Failure-horizon risk (dashed = threshold)")
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────
# Gradio callbacks
# ─────────────────────────────────────────────────────────────────────────
STATUS_COLOR = {"CONTINUE": "\U0001F7E2", "INSPECT": "\U0001F7E1", "STOP": "\U0001F534"}


def dashboard_callback(dataset, engine_id, cycle):
    prof = PROFILES.get(dataset)
    if prof is None or not prof.ok:
        err = prof.error if prof else "unknown dataset"
        return f"\u26A0\uFE0F {dataset} is not available: {err}", None, None, ""

    result, err = run_inference(dataset, int(engine_id), int(cycle))
    if err:
        return f"\u26A0\uFE0F {err}", None, None, ""

    status_icon = STATUS_COLOR.get(result["recommendation"], "\u26AA")
    coverage_line = ""
    interval_line = "not available for this dataset"
    if result["rul_lo"] is not None:
        interval_line = f"[{result['rul_lo']:.1f}, {result['rul_hi']:.1f}] cycles"

    prob_lines = []
    for h in (10, 20, 30):
        if h in result["probs"]:
            thr = prof.thresholds.get(h, float("nan"))
            prob_lines.append(f"| P(fail \u2264 {h} cy) | {result['probs'][h]:.2f}  (thr {thr:.2f}) |")
        else:
            prob_lines.append(f"| P(fail \u2264 {h} cy) | not available for this dataset |")
    prob_block = "\n".join(prob_lines)

    anomaly_line = f"{result['fused_pct']:.1f} / 100" if prof.has_anomaly else "not available for this dataset"
    persist_line = ("Yes" if result["persistent_alert"] else "No") if prof.has_anomaly and prof.has_persistence else "not available for this dataset"

    availability_note = ""
    if not (prof.has_classifiers and prof.has_anomaly and prof.has_conformal):
        missing = []
        if not prof.has_classifiers:
            missing.append("failure-horizon classifiers")
        if not prof.has_anomaly:
            missing.append("anomaly detectors")
        if not prof.has_conformal:
            missing.append("conformal interval")
        availability_note = f"\n> **Note:** this dataset's notebook did not export: {', '.join(missing)}. Those signals show as unavailable below rather than being estimated.\n"

    summary_md = f"""
### {status_icon} Recommendation: **{result['recommendation']}**
**Trigger:** {result['reason']}
{availability_note}
| Signal | Value |
|---|---|
| RUL point estimate | **{result['rul_pt']:.1f} cycles** |
| RUL 90% interval | {interval_line} |
{prob_block}
| Anomaly percentile (fused) | {anomaly_line} |
| Persistent alert | {persist_line} |

**Dataset:** {dataset} · **Available signals:** {prof.summary().split(': ', 1)[1]}
"""
    fig_timeline = make_timeline_plot(result, prof)
    fig_risk = make_risk_plot(result, prof)
    max_cycle = int(result["history"]["cycle"].max())
    hint = f"Engine {engine_id} ({dataset}) has {max_cycle} observed cycles in the test window."
    return summary_md, fig_timeline, fig_risk, hint


def update_engine_choices(dataset):
    prof = PROFILES.get(dataset)
    if prof is None or not prof.ok or not prof.engine_ids:
        return gr.update(choices=[1], value=1), gr.update(maximum=500, value=1)
    eids = prof.engine_ids
    return gr.update(choices=eids, value=eids[0]), gr.update(maximum=500, value=1)


def get_max_cycle(dataset, engine_id):
    prof = PROFILES.get(dataset)
    if prof is None or not prof.ok:
        return gr.update(maximum=500)
    sub = prof.test_feat[prof.test_feat.engine_id == int(engine_id)]
    if len(sub) == 0:
        return gr.update(maximum=500)
    return gr.update(maximum=int(sub["cycle"].max()), value=int(sub["cycle"].max()))


# ─────────────────────────────────────────────────────────────────────────
# UI layout
# ─────────────────────────────────────────────────────────────────────────
available_datasets = [name for name, prof in PROFILES.items() if prof.ok] or list(PROFILES.keys())

with gr.Blocks(title="Jet Engine Hospital — Early-Warning Dashboard") as demo:
    gr.Markdown(
        """
        # \u2708\uFE0F Jet Engine Hospital
        ### Predicting Failure Before It Happens — NASA C-MAPSS Early-Warning System

        Select a dataset, engine, and cycle to see the evidence chain behind each
        recommendation: RUL estimate with uncertainty (where available), calibrated
        failure-horizon risk, fused anomaly percentile, and a traceable
        CONTINUE / INSPECT / STOP decision. FD001 and FD002 were developed as
        separate notebooks and may not export identical artifact sets — this
        dashboard shows exactly what each one produced rather than assuming parity.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            dataset_dd = gr.Dropdown(choices=available_datasets, value=available_datasets[0], label="Dataset")
            engine_dd = gr.Dropdown(
                choices=PROFILES[available_datasets[0]].engine_ids or [1],
                value=(PROFILES[available_datasets[0]].engine_ids or [1])[0],
                label="Engine ID",
            )
            cycle_slider = gr.Slider(minimum=1, maximum=500, step=1, value=1, label="Cycle")
            run_btn = gr.Button("Run inference", variant="primary")
            hint_box = gr.Markdown("")
        with gr.Column(scale=2):
            summary_box = gr.Markdown("Select a dataset, engine, and cycle, then click **Run inference**.")

    with gr.Row():
        timeline_plot = gr.Plot(label="Sensor timeline")
        risk_plot = gr.Plot(label="Failure-horizon risk")

    dataset_dd.change(update_engine_choices, inputs=dataset_dd, outputs=[engine_dd, cycle_slider])
    engine_dd.change(get_max_cycle, inputs=[dataset_dd, engine_dd], outputs=cycle_slider)
    run_btn.click(
        dashboard_callback,
        inputs=[dataset_dd, engine_dd, cycle_slider],
        outputs=[summary_box, timeline_plot, risk_plot, hint_box],
    )
    demo.load(
        dashboard_callback,
        inputs=[dataset_dd, engine_dd, cycle_slider],
        outputs=[summary_box, timeline_plot, risk_plot, hint_box],
    )

if __name__ == "__main__":
    demo.launch()
