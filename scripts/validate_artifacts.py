"""Validate the real saved models and reproduce RUL test metrics without a UI.

Run from the repository root: python scripts/validate_artifacts.py
Only load trusted model artifacts. No models are trained or written by this script.
"""
import ast
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning


def load_definitions():
    # Keep the existing app as the implementation. Stop before its first UI call,
    # so validating artifacts does not create a Streamlit page or duplicate logic.
    tree = ast.parse(Path("app.py").read_text())
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            func = node.value.func
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "st":
                break
        nodes.append(node)
    namespace = {"__name__": "artifact_validation"}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "app.py", "exec"), namespace)
    return namespace


def main():
    warnings.filterwarnings("error", category=InconsistentVersionWarning)
    app = load_definitions()
    profiles = {name: app["load_" + name.lower()]() for name in ("FD001", "FD002")}
    results = {}
    for name, profile in profiles.items():
        if not profile.ok:
            raise RuntimeError(f"{name} failed to load: {profile.error}")
        last = profile.test_feat.sort_values(["engine_id", "cycle"]).groupby("engine_id").last()
        predicted = profile.rul_model.predict(last[profile.feature_cols])
        truth = pd.read_csv(Path(app["DATA_DIR"]) / f"RUL_{name}.txt", header=None)[0].to_numpy()
        if len(predicted) != len(truth) or not np.isfinite(predicted).all():
            raise ValueError(f"{name} predictions have invalid values or engine alignment")
        metrics = {"MAE": float(np.abs(predicted - truth).mean()), "RMSE": float(np.sqrt(np.mean((predicted - truth) ** 2)))}
        directory = Path(app["FD001_ARTIFACT_DIR"] if name == "FD001" else app["FD002_ARTIFACT_DIR"])
        record = json.loads((directory / ("test_set_results_v2.json" if name == "FD001" else "test_set_results_fd002.json")).read_text())
        recorded = record["rul"] if name == "FD001" else record
        for key, value in metrics.items():
            if not np.isclose(value, recorded[key], rtol=0, atol=1e-6):
                raise ValueError(f"{name} {key} differs from its recorded evaluation")
        for engine in (profile.engine_ids[0], profile.engine_ids[-1]):
            cycle = int(profile.test_feat.loc[profile.test_feat.engine_id == engine, "cycle"].max())
            result, error = app["run_inference"](name, engine, cycle, profiles)
            if error or result["recommendation"] not in {"CONTINUE", "INSPECT", "STOP"}:
                raise ValueError(f"{name} engine {engine} inference failed: {error}")
        results[name] = {"test_engines": len(truth), **metrics, "classifiers_available": profile.has_classifiers, "anomaly_available": profile.has_anomaly}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
