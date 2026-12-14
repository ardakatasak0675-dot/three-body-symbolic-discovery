"""
v2_gr/04_train_v2_pysr.py

ThreeBody_Discovery v2.0 — Symbolic Merger Boundary Discovery via PySR.

Discovers closed-form symbolic logit laws f(x) such that:
    P(merger | x) = sigmoid(f(x)) = 1 / (1 + exp(-f(x)))
    Symbolic merger boundary: f(x) = 0

Strict zero-leakage protocol:
- Main dataset: v2_gr/data/v2_gr_1000.parquet (Gate OK & outcome in {"merger", "escape"})
  split by base_id via GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
  -> 200 train base_ids / 50 ID test base_ids.
- Independent OOD test set: v2_gr/data/sweep_gr_200.parquet (different seed=2026 & c-grid,
  enriched deterministically via SeedSequence([2026, base_id])). Never seen during training.

Core 6 strictly positive (> 0), non-redundant physical features:
    ["beta", "L_eff", "I_eff", "Q_vir", "q2", "v_max_over_c"]
    (Q renamed to Q_vir to avoid SymPy's sympy.Q assumptions collision.)

Target & loss:
- y_signed in {-1.0, +1.0} (-1.0: escape, +1.0: merger)
- Numerically stable logistic loss:
    loss(prediction, target) = log1p(exp(-target * clamp(prediction, -20.0, 20.0)))

Output:
- v2_gr/models/v2_merger_hall_of_fame.csv (Train, ID Test, OOD ROC-AUC / Acc / Brier / Loss)
- Side-by-side console comparison against Core-6 LogisticRegression, RandomForest, and HGB.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from pysr import PySRRegressor
except ImportError as exc:  # pragma: no cover
    PySRRegressor = None
    _PYSR_IMPORT_ERR = exc
else:
    _PYSR_IMPORT_ERR = None


# --- PATHS & CONSTANTS ---
BASE_DIR = Path(__file__).resolve().parent
MAIN_DATA_PATH = BASE_DIR / "data" / "v2_gr_1000.parquet"
OOD_DATA_PATH = BASE_DIR / "data" / "sweep_gr_200.parquet"
MODELS_DIR = BASE_DIR / "models"
PYSR_RUN_DIR = MODELS_DIR / "pysr_runs_v2_merger"
OUTPUT_CSV = MODELS_DIR / "v2_merger_hall_of_fame.csv"

OOD_MASTER_SEED = 2026
MIN_C_FOR_IC_SAFETY = 15.0
RANDOM_STATE = 42
LOGIT_CLAMP = 20.0

RAW_CORE6_COLS = ["beta", "L_eff", "I_eff", "Q", "q2", "v_max_over_c"]
PYSR_FEATURE_NAMES = ["beta_gr", "L_eff", "I_eff", "Q_vir", "q2", "v_max_over_c"]

LOGISTIC_ELEMENTWISE_LOSS = (
    "loss(prediction, target) = log1p(exp(-target * clamp(prediction, -20.0, 20.0)))"
)


# --- OOD IC RECONSTRUCTION (EXACT MATCH TO 02_sweep_gr_regime.py) ---
def compute_energies_3d(
    m: np.ndarray, pos: np.ndarray, vel: np.ndarray
) -> tuple[float, float, float]:
    K = float(0.5 * np.sum(m[:, None] * (vel ** 2)))
    U = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            r = float(np.linalg.norm(pos[i] - pos[j]))
            U -= float(m[i] * m[j]) / r
    return K, U, K + U


def normalize_system_3d(
    m: np.ndarray, pos: np.ndarray, vel: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    pos = pos - np.sum(m[:, None] * pos, axis=0)
    vel = vel - np.sum(m[:, None] * vel, axis=0)
    _, _, E = compute_energies_3d(m, pos, vel)
    alpha = abs(E)
    pos = pos * alpha
    vel = vel / math.sqrt(alpha)
    return pos, vel


def reconstruct_ood_ic(base_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ss = np.random.SeedSequence([OOD_MASTER_SEED, int(base_id)])
    rng = np.random.default_rng(ss)

    q1 = float(rng.uniform(0.4, 1.0))
    q2 = float(rng.uniform(0.4, q1))
    m1 = 1.0 / (1.0 + q1 + q2)
    m = np.array([m1, q1 * m1, q2 * m1], dtype=np.float64)

    max_r_isco = 6.0 * (m[0] + m[1]) / (MIN_C_FOR_IC_SAFETY ** 2)
    min_safe_sep = max(0.15, 2.5 * max_r_isco)

    while True:
        pos = rng.uniform(-1.0, 1.0, size=(3, 3))
        dists = [
            float(np.linalg.norm(pos[i] - pos[j]))
            for i in range(3)
            for j in range(i + 1, 3)
        ]
        if min(dists) <= 0.15:
            continue

        vel = rng.uniform(-1.0, 1.0, size=(3, 3))
        pos = pos - np.sum(m[:, None] * pos, axis=0)
        vel = vel - np.sum(m[:, None] * vel, axis=0)

        Q_target = float(rng.uniform(0.1, 1.5))
        K, U, _ = compute_energies_3d(m, pos, vel)
        vel = vel * math.sqrt((Q_target * abs(U)) / (2.0 * K))

        pos_n, vel_n = normalize_system_3d(m, pos, vel)
        dists_n = [
            float(np.linalg.norm(pos_n[i] - pos_n[j]))
            for i in range(3)
            for j in range(i + 1, 3)
        ]
        if min(dists_n) > min_safe_sep:
            return m, pos_n, vel_n


def enrich_ood_v_max_over_c(df_ood: pd.DataFrame) -> pd.DataFrame:
    """Ensure v_max_over_c is present on sweep_gr_200.parquet via exact IC reconstruction."""
    out = df_ood.copy().reset_index(drop=True)
    if "v_max_over_c" in out.columns:
        return out

    ic_cache = {
        int(bid): reconstruct_ood_ic(int(bid))
        for bid in sorted(out["base_id"].unique())
    }
    vals = []
    max_I0_diff = 0.0
    for row in out.itertuples(index=False):
        m, pos, vel = ic_cache[int(row.base_id)]
        I_0_check = float(np.sum(m * np.sum(pos ** 2, axis=1)))
        max_I0_diff = max(max_I0_diff, abs(I_0_check - float(row.I_0)))
        v_max = float(np.max(np.linalg.norm(vel, axis=1)))
        vals.append(v_max / float(row.c))

    if max_I0_diff > 1e-12:
        raise RuntimeError(f"OOD IC reconstruction mismatch: max |dI_0| = {max_I0_diff:.3e}")

    out["v_max_over_c"] = np.asarray(vals, dtype=np.float64)
    return out


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and split v2_gr_1000.parquet (GroupShuffleSplit) and sweep_gr_200.parquet (OOD)."""
    if not MAIN_DATA_PATH.exists():
        raise FileNotFoundError(f"Main dataset not found: {MAIN_DATA_PATH}")
    if not OOD_DATA_PATH.exists():
        raise FileNotFoundError(f"OOD dataset not found: {OOD_DATA_PATH}")

    df_main = pd.read_parquet(MAIN_DATA_PATH)
    df_main = df_main[
        (df_main["energy_monotone_ok"])
        & (df_main["outcome"].isin(["merger", "escape"]))
    ].copy().reset_index(drop=True)
    df_main["y"] = (df_main["outcome"] == "merger").astype(int)
    df_main["Q_vir"] = df_main["Q"].astype(np.float64)

    df_ood = enrich_ood_v_max_over_c(pd.read_parquet(OOD_DATA_PATH))
    df_ood = df_ood[
        (df_ood["energy_monotone_ok"])
        & (df_ood["outcome"].isin(["merger", "escape"]))
    ].copy().reset_index(drop=True)
    df_ood["y"] = (df_ood["outcome"] == "merger").astype(int)
    df_ood["Q_vir"] = df_ood["Q"].astype(np.float64)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    tr_idx, id_idx = next(gss.split(df_main, df_main["y"], groups=df_main["base_id"]))
    df_tr = df_main.iloc[tr_idx].reset_index(drop=True)
    df_id = df_main.iloc[id_idx].reset_index(drop=True)

    tr_bids = set(df_tr["base_id"].unique())
    id_bids = set(df_id["base_id"].unique())
    if not tr_bids.isdisjoint(id_bids):
        raise RuntimeError("DATA LEAKAGE DETECTED between train and ID test base_ids!")

    return df_tr, df_id, df_ood


def evaluate_ml_baselines(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_id: np.ndarray,
    y_id: np.ndarray,
    X_ood: np.ndarray,
    y_ood: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Train Core-6 ML baselines on Train split and evaluate on Train / ID Test / OOD."""
    models = {
        "LogReg (Core-6)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, C=1.0, random_state=RANDOM_STATE)),
            ]
        ),
        "RF (Core-6)": RandomForestClassifier(
            n_estimators=500,
            max_depth=8,
            min_samples_leaf=4,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "HGB (Core-6)": HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=15,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        ),
    }

    summary: dict[str, dict[str, float]] = {}
    for name, clf in models.items():
        clf.fit(X_tr, y_tr)
        p_tr = clf.predict_proba(X_tr)[:, 1]
        p_id = clf.predict_proba(X_id)[:, 1]
        p_oo = clf.predict_proba(X_ood)[:, 1]
        summary[name] = {
            "train_auc": float(roc_auc_score(y_tr, p_tr)),
            "train_acc": float(accuracy_score(y_tr, (p_tr >= 0.5).astype(int))),
            "train_brier": float(brier_score_loss(y_tr, p_tr)),
            "id_auc": float(roc_auc_score(y_id, p_id)),
            "id_acc": float(accuracy_score(y_id, (p_id >= 0.5).astype(int))),
            "id_brier": float(brier_score_loss(y_id, p_id)),
            "ood_auc": float(roc_auc_score(y_ood, p_oo)),
            "ood_acc": float(accuracy_score(y_ood, (p_oo >= 0.5).astype(int))),
            "ood_brier": float(brier_score_loss(y_ood, p_oo)),
        }
    return summary


def safe_predict_logits(
    model: PySRRegressor, X: np.ndarray, idx: int
) -> tuple[np.ndarray | None, bool]:
    """Evaluate PySR equation safely, returning (clamped_logits, is_valid)."""
    with np.errstate(all="ignore"):
        try:
            raw = np.asarray(model.predict(X, index=idx))
            if np.iscomplexobj(raw):
                if not np.all(np.isclose(raw.imag, 0.0, atol=1e-12)):
                    return None, False
                raw = np.real(raw)
            raw = raw.astype(np.float64)
            if raw.ndim == 0:
                raw = np.full(X.shape[0], float(raw), dtype=np.float64)
            if not np.all(np.isfinite(raw)):
                return None, False
            return np.clip(raw, -LOGIT_CLAMP, LOGIT_CLAMP), True
        except Exception:
            return None, False


def compute_split_metrics(
    logits: np.ndarray, y_bin: np.ndarray
) -> tuple[float, float, float, float]:
    """Compute (roc_auc, accuracy, brier, logistic_loss) from clamped logits."""
    probs = 1.0 / (1.0 + np.exp(-logits))
    y_signed = np.where(y_bin == 1, 1.0, -1.0)
    log_loss = float(np.mean(np.log1p(np.exp(-y_signed * logits))))
    auc = float(roc_auc_score(y_bin, probs))
    acc = float(accuracy_score(y_bin, (probs >= 0.5).astype(int)))
    brier = float(brier_score_loss(y_bin, probs))
    return auc, acc, brier, log_loss


def build_pysr_model(niterations: int = 400) -> PySRRegressor:
    """Configure singularity/overflow-safe PySRRegressor for logistic merger boundary."""
    PYSR_RUN_DIR.mkdir(parents=True, exist_ok=True)
    return PySRRegressor(
        maxsize=15,
        niterations=niterations,
        populations=20,
        population_size=50,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["tanh", "sqrt", "log"],
        constraints={
            "/": (-1, 5),
            "tanh": 4,
            "sqrt": 4,
            "log": 4,
        },
        nested_constraints={
            "tanh": {"tanh": 0, "log": 0},
            "sqrt": {"sqrt": 0, "log": 0, "tanh": 0},
            "log": {"log": 0, "sqrt": 0, "tanh": 0},
        },
        parsimony=0.004,
        elementwise_loss=LOGISTIC_ELEMENTWISE_LOSS,
        model_selection="best",
        output_directory=str(PYSR_RUN_DIR),
        random_state=RANDOM_STATE,
        progress=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ThreeBody_Discovery v2.0 — PySR Symbolic Merger Boundary Discovery."
    )
    parser.add_argument(
        "--niterations",
        type=int,
        default=400,
        help="Number of PySR evolutionary iterations (default: 400).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate data splits, Q_vir mapping, and Core-6 ML baselines without running PySR.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df_tr, df_id, df_ood = load_splits()

    X_tr = df_tr.assign(beta_gr=df_tr["beta"])[PYSR_FEATURE_NAMES].to_numpy(dtype=np.float64)
    y_tr = df_tr["y"].to_numpy(dtype=int)
    y_tr_signed = np.where(y_tr == 1, 1.0, -1.0)

    X_id = df_id.assign(beta_gr=df_id["beta"])[PYSR_FEATURE_NAMES].to_numpy(dtype=np.float64)
    y_id = df_id["y"].to_numpy(dtype=int)

    X_ood = df_ood.assign(beta_gr=df_ood["beta"])[PYSR_FEATURE_NAMES].to_numpy(dtype=np.float64)
    y_ood = df_ood["y"].to_numpy(dtype=int)

    print(
        f"Loaded splits (ZERO LEAKAGE by base_id):\n"
        f"  Train   : N={len(df_tr)} ({df_tr['base_id'].nunique()} base_ids, merger={100.0*y_tr.mean():.1f}%)\n"
        f"  ID Test : N={len(df_id)} ({df_id['base_id'].nunique()} base_ids, merger={100.0*y_id.mean():.1f}%)\n"
        f"  OOD Test: N={len(df_ood)} ({df_ood['base_id'].nunique()} base_ids, merger={100.0*y_ood.mean():.1f}%)\n"
        f"  Features (all > 0): {PYSR_FEATURE_NAMES}"
    )

    baselines = evaluate_ml_baselines(X_tr, y_tr, X_id, y_id, X_ood, y_ood)
    print("\n=== CORE-6 ML BASELINE CEILING ===")
    b_hdr = (
        f"{'Model':<18} | {'Tr AUC':>7} {'Tr Acc':>7} | "
        f"{'ID AUC':>7} {'ID Acc':>7} | {'OOD AUC':>7} {'OOD Acc':>7}"
    )
    print(b_hdr)
    print("-" * len(b_hdr))
    for name, m in baselines.items():
        print(
            f"{name:<18} | {m['train_auc']:>7.4f} {m['train_acc']:>7.4f} | "
            f"{m['id_auc']:>7.4f} {m['id_acc']:>7.4f} | "
            f"{m['ood_auc']:>7.4f} {m['ood_acc']:>7.4f}"
        )

    if args.dry_run:
        mins = {col: float(df_tr[col].min()) for col in PYSR_FEATURE_NAMES}
        print(f"\nDRY-RUN OK. Train feature minimums (all strictly > 0): {mins}")
        return

    if PySRRegressor is None:
        raise ImportError(
            "PySR is required to run v2_gr/04_train_v2_pysr.py.\n"
            "Install via: pip install pysr\n"
            f"(pysr err={_PYSR_IMPORT_ERR})"
        )

    print(
        f"\nStarting PySR symbolic merger boundary search "
        f"(maxsize=15, niterations={args.niterations})..."
    )
    model = build_pysr_model(niterations=args.niterations)
    model.fit(X_tr, y_tr_signed, variable_names=PYSR_FEATURE_NAMES)

    eqs = model.equations_.reset_index(drop=True)
    hof_rows = []
    for idx, row in eqs.iterrows():
        l_tr, ok_tr = safe_predict_logits(model, X_tr, idx)
        l_id, ok_id = safe_predict_logits(model, X_id, idx)
        l_oo, ok_oo = safe_predict_logits(model, X_ood, idx)
        valid_all = bool(ok_tr and ok_id and ok_oo)

        if valid_all:
            tr_auc, tr_acc, tr_bri, tr_loss = compute_split_metrics(l_tr, y_tr)
            id_auc, id_acc, id_bri, id_loss = compute_split_metrics(l_id, y_id)
            oo_auc, oo_acc, oo_bri, oo_loss = compute_split_metrics(l_oo, y_ood)
        else:
            tr_auc = tr_acc = tr_bri = tr_loss = float("nan")
            id_auc = id_acc = id_bri = id_loss = float("nan")
            oo_auc = oo_acc = oo_bri = oo_loss = float("nan")

        hof_rows.append(
            {
                "complexity": int(row["complexity"]),
                "pysr_loss": float(row["loss"]),
                "equation": str(row["equation"]),
                "valid_all": valid_all,
                "train_auc": tr_auc,
                "train_acc": tr_acc,
                "train_brier": tr_bri,
                "train_logloss": tr_loss,
                "id_auc": id_auc,
                "id_acc": id_acc,
                "id_brier": id_bri,
                "id_logloss": id_loss,
                "ood_auc": oo_auc,
                "ood_acc": oo_acc,
                "ood_brier": oo_bri,
                "ood_logloss": oo_loss,
            }
        )

    df_hof = pd.DataFrame(hof_rows)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df_hof.to_csv(OUTPUT_CSV, index=False)

    print(f"\n=== PySR HALL OF FAME (saved to {OUTPUT_CSV}) ===")
    h_hdr = (
        f"{'C':>2} | {'OK':>3} | {'Tr AUC':>6} {'Tr Acc':>6} | "
        f"{'ID AUC':>6} {'ID Acc':>6} | {'OOD AUC':>7} {'OOD Acc':>7} | Equation"
    )
    print(h_hdr)
    print("-" * len(h_hdr))
    for r in df_hof.itertuples(index=False):
        ok_str = "YES" if r.valid_all else "NO"
        print(
            f"{r.complexity:>2d} | {ok_str:>3} | "
            f"{r.train_auc:>6.4f} {r.train_acc:>6.4f} | "
            f"{r.id_auc:>6.4f} {r.id_acc:>6.4f} | "
            f"{r.ood_auc:>7.4f} {r.ood_acc:>7.4f} | {r.equation}"
        )

    df_valid = df_hof[df_hof["valid_all"]].copy()
    if not df_valid.empty:
        best_id = df_valid.sort_values("id_auc", ascending=False).iloc[0]
        best_ood = df_valid.sort_values("ood_auc", ascending=False).iloc[0]
        print("\n=== PySR vs CORE-6 ML BASELINES COMPARISON ===")
        print(
            f"  Best PySR (by ID AUC,  C={int(best_id['complexity']):>2d}): "
            f"Tr AUC={best_id['train_auc']:.4f} | ID AUC={best_id['id_auc']:.4f} (Acc={best_id['id_acc']:.4f}) | "
            f"OOD AUC={best_id['ood_auc']:.4f} (Acc={best_id['ood_acc']:.4f})\n"
            f"    f(x) = {best_id['equation']}"
        )
        print(
            f"  Best PySR (by OOD AUC, C={int(best_ood['complexity']):>2d}): "
            f"Tr AUC={best_ood['train_auc']:.4f} | ID AUC={best_ood['id_auc']:.4f} (Acc={best_ood['id_acc']:.4f}) | "
            f"OOD AUC={best_ood['ood_auc']:.4f} (Acc={best_ood['ood_acc']:.4f})\n"
            f"    f(x) = {best_ood['equation']}"
        )
        for name, m in baselines.items():
            print(
                f"  {name:<26}: "
                f"Tr AUC={m['train_auc']:.4f} | ID AUC={m['id_auc']:.4f} (Acc={m['id_acc']:.4f}) | "
                f"OOD AUC={m['ood_auc']:.4f} (Acc={m['ood_acc']:.4f})"
            )


if __name__ == "__main__":
    main()
