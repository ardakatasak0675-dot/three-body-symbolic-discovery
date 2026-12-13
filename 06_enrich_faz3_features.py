"""
06_enrich_faz3_features.py

03_generate_faz2_data.py içindeki generate_base_ic fonksiyonu ve aynı
SeedSequence([42, base_id]) yapısı ile 500 base_id'nin tam başlangıç
koşullarını (m, pos, vel) simülasyon çalıştırmadan yeniden üretir.

Mevcut 5 boyutsuz özelliğe (q1, q2, L_star, Q, eta) ek olarak 6 fiziksel
boyutsuz değişmez hesaplar:
- I_0        : Başlangıç eylemsizlik momenti (sum m_i r_i^2)
- I_dot      : Lagrange-Jacobi genişleme/çökme hızı (2 * sum m_i r_i · v_i)
- E_pair_min : Başlangıçtaki en sıkı çiftin bağlanma enerjisi (min_{j,k} E_jk)
- E_rel_max  : Üçüncü cismin kalan çifte göre en büyük bağıl enerjisi (max_i E_rel,i)
- v_rad_max  : En gevşek cismin (argmax_i E_rel,i) çifte göre dışarı radyal hızı
- hier_ratio : Başlangıç hiyerarşi oranı (max_i R_i / r_jk)

Sonuçları base_id bazında data/faz3_enriched.parquet olarak kaydeder ve
05_diagnose_ceiling.py ile birebir aynı filtre (n_passed_twins >= 10) ve
%80/%20 ayrımında (random_state=42) RandomForestRegressor,
HistGradientBoostingRegressor ve Ridge modellerini karşılaştırır.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# --- SABİTLER ---
BASE_DIR = Path(__file__).resolve().parent
GEN_SCRIPT_PATH = BASE_DIR / "03_generate_faz2_data.py"
FAZ2_DATA_PATH = BASE_DIR / "data" / "faz2_10k.parquet"
FAZ3_OUT_PATH = BASE_DIR / "data" / "faz3_enriched.parquet"

N_BASE = 500
MASTER_SEED = 42
MIN_PASSED_TWINS = 10
TEST_SIZE = 0.20
RANDOM_STATE = 42

BASE_FEATURES = ["q1", "q2", "L_star", "Q", "eta"]
NEW_FEATURES = ["I_0", "I_dot", "E_pair_min", "E_rel_max", "v_rad_max", "hier_ratio"]
ALL_FEATURES = BASE_FEATURES + NEW_FEATURES


def load_generate_base_ic():
    """03_generate_faz2_data.py içinden generate_base_ic fonksiyonunu yükler."""
    try:
        spec = importlib.util.spec_from_file_location("gen_faz2", GEN_SCRIPT_PATH)
        if spec is not None and spec.loader is not None:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.generate_base_ic
    except ImportError:
        # Yerel ortamda rebound kurulu değilse 03_generate_faz2_data.py ile birebir aynı fallback
        pass

    def _compute_energies(m: np.ndarray, pos: np.ndarray, vel: np.ndarray) -> tuple[float, float, float]:
        K = float(0.5 * np.sum(m[:, None] * (vel ** 2)))
        U = 0.0
        for i in range(3):
            for j in range(i + 1, 3):
                r = float(np.linalg.norm(pos[i] - pos[j]))
                U -= float(m[i] * m[j]) / r
        return K, U, K + U

    def _normalize_system(m: np.ndarray, pos: np.ndarray, vel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pos = pos - np.sum(m[:, None] * pos, axis=0)
        vel = vel - np.sum(m[:, None] * vel, axis=0)
        _, _, E = _compute_energies(m, pos, vel)
        alpha = abs(E)
        pos = pos * alpha
        vel = vel / np.sqrt(alpha)
        return pos, vel

    def _generate_base_ic(rng: np.random.Generator):
        q1 = float(rng.uniform(0.4, 1.0))
        q2 = float(rng.uniform(0.4, q1))
        m1 = 1.0 / (1.0 + q1 + q2)
        m = np.array([m1, q1 * m1, q2 * m1], dtype=np.float64)

        while True:
            pos = rng.uniform(-1.0, 1.0, size=(3, 2))
            dists = [float(np.linalg.norm(pos[i] - pos[j])) for i in range(3) for j in range(i + 1, 3)]
            if min(dists) > 0.15:
                break

        vel = rng.uniform(-1.0, 1.0, size=(3, 2))
        pos = pos - np.sum(m[:, None] * pos, axis=0)
        vel = vel - np.sum(m[:, None] * vel, axis=0)

        Q_target = float(rng.uniform(0.1, 1.5))
        K, U, _ = _compute_energies(m, pos, vel)
        vel = vel * np.sqrt((Q_target * abs(U)) / (2.0 * K))

        pos, vel = _normalize_system(m, pos, vel)

        K, U, E = _compute_energies(m, pos, vel)
        L = float(abs(np.sum(m * (pos[:, 0] * vel[:, 1] - pos[:, 1] * vel[:, 0]))))
        L_star = L * float(np.sqrt(abs(E)))
        Q = (2.0 * K) / abs(U)
        dists = [float(np.linalg.norm(pos[i] - pos[j])) for i in range(3) for j in range(i + 1, 3)]
        eta = min(dists) / max(dists)
        return m, pos, vel, (q1, q2, L_star, Q, eta)

    return _generate_base_ic


def compute_enriched_invariants(m: np.ndarray, pos: np.ndarray, vel: np.ndarray) -> dict[str, float]:
    """Boyutsuzlaştırılmış (G=1, M=1, E=-1) başlangıç koşulundan 6 yeni fiziksel değişmezi hesaplar."""
    # 1. Başlangıç eylemsizlik momenti: I_0 = sum(m_i * |r_i|^2)
    I_0 = float(np.sum(m * np.sum(pos ** 2, axis=1)))

    # 2. Lagrange-Jacobi genişleme/çökme hızı: I_dot = 2 * sum(m_i * (r_i · v_i))
    I_dot = float(2.0 * np.sum(m * np.sum(pos * vel, axis=1)))

    # 3. Çiftlerin bağlanma enerjileri E_jk (en sıkı çift: min E_jk)
    pair_energies: list[float] = []
    for j in range(3):
        for k in range(j + 1, 3):
            mu_jk = (m[j] * m[k]) / (m[j] + m[k])
            r_jk = float(np.linalg.norm(pos[j] - pos[k]))
            v_jk_sq = float(np.sum((vel[j] - vel[k]) ** 2))
            E_jk = 0.5 * mu_jk * v_jk_sq - (m[j] * m[k]) / r_jk
            pair_energies.append(float(E_jk))
    E_pair_min = float(min(pair_energies))

    # 4, 5, 6. Her cisim i için kalan (j, k) çiftine göre bağıl enerji, radyal hız ve hiyerarşi oranı
    E_rels: list[float] = []
    v_rads: list[float] = []
    hier_ratios: list[float] = []

    for i in range(3):
        j, k = (1, 2) if i == 0 else ((0, 2) if i == 1 else (0, 1))
        m_jk = m[j] + m[k]
        r_jk_cm = (m[j] * pos[j] + m[k] * pos[k]) / m_jk
        v_jk_cm = (m[j] * vel[j] + m[k] * vel[k]) / m_jk

        R_vec = pos[i] - r_jk_cm
        V_vec = vel[i] - v_jk_cm
        R_i = float(np.linalg.norm(R_vec))
        r_jk = float(np.linalg.norm(pos[j] - pos[k]))

        mu_i = (m[i] * m_jk) / (m[i] + m_jk)
        E_rel_i = 0.5 * mu_i * float(np.dot(V_vec, V_vec)) - (m[i] * m_jk) / R_i
        v_rad_i = float(np.dot(R_vec, V_vec)) / R_i

        E_rels.append(float(E_rel_i))
        v_rads.append(float(v_rad_i))
        hier_ratios.append(float(R_i / r_jk))

    idx_loosest = int(np.argmax(E_rels))
    E_rel_max = float(E_rels[idx_loosest])
    v_rad_max = float(v_rads[idx_loosest])
    hier_ratio = float(max(hier_ratios))

    return {
        "I_0": I_0,
        "I_dot": I_dot,
        "E_pair_min": E_pair_min,
        "E_rel_max": E_rel_max,
        "v_rad_max": v_rad_max,
        "hier_ratio": hier_ratio,
    }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """RMSE ve R^2 hesaplar."""
    residuals = y_true - y_pred
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0.0 else float("nan")
    return rmse, r2


def build_enriched_dataset() -> pd.DataFrame:
    """500 base_id'nin başlangıç koşullarını yeniden üretip faz2_10k.parquet ile birleştirir."""
    if not FAZ2_DATA_PATH.exists():
        raise FileNotFoundError(f"Faz 2 veri dosyası bulunamadı: {FAZ2_DATA_PATH}")

    generate_base_ic = load_generate_base_ic()

    # 1. 500 base_id'nin tam başlangıç koşullarını yeniden üret
    ic_rows: list[dict[str, float | int]] = []
    for base_id in range(N_BASE):
        rng = np.random.default_rng(np.random.SeedSequence([MASTER_SEED, base_id]))
        m, pos, vel, (q1, q2, L_star, Q, eta) = generate_base_ic(rng)
        extra = compute_enriched_invariants(m, pos, vel)
        ic_rows.append(
            {
                "base_id": base_id,
                "q1_rec": q1,
                "q2_rec": q2,
                "L_star_rec": L_star,
                "Q_rec": Q,
                "eta_rec": eta,
                **extra,
            }
        )
    df_ic = pd.DataFrame(ic_rows)

    # 2. faz2_10k.parquet verisini 04/05 ile birebir aynı filtreyle base_id bazında topla
    df_raw = pd.read_parquet(FAZ2_DATA_PATH)
    df_passed = df_raw[(df_raw["passed_gate"] == True) & (df_raw["t_esc"] > 0)].copy()
    df_passed["ln_t_esc"] = np.log(df_passed["t_esc"])

    agg_dict = {col: "first" for col in BASE_FEATURES}
    agg_dict["ln_t_esc"] = "median"
    agg_dict["twin_id"] = "count"

    grouped = (
        df_passed.groupby("base_id", as_index=False)
        .agg(agg_dict)
        .rename(columns={"ln_t_esc": "median_ln_t_esc", "twin_id": "n_passed_twins"})
        .sort_values("base_id")
        .reset_index(drop=True)
    )

    # 3. Birleştir ve deterministik eşleşmeyi makine hassasiyetinde doğrula
    merged = grouped.merge(df_ic, on="base_id", how="inner")
    max_diff = 0.0
    for col in BASE_FEATURES:
        diff = float(np.max(np.abs(merged[col].to_numpy() - merged[f"{col}_rec"].to_numpy())))
        max_diff = max(max_diff, diff)
        assert diff < 1e-12, f"Başlangıç koşulu uyuşmazlığı ({col}): max_diff={diff}"

    # Doğrulama sütunlarını kaldır ve temiz sırayla kaydet
    out_cols = ["base_id", "n_passed_twins", "median_ln_t_esc"] + ALL_FEATURES
    df_enriched = merged[out_cols].sort_values("base_id").reset_index(drop=True)

    FAZ3_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_enriched.to_parquet(FAZ3_OUT_PATH, index=False)

    print("=== 1. FAZ 3 ÖZELLİK ZENGİNLEŞTİRME VE DOĞRULAMA ===")
    print(f"Yeniden üretilen base_id sayısı: {len(df_ic)}")
    print(f"faz2_10k.parquet ile eşleşen base_id: {len(df_enriched)}")
    print(f"5 temel özellik maksimum sayısal farkı: {max_diff:.3e} (DOĞRULANDI < 1e-12)")
    print(f"Kaydedildi: {FAZ3_OUT_PATH}")
    print("\nYeni 6 fiziksel özelliğin özet istatistikleri:")
    print(df_enriched[NEW_FEATURES].describe().T[["min", "25%", "50%", "75%", "max"]].to_string(float_format=lambda v: f"{v:.4f}"))

    return df_enriched


def evaluate_models(df_enriched: pd.DataFrame) -> None:
    """05_diagnose_ceiling.py ile birebir aynı filtre ve %80/%20 ayrımında modelleri değerlendirir."""
    df_eval = (
        df_enriched[df_enriched["n_passed_twins"] >= MIN_PASSED_TWINS]
        .sort_values("base_id")
        .reset_index(drop=True)
    )

    X = df_eval[ALL_FEATURES].to_numpy(dtype=np.float64)
    y = df_eval["median_ln_t_esc"].to_numpy(dtype=np.float64)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    print(f"\n=== 2. FAZ 3 MODEL TAVANI (11 ÖZELLİK | Eğitim={len(X_train)}, Test={len(X_test)}) ===")
    models = {
        "Ridge (StandardScaler)": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=500,
            max_depth=8,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_depth=4,
            min_samples_leaf=15,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        ),
    }

    print(f"{'Model':<32} | {'Train RMSE':>10} | {'Train R2':>9} | {'Test RMSE':>10} | {'Test R2':>9}")
    print("-" * 82)
    print(f"{'Faz 2 PySR Best (5 özellik)':<32} | {1.6932:>10.4f} | {0.2119:>9.4f} | {1.6969:>10.4f} | {0.1945:>9.4f}")
    print(f"{'Faz 2 RF Best   (5 özellik)':<32} | {1.2319:>10.4f} | {0.5828:>9.4f} | {1.7712:>10.4f} | {0.1223:>9.4f}")

    fitted = {}
    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        fitted[name] = mdl
        tr_rmse, tr_r2 = compute_metrics(y_train, mdl.predict(X_train))
        te_rmse, te_r2 = compute_metrics(y_test, mdl.predict(X_test))
        print(f"{name:<32} | {tr_rmse:>10.4f} | {tr_r2:>9.4f} | {te_rmse:>10.4f} | {te_r2:>9.4f}")

    print("\n=== 3. ÖZELLİK ÖNEM DERECELERİ (11 ÖZELLİK - TEST PERMUTATION R^2) ===")
    rf = fitted["RandomForestRegressor"]
    hgb = fitted["HistGradientBoosting"]

    perm_rf = permutation_importance(
        rf, X_test, y_test, n_repeats=50, random_state=RANDOM_STATE, scoring="r2"
    )
    perm_hgb = permutation_importance(
        hgb, X_test, y_test, n_repeats=50, random_state=RANDOM_STATE, scoring="r2"
    )

    imp_df = pd.DataFrame(
        {
            "feature": ALL_FEATURES,
            "is_new": [f in NEW_FEATURES for f in ALL_FEATURES],
            "rf_impurity": rf.feature_importances_,
            "rf_perm_r2_mean": perm_rf.importances_mean,
            "rf_perm_r2_std": perm_rf.importances_std,
            "hgb_perm_r2_mean": perm_hgb.importances_mean,
            "hgb_perm_r2_std": perm_hgb.importances_std,
        }
    ).sort_values("hgb_perm_r2_mean", ascending=False)
    print(imp_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def main() -> None:
    df_enriched = build_enriched_dataset()
    evaluate_models(df_enriched)


if __name__ == "__main__":
    main()
