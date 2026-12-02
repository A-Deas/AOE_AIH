import numpy as np 
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split
import xgboost as xgb
import duckdb
import pandas as pd
import matplotlib.pyplot as plt
pd.set_option("display.max_columns", None)

# --- Preliminaries
DB_PATH = "/mnt/pfb_edhdata/pfb_edhdata_bps/deasa/AOE_AIH/Data_Tables/DuckDB_Files/ModelReady_AIH.db"
TABLE_NAME = "ModelReady_AIH"

RANDOM_SEED = 42
NUM_FOLDS = 9
NUM_BINS = 10

NON_FEATURE_COLS = {"PatientSID", "AOE_PatLabel"}

CATEGORICAL_COLS = [
    "IndexType",
    "BirthSex",
    "MaritalStatus",
    "Race",
    "Ethnicity",
    "MilitarySexualTrauma"
]

def load_data():
    print("\nLoading data from DuckDB...")
    con = duckdb.connect(DB_PATH, read_only=True)
    df = con.execute("select * from ModelReady_AIH order by PatientSID").df()
    con.close()
    print(f"Loaded {len(df):,} patients.")
    return df

def prepare_features(df):
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]

    X = df[feature_cols].copy()
    y = df["AOE_PatLabel"].astype(np.float32).values

    for col in CATEGORICAL_COLS:
        X[col] = X[col].astype("category")

    for col in feature_cols:
        if col not in CATEGORICAL_COLS and np.issubdtype(X[col].dtype, np.number):
            X[col] = X[col].astype(np.float32)

    print(f"Feature matrix: {X.shape[0]:,} rows x {X.shape[1]:,} columns")
    return X, y, feature_cols

def build_folds(df):
    rng = np.random.default_rng(RANDOM_SEED)

    pos_sids = df.loc[df["AOE_PatLabel"] == 1, "PatientSID"].values 
    neg_sids = df.loc[df["AOE_PatLabel"] == 0, "PatientSID"].values 

    pos_sids = np.sort(pos_sids)
    neg_sids = np.sort(neg_sids)
    
    rng.shuffle(neg_sids)
    neg_folds = np.array_split(neg_sids, NUM_FOLDS)

    folds = [np.concatenate([neg_fold, pos_sids]) for neg_fold in neg_folds]

    n_pos = len(pos_sids)
    n_neg = len(neg_sids)
    return folds

def calculate_calibration(test_y, test_probs, fold_idx):
    bin_edges = np.linspace(0, 1, NUM_BINS + 1)

    bin_ids = np.digitize(test_probs, bin_edges[1:-1])

    records = []

    for bin_idx in range(NUM_BINS):
        mask = bin_ids == bin_idx
        n_patients = int(mask.sum())

        if n_patients == 0:
            mean_pred = np.nan 
            observed_rate = np.nan 
            n_positive = 0

        else:
            mean_pred = test_probs[mask].mean()
            observed_rate = test_y[mask].mean()
            n_positive = int(test_y[mask].sum())

        records.append({
            "Fold": fold_idx,
            "Bin": bin_idx + 1,
            "BinLower": bin_edges[bin_idx],
            "BinUpper": bin_edges[bin_idx + 1],
            "NumPatients": n_patients,
            "NumPositive": n_positive,
            "MeanPredicted": mean_pred,
            "ObservedRate": observed_rate
        })

    return pd.DataFrame(records)

def plot_calibration(calibration_df):
    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(
        [0,1], [0,1],
        color="black",
        linestyle="--",
        linewidth=2,
        label="Ideal calibration"
    )

    for fold_idx, subdf in calibration_df.groupby("Fold"):
        valid = subdf.dropna(subset=["MeanPredicted", "ObservedRate"])

        ax.plot(
            valid["MeanPredicted"],
            valid["ObservedRate"],
            color="darkorange",
            alpha=0.35,
            linewidth=1.5,
            label="Individual fold calibration" if fold_idx == 1 else None
        )

    avg_calibration = (
        calibration_df
        .groupby("Bin", as_index=False)
        .agg({
            "MeanPredicted": "mean",
            "ObservedRate": "mean"
        })
    )

    valid = avg_calibration.dropna(
        subset=["MeanPredicted", "ObservedRate"]
    )

    ax.plot(
        valid["MeanPredicted"],
        valid["ObservedRate"],
        color="#9673B9",
        marker="o",
        markersize=9,
        linewidth=3,
        label="Average calibration across folds"
    )

    ax.set_xlabel("Mean predicted probability", fontsize=20, weight="bold")
    ax.set_ylabel("Observed AOE frequency", fontsize=20, weight="bold")
    # ax.set_title("Calibration across 12 folds", fontsize=20, weight="bold")
    plt.yticks(fontsize=14)
    plt.xticks(fontsize=14)

    ax.set_xlim(0,1)
    ax.set_ylim(0,1)
    ax.tick_params(labelsize=14)

    ax.legend(fontsize=14)
    plt.tight_layout()

    plt.savefig("/mnt/pfb_edhdata/pfb_edhdata_bps/deasa/AOE_AIH/Revisions/Calibration/Cali_Plots/calibration_primary.png", dpi=300, bbox_inches="tight")

    plt.close()

def main():
    df = load_data()
    X, y, feature_cols = prepare_features(df)

    sid_to_idx = {sid: i for i, sid in enumerate(df["PatientSID"].values)}

    folds = build_folds(df)

    calibration_results = []
    metric_results = []

    for fold_idx, fold_sids in enumerate(folds, start=1):
        print(f"\nProcessing fold {fold_idx}/{NUM_FOLDS}...")
        
        idxs = [sid_to_idx[sid] for sid in fold_sids]

        fold_X = X.iloc[idxs].reset_index(drop=True)
        fold_y = y[idxs]

        train_X, temp_X, train_y, temp_y = train_test_split(
            fold_X, fold_y, 
            test_size=0.3, 
            random_state=RANDOM_SEED+fold_idx, 
            stratify=fold_y
        )

        val_X, test_X, val_y, test_y = train_test_split(
            temp_X, temp_y, 
            test_size=0.5, 
            random_state=RANDOM_SEED+fold_idx, 
            stratify=temp_y
        ) 

        xgb_model = xgb.XGBClassifier()
        xgb_model.load_model(f"/mnt/pfb_edhdata/pfb_edhdata_bps/deasa/AOE_AIH/Saved_Models/trained_xgb_fold_{fold_idx}.json")

        test_probs = xgb_model.predict_proba(test_X)[:, 1]

        brier = brier_score_loss(test_y, test_probs)

        metric_results.append({
            "Fold": fold_idx,
            "NumPatients": len(test_y),
            "Prevalence": test_y.mean(),
            "MeanPredicted": test_probs.mean(),
            "BrierScore": brier
        })

        calibration_df = calculate_calibration(
            test_y,
            test_probs,
            fold_idx
        )

        calibration_results.append(calibration_df)

        print(f"Prevalence: {test_y.mean():.4f}")
        print(f"Mean predicted probability: {test_probs.mean():.4f}")
        print(f"Brier score: {brier:.4f}")

    calibration_all = pd.concat(
        calibration_results,
        ignore_index=True
    )

    metrics_all = pd.DataFrame(metric_results)

    calibration_all.to_csv("/mnt/pfb_edhdata/pfb_edhdata_bps/deasa/AOE_AIH/Revisions/Calibration/Cali_Results/calibration_bins.csv", index=False)
    metrics_all.to_csv("/mnt/pfb_edhdata/pfb_edhdata_bps/deasa/AOE_AIH/Revisions/Calibration/Cali_Results/calibration_metrics.csv", index=False)

    plot_calibration(calibration_all)

    print("\n----- Calibration Summary -----")

    print(f"Mean brier score: {metrics_all['BrierScore'].mean():.4f} +/- {metrics_all['BrierScore'].std():.4f}")

    print(f"Mean observed prevalence: {metrics_all['Prevalence'].mean():.4f}")
    print(f"Mean predicted probability: {metrics_all['MeanPredicted'].mean():.4f}")

if __name__ == "__main__":
    main()