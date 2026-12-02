import numpy as np 
import xgboost as xgb
import duckdb
import pandas as pd
from sklearn.model_selection import train_test_split

# --- Preliminaries
DB_PATH = "/mnt/pfb_edhdata/pfb_edhdata_bps/deasa/AOE_AIH/Data_Tables/DuckDB_Files/ModelReady_AIH.db"
MODEL_SAVE_DIR = "/mnt/pfb_edhdata/pfb_edhdata_bps/deasa/AOE_AIH/Saved_Models"
FI_SAVE_DIR = "/mnt/pfb_edhdata/pfb_edhdata_bps/deasa/AOE_AIH_Egress/Revisions/Alt_Feat_Importance/SHAP_Importance"

RANDOM_SEED = 42
NUM_FOLDS = 9

SAMPLE_SIZE = None
N_REPEATS = 3
SCORING = "roc_auc"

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

    print(f"Raw  imbalance: {n_pos:,} positives and {n_neg:,} negatives => {n_pos / (n_pos + n_neg):.3%}")
    print(f"Fold imbalance: {n_pos:,} positives and {len(neg_folds[0]):,} negatives => {n_pos / (n_pos + len(neg_folds[0])):.3%}")
    return folds

def load_test_data(X, y, fold_sids, sid_to_idx, fold_idx):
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

    return test_X, test_y

def sample_test_data(test_X, test_y, fold_idx):
    if SAMPLE_SIZE is None or SAMPLE_SIZE >= len(test_X):
        return test_X.copy(), test_y.copy()

    sub_X, _, sub_y, _ = train_test_split(
        test_X, test_y,
        train_size=SAMPLE_SIZE,
        random_state=RANDOM_SEED + fold_idx,
        stratify=test_y
    )

    return sub_X.copy(), sub_y.copy()

def load_model(fold_idx):
    model = xgb.XGBClassifier(enable_categorical=True)
    model.load_model(f"{MODEL_SAVE_DIR}/trained_xgb_fold_{fold_idx}.json")
    return model 

def save_summary(all_importances, file_prefix):
    merged = pd.concat(all_importances, axis=1)

    fold_cols = [c for c in merged.columns if c.startswith("FI_fold_")]

    merged["mean_importance"] = merged[fold_cols].mean(axis=1)
    merged["sd_across_folds"] = merged[fold_cols].std(axis=1)

    merged = merged.sort_values("mean_importance", ascending=False)

    merged.round(4).to_csv(f"{FI_SAVE_DIR}/{file_prefix}_FI_averaged.csv", index_label="feature")

    print("\n---------- Average feature importance across folds ----------")
    print(merged["mean_importance"].round(4).head(30))

def main():
    df = load_data()
    X, y, feature_cols = prepare_features(df)

    sid_to_idx = {sid: i for i, sid in enumerate(df["PatientSID"].values)}

    folds = build_folds(df)

    all_importances = []

    for fold_idx, fold_sids in enumerate(folds, start=1):
        print(f"\n----------------- Fold {fold_idx}/{NUM_FOLDS} -----------------")
    
        test_X, test_y = load_test_data(X, y, fold_sids, sid_to_idx, fold_idx)

        test_X, test_y = sample_test_data(test_X, test_y, fold_idx)

        model = load_model(fold_idx)
        booster = model.get_booster()

        dtest = xgb.DMatrix(
            test_X,
            enable_categorical=True
        )

        try:
            iteration_range = (0, model.best_iteration + 1)
        except (AttributeError, ValueError):
            iteration_range = (0, 0)

        print(f"Computing TreeSHAP importance on {len(test_X):,} held-out patients")

        contributions = booster.predict(
            dtest,
            pred_contribs=True,
            approx_contribs=False,
            iteration_range=iteration_range
        )

        if contributions.shape != (
            len(test_X), len(feature_cols) + 1
        ):
            raise ValueError(f"Unexpected SHAP shape: {contributions.shape}")

        importances = pd.Series(
            np.abs(contributions[:, :-1]).mean(axis=0),
            index=feature_cols
        ).sort_values(ascending=False)

        importances.to_csv(
            f"{FI_SAVE_DIR}/permutation_FI_fold_{fold_idx}.csv",
            header = ["importance"],
            index_label = "feature"
        )

        all_importances.append(
            importances.rename(f"FI_fold_{fold_idx}")
        )

        print(importances.head(30))

    save_summary(all_importances, "permutation")

if __name__ == "__main__":
    main()