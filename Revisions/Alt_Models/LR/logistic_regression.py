import numpy as np 
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, average_precision_score, roc_curve, fbeta_score
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
import joblib
from pathlib import Path
import duckdb
import pandas as pd

# --- Preliminaries
DB_PATH = "/mnt/pfb_edhdata/pfb_edhdata_bps/deasa/AOE_AIH/Data_Tables/DuckDB_Files/ModelReady_AIH.db"
MODEL_SAVE_DIR = "/mnt/pfb_edhdata/pfb_edhdata_bps/deasa/AOE_AIH/Revisions/Alt_Models/LR/LR_Saved_Models"

RANDOM_SEED = 42
NUM_FOLDS = 9
BETA = 2.0 # if tuning via F-Beta (won't affect anything otherwise)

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

def find_best_threshold_f1(model, set_data, set_labels):
    probs = model.predict_proba(set_data)[:, 1]

    best_t, best_f1 = 0.5, -1
    for t in np.linspace(0, 1, 101):
        f1 = f1_score(set_labels, (probs >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1 
            best_t = t 
    print(f"\nBest threshold on validation: {best_t:.2f} (F1 = {best_f1:.4f})")
    return best_t

def find_best_threshold_fbeta(model, set_data, set_labels, beta=BETA):
    probs = model.predict_proba(set_data)[:, 1]
    best_t, best_score = 0.5, -1.0

    for t in np.linspace(0, 1, 201):
        preds = (probs >= t).astype(int)
        score = fbeta_score(set_labels, preds, beta=beta, zero_division=0)

        if score > best_score:
            best_score = score
            best_t = t 
    print(f"\nBest threshold on validation: {best_t:.2f} (F-Beta = {best_score:.4f})")
    return best_t

def find_best_threshold_youden(model, set_data, set_labels):
    probs = model.predict_proba(set_data)[:, 1]

    fpr, tpr, thresholds = roc_curve(set_labels, probs)

    # Youden Index = sensitivity + specificity - 1
    # sensitivity = tpr, specificity = (1 - fpr)
    youden = tpr + (1 - fpr) - 1

    best_thresh = thresholds[np.argmax(youden)]

    print(f"\nYouden Index threshold: {best_thresh:.3f}, "
          f"(sensitivity = {tpr[np.argmax(youden)]:.3f}, "
          f"specificity = {(1-fpr[np.argmax(youden)]):.3f})")
    return float(best_thresh)

def evaluate(model, fold_idx, set_data, set_labels, set_name, thresh):
    probs = model.predict_proba(set_data)[:, 1]
    preds = (probs >= thresh).astype(int)

    acc = accuracy_score(set_labels, preds)
    bal_acc = balanced_accuracy_score(set_labels, preds)
    prec = precision_score(set_labels, preds)
    recall = recall_score(set_labels, preds)
    f1 = f1_score(set_labels, preds, zero_division=0)
    fbeta = fbeta_score(set_labels, preds, beta=BETA, zero_division=0)
    auc_roc = roc_auc_score(set_labels, probs)
    auc_pr = average_precision_score(set_labels, probs)

    tn, fp, fn, tp = confusion_matrix(set_labels, preds).ravel()

    ppv = tp / (tp + fp)
    npv = tn / (tn + fn)
    nne = 1 / ppv

    metrics = {
        "Fold": fold_idx,
        "Accuracy": acc,
        "Balanced accuracy":bal_acc,
        "Precision": prec,
        "Recall": recall,
        "F1": f1,
        "F-Beta": fbeta,
        "AUC_ROC": auc_roc,
        "AUC_PR": auc_pr,
        # "PPV": ppv,
        # "NPV": npv,
        # "NNE": nne,
    }

    print(f"[{set_name}] | Acc = {acc:.4f} | Bal acc = {bal_acc:.4f} | "
          f"Prec = {prec:.4f} | Recall = {recall:.4f} | F1 = {f1:.4f} | "
          f"F-Beta = {fbeta:.4f} | AUC ROC = {auc_roc:.4f} | AUC PR = {auc_pr:.4f}")
        #   f"PPV = {ppv:.4f} | NPV = {npv:.4f} | NNE = {nne:.4f}")
    return metrics

def main():
    df = load_data()
    X, y, feature_cols = prepare_features(df)

    sid_to_idx = {sid: i for i, sid in enumerate(df["PatientSID"].values)}

    folds = build_folds(df)

    results = []

    for fold_idx, fold_sids in enumerate(folds, start=1):
        print(f"\n----------------- Fold {fold_idx}/{NUM_FOLDS} -----------------")
        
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

        print(f"\nData shapes: train = {train_X.shape} | validation = {val_X.shape} | test = {test_X.shape}")

        numeric_cols = [c for c in feature_cols if c not in CATEGORICAL_COLS]

        preprocessor = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
                ("num", StandardScaler(), numeric_cols),
            ]
        )

        lr_model = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(
                penalty = "l2",
                C = 1.0,
                solver = "lbfgs",
                max_iter = 2000,
                random_state = RANDOM_SEED,
            )),
        ])

        lr_model.fit(train_X, train_y)

        joblib.dump(lr_model, f"{MODEL_SAVE_DIR}/trained_lr_fold_{fold_idx}.joblib")

        # Evaluate without threshold testing first
        print("\nEvaluation without threshold testing: ")
        _ = evaluate(lr_model, fold_idx, set_data=test_X, set_labels=test_y, set_name="Test", thresh=0.5)

        best_thresh = find_best_threshold_fbeta(lr_model, set_data=val_X, set_labels=val_y)
        metrics = evaluate(lr_model, fold_idx, set_data=test_X, set_labels=test_y, set_name="Test (threshold tuned via F-Beta)", thresh=best_thresh)
        results.append(metrics)

    df = pd.DataFrame(results)
    df.to_csv(f"/mnt/pfb_edhdata/pfb_edhdata_bps/deasa/AOE_AIH/Revisions/Alt_Models/LR/LR_Results/lr_fold_metrics.csv", index=False)
    print(f"\n----------------- Average performance across all {NUM_FOLDS} folds -----------------")
    print(df.mean(numeric_only=True))
    print("\nStandard deviations across folds:")
    print(df.drop(columns=["Fold"]).std(numeric_only=True))

if __name__ == "__main__":
    main()