
import duckdb
import pandas as pd
import json
import os
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)
pd.set_option("display.width", None)

# --- Preliminaries
DB_PATH = "/mnt/pfb_edhdata/pfb_edhdata_bps/deasa/AOE_AIH/Data_Tables/DuckDB_Files/ModelReady_AIH.db"
OUTPUT_CSV = "/mnt/pfb_edhdata/pfb_edhdata_bps/deasa/AOE_AIH/Data_Analysis/Full_Cohort/DA_full_cohort.csv"

TABLE_NAME = "ModelReady_AIH"

BINARY_COLS = [ 
    'AlcoholUse_Ever', 'CannabisUse_Ever', 'CocaineUse_Ever', 'StimulantUse_Ever', 'HallucinogenUse_Ever', 'Depression_Ever', 'Anxiety_Ever', 'BipolarDisorder_Ever',
    'Schizophrenia_Ever', 'PTSD_Ever', 'ADHD_Ever', 'Obesity_Ever', 'Diabetes_Ever', 'COPD_Ever', 'Asthma_Ever', 'HeartFailure_Ever', 'Arthritis_Ever',
    'ChronicBackPain_Ever', 'PainNEC_Ever', 'MyofascialPain_Ever', 'EatingDisorder_Ever', 'FamilyDisruption_Ever', 'TobaccoUse_Ever', 'HepC_Ever', 'HIV_Ever'
]

NUMERIC_COLS = [ 
    'Age', 'NumVisits', 'TotalNumRx',
    'TotalDaysSupply_Min', 'TotalDaysSupply_Mean', 'TotalDaysSupply_Max',
    'MME_Min', 'MME_Mean', 'MME_Max',
    'NumFills_Min', 'NumFills_Mean', 'NumFills_Max',
    'NumRx_Oxycodone', 'NumRx_Fentanyl', 'NumRx_Meperidine', 'NumRx_Levorphanol', 'NumRx_Oxymorphone', 'NumRx_Hydrocodone',
    'NumRx_Morphine', 'NumRx_Tapentadol', 'NumRx_Tramadol', 'NumRx_Codeine', 'NumRx_Hydromorphone', 'NumRx_Buprenorphine', 'NumRx_Methadone',
] 

CATEGORICAL_COLS = [
    "IndexType",
    "BirthSex",
    "MaritalStatus",
    "Race",
    "Ethnicity",
    "MilitarySexualTrauma"
]

NON_FEATURE_COLS = {"PatientSID", "AOE_PatLabel"}


con = duckdb.connect(DB_PATH, read_only=True)

df = con.execute("select * from ModelReady_AIH order by PatientSID").df()

# feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
feature_cols = BINARY_COLS + NUMERIC_COLS

expressions = [f'AVG("{col}") as "{col}"' for col in feature_cols]

summary = con.execute(f"""
    select 
        AOE_PatLabel,
        {", ".join(expressions)}
    from {TABLE_NAME}
    group by AOE_PatLabel
    order by AOE_PatLabel
""").df()

negative = summary[summary["AOE_PatLabel"] == 0].iloc[0]
positive = summary[summary["AOE_PatLabel"] == 1].iloc[0]

records = []

for col in feature_cols:
    neg_value = negative[col]
    pos_value = positive[col]

    denominator = (pos_value + neg_value) / 2

    percent_diff = (
        100 * (pos_value - neg_value) / denominator
        if pd.notna(denominator) and denominator != 0
        else np.nan
    )

    variable_type = "binary" if col in BINARY_COLS else "numeric"

    if variable_type == "binary":
        neg_value *= 100
        pos_value *= 100

    records.append({
        "variable": col,
        "variable_type": variable_type,
        "category": "binary" if col in BINARY_COLS else "numeric",
        "Negative": neg_value,
        "Positive": pos_value,
        "Percent Diff": percent_diff
    })

df_final = pd.DataFrame(records)

df_final = df_final.sort_values("Percent Diff", ascending=False)

df_final[["Negative", "Positive", "Percent Diff"]] = (df_final[["Negative", "Positive", "Percent Diff"]].round(4))

df_final.to_csv(OUTPUT_CSV, index=False)

con.close() 

print("Full cohort comparision complete! Results saved.\n")

print(df_final)
