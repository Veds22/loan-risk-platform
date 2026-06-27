"""
Categorizes raw Lending Club columns into origination-time features
(safe to use for prediction) vs post-origination/leakage columns
(must be excluded), and writes the result to a YAML manifest.

This manifest is the single source of truth for which columns the
rest of the pipeline is allowed to use. No other module should
hardcode column names independently of this file.
"""

from pathlib import Path

import pandas as pd
import yaml

from utils.logger import get_logger

logger = get_logger(__name__)

# Known origination-time fields (available at application/approval time).
# This is seeded from the standard LendingClub data dictionary and must
# be reconciled against the actual columns present in your file.
KNOWN_ORIGINATION_FEATURES = {
    "loan_amnt", "term", "int_rate", "installment", "grade", "sub_grade",
    "emp_title", "emp_length", "home_ownership", "annual_inc",
    "verification_status", "issue_d", "purpose", "title", "zip_code",
    "addr_state", "dti", "delinq_2yrs", "earliest_cr_line",
    "fico_range_low", "fico_range_high", "inq_last_6mths",
    "mths_since_last_delinq", "mths_since_last_record", "open_acc",
    "pub_rec", "revol_bal", "revol_util", "total_acc",
    "initial_list_status", "application_type", "annual_inc_joint",
    "dti_joint", "acc_now_delinq", "tot_coll_amt", "tot_cur_bal",
    "open_acc_6m", "open_il_12m", "open_il_24m", "mths_since_rcnt_il",
    "total_bal_il", "il_util", "open_rv_12m", "open_rv_24m",
    "max_bal_bc", "all_util", "total_rev_hi_lim", "inq_fi",
    "total_cu_tl", "inq_last_12m", "acc_open_past_24mths",
    "avg_cur_bal", "bc_open_to_buy", "bc_util", "chargeoff_within_12_mths",
    "delinq_amnt", "mo_sin_old_il_acct", "mo_sin_old_rev_tl_op",
    "mo_sin_rcnt_rev_tl_op", "mo_sin_rcnt_tl", "mort_acc",
    "mths_since_recent_bc", "mths_since_recent_bc_dlq",
    "mths_since_recent_inq", "mths_since_recent_revol_delinq",
    "num_accts_ever_120_pd", "num_actv_bc_tl", "num_actv_rev_tl",
    "num_bc_sats", "num_bc_tl", "num_il_tl", "num_op_rev_tl",
    "num_rev_accts", "num_rev_tl_bal_gt_0", "num_sats",
    "num_tl_120dpd_2m", "num_tl_30dpd", "num_tl_90g_dpd_24m",
    "num_tl_op_past_12m", "pct_tl_nvr_dlq", "percent_bc_gt_75",
    "pub_rec_bankruptcies", "tax_liens", "tot_hi_cred_lim",
    "total_bal_ex_mort", "total_bc_limit", "total_il_high_credit_limit",
    "policy_code", "disbursement_method", "collections_12_mths_ex_med", 
    "mths_since_last_major_derog", "open_act_il", "revol_bal_joint"
}

# Identifiers / target / metadata - handled separately, not features
ID_COLUMNS = {"id", "member_id"}
TARGET_COLUMNS = {"loan_status"}

# Known post-origination / leakage prefixes - excluded outright
LEAKAGE_PREFIXES = (
    "hardship_", "settlement_", "debt_settlement_",
    "next_pymnt_", "last_pymnt_", "last_credit_pull_",
    "total_pymnt", "total_rec_", "recoveries",
    "collection_recovery_fee", "out_prncp", "funded_amnt",
    "funded_amnt_inv", "pymnt_plan", "sec_app_",
    "verification_status_joint", "deferral_term",
    "orig_projected_additional_accrued_interest",
    "last_fico_range_high", "last_fico_range_low",
    "payment_plan_start_date"
)
# Out of Scope columns unfit for training, but not leakage (e.g. text fields, free-form notes, etc.)
OUT_OF_SCOPE_COLUMNS = {"desc", "url", "title", "emp_title"}

def categorize_columns(columns: list[str]) -> dict[str, list[str]]:
    """Sort raw columns into origination / leakage / id / target / unknown buckets."""
    categorized = {"origination": [], "leakage": [], "id": [], "target": [], "unknown": [], "out_of_scope": []}

    for col in columns:
        if col in ID_COLUMNS:
            categorized["id"].append(col)
        elif col in TARGET_COLUMNS:
            categorized["target"].append(col)
        elif col in KNOWN_ORIGINATION_FEATURES:
            categorized["origination"].append(col)
        elif col.startswith(LEAKAGE_PREFIXES):
            categorized["leakage"].append(col)
        elif col in OUT_OF_SCOPE_COLUMNS:
            categorized["out_of_scope"].append(col)
        else:
            categorized["unknown"].append(col)

    return categorized


def build_manifest(raw_data_path: str, output_path: str) -> None:
    """Categorize columns, but preserve any prior manual overrides."""
    df_sample = pd.read_csv(raw_data_path, nrows=5, low_memory=False)
    columns = df_sample.columns.tolist()

    categorized = categorize_columns(columns)

    # Load prior manifest if it exists, and treat it as the source of truth
    # for any column it already classified manually.
    existing_path = Path(output_path)
    if existing_path.exists():
        with open(existing_path) as f:
            existing = yaml.safe_load(f) or {}

        # Build a lookup: column -> bucket, from the existing manifest
        prior_classification = {
            col: bucket
            for bucket, cols in existing.items()
            for col in cols
        }

        # Re-sort: any column with a prior manual classification keeps it
        for bucket in list(categorized.keys()):
            categorized[bucket] = [
                col for col in categorized[bucket]
                if prior_classification.get(col, bucket) == bucket
            ]

        for col, bucket in prior_classification.items():
            if col in columns:
                categorized.setdefault(bucket, [])
                if col not in categorized[bucket]:
                    categorized[bucket].append(col)

        logger.info("Loaded %d prior manual classifications", len(prior_classification))

    logger.info("Total columns: %d", len(columns))
    for bucket, cols in categorized.items():
        logger.info("%s: %d columns", bucket, len(cols))

    if categorized.get("unknown"):
        logger.warning(
            "UNKNOWN columns require manual review before training: %s",
            categorized["unknown"],
        )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        yaml.dump(categorized, f, default_flow_style=False, sort_keys=False)

    logger.info("Manifest written to %s", output_path)
    
    
if __name__ == "__main__":
    build_manifest(
        raw_data_path="data/raw/accepted_loans.csv",
        output_path="config/feature_manifest.yaml",
    )