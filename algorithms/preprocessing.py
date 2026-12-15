import os

# FEATURE_SET picks which train/test split every notebook loads:
#   "full"  (default) -> ../dataset/train.csv / test.csv  (all 67 features)
#   "top19"           -> ../dataset/train_top19.csv / test_top19.csv
#                        (top 19 XGBoost-importance features from DataVisualization.ipynb)
# e.g.  FEATURE_SET=top19 jupyter nbconvert --execute ...   (run from algorithms/)
FEATURE_SET = os.environ.get("FEATURE_SET", "full").strip().lower()
if FEATURE_SET not in ("full", "top19"):
    raise ValueError(f"FEATURE_SET must be 'full' or 'top19', got {FEATURE_SET!r}")

DATA_PATH = "../dataset/50-50undersampled.csv"  # built by DataVisualization.ipynb
if FEATURE_SET == "top19":
    TRAIN_DATA_PATH = "../dataset/train_top19.csv"
    TEST_DATA_PATH = "../dataset/test_top19.csv"
    IMAGES_DIR = "./Images/top19"   # keeps the 67-feature plots untouched
    ARTIFACT_DIR = "./top19"        # saved models / exported figures
else:
    TRAIN_DATA_PATH = "../dataset/train.csv"
    TEST_DATA_PATH = "../dataset/test.csv"
    IMAGES_DIR = "./Images"
    ARTIFACT_DIR = "."
TEST_SIZE = 0.20
RANDOM_STATE = 42

for _model_dir in ("GaussianNB", "DecisionTree", "RandomForest", "XGBoost", "ANN", "SVM"):
    os.makedirs(os.path.join(IMAGES_DIR, _model_dir), exist_ok=True)
os.makedirs(ARTIFACT_DIR, exist_ok=True)

IMPUTE_COLS = [
    "num_tl_120dpd_2m",
    "mo_sin_old_il_acct",
    "emp_length",
    "pct_tl_nvr_dlq",
    "tot_cur_bal",
    "num_accts_ever_120_pd",
    "tot_hi_cred_lim",
    "num_tl_op_past_12m",
    "num_tl_90g_dpd_24m",
    "num_tl_30dpd",
    "num_rev_tl_bal_gt_0",
    "num_rev_accts",
    "num_op_rev_tl",
    "num_il_tl",
    "num_bc_tl",
    "total_rev_hi_lim",
    "num_actv_rev_tl",
    "num_actv_bc_tl",
    "total_il_high_credit_limit",
    "avg_cur_bal",
    "mo_sin_rcnt_tl",
    "mo_sin_rcnt_rev_tl_op",
    "mo_sin_old_rev_tl_op",
    "tot_coll_amt",
    "bc_util",
    "percent_bc_gt_75",
    "bc_open_to_buy",
    "num_bc_sats",
    "acc_open_past_24mths",
    "total_bal_ex_mort",
    "total_bc_limit",
    "mort_acc",
    "revol_util",
    "pub_rec_bankruptcies",
    "dti",
    "inq_last_6mths",
    "collections_12_mths_ex_med",
    "chargeoff_within_12_mths",
    "tax_liens",
]