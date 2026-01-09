import re
from urllib.parse import urlparse

import pandas as pd
import numpy as np

from tqdm.auto import tqdm

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)

from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

def load_data():
    print("=== Step 1: Loading dataset from Kaggle/cache... ===")
    import kagglehub
    from kagglehub import KaggleDatasetAdapter

    file_path = "new_data_urls.csv"

    df = kagglehub.load_dataset(
        KaggleDatasetAdapter.PANDAS,
        "harisudhan411/phishing-and-legitimate-urls",
        file_path,
    )

    df = df.drop_duplicates(subset=["url"])

    before = df.shape[0]
    df = df[df["status"].notna()]
    after = df.shape[0]
    print(f"Dropped {before - after} rows with NaN status labels.")

    df["status"] = df["status"].astype(int)

    df = df.reset_index(drop=True)
    print("Data shape after dedup & dropna:", df.shape)
    print("Label distribution:\n", df["status"].value_counts())
    print()
    return df


ip_pattern = re.compile(r'^\d{1,3}(\.\d{1,3}){3}$')

def extract_features_from_url(url: str) -> dict:
    u = str(url).strip()
    if not u:
        return {
            "url_length": 0,
            "num_dots": 0,
            "num_hyphens": 0,
            "num_digits": 0,
            "digit_ratio": 0.0,
            "has_at": 0,
            "has_https": 0,
            "num_subdirs": 0,
            "has_query": 0,
            "has_ip": 0,
            "contains_login": 0,
            "contains_verify": 0,
            "contains_secure": 0,
            "contains_bank": 0,
        }

    if "://" not in u:
        u = "http://" + u

    try:
        parsed = urlparse(u)
        netloc = parsed.netloc or parsed.path
        path = parsed.path or ""
    except ValueError:
        parsed = None
        netloc = ""
        path = ""

    url_lower = u.lower()
    url_length = len(u)
    num_dots = u.count(".")
    num_hyphens = u.count("-")
    num_digits = sum(c.isdigit() for c in u)

    has_https = 0
    if parsed is not None and parsed.scheme == "https":
        has_https = 1

    has_ip = 0
    if netloc:
        host_part = netloc.split(":")[0]
        if ip_pattern.match(host_part) is not None:
            has_ip = 1

    return {
        "url_length": url_length,
        "num_dots": num_dots,
        "num_hyphens": num_hyphens,
        "num_digits": num_digits,
        "digit_ratio": num_digits / url_length if url_length > 0 else 0.0,
        "has_at": int("@" in u),
        "has_https": has_https,
        "num_subdirs": path.count("/") if path else 0,
        "has_query": int("?" in u),
        "has_ip": has_ip,

        "contains_login": int("login" in url_lower or "signin" in url_lower),
        "contains_verify": int("verify" in url_lower),
        "contains_secure": int("secure" in url_lower or "security" in url_lower),
        "contains_bank": int(
            "bank" in url_lower
            or "paypal" in url_lower
            or "appleid" in url_lower
            or "account" in url_lower
        ),
    }


def build_feature_dataframe(df_raw: pd.DataFrame, name: str) -> pd.DataFrame:
    print(f"=== Step 2: Building features for {name} set, size = {len(df_raw)} ===")
    features = []
    for url in tqdm(df_raw["url"], desc=f"Extracting URL features ({name})"):
        features.append(extract_features_from_url(url))

    feat_df = pd.DataFrame(features)

    labels = df_raw["status"].reset_index(drop=True).astype(int)
    feat_df["label"] = labels  # 0=phishing, 1=legit

    print(f"Finished feature building for {name}.\n")
    return feat_df


def rule_score(feat_row: pd.Series) -> float:
    score = 0.0

    if feat_row["url_length"] > 80:
        score += 1
    if feat_row["num_dots"] > 4:
        score += 1
    if feat_row["num_hyphens"] > 3:
        score += 1
    if feat_row["digit_ratio"] > 0.3:
        score += 1
    if feat_row["has_ip"] == 1:
        score += 2
    if feat_row["has_at"] == 1:
        score += 2

    if feat_row["contains_login"] == 1:
        score += 1
    if feat_row["contains_verify"] == 1:
        score += 1
    if feat_row["contains_secure"] == 1:
        score += 0.5
    if feat_row["contains_bank"] == 1:
        score += 1

    return score


def rule_predict(feat_df: pd.DataFrame, threshold: float) -> np.ndarray:
    scores = feat_df.apply(rule_score, axis=1)
    preds = np.where(scores >= threshold, 0, 1)
    return preds


def tune_rule_threshold(feat_val: pd.DataFrame, y_val: pd.Series):
    from sklearn.metrics import f1_score

    print("=== Step 3: Tuning rule-based threshold on validation set ===")

    y_val_series = pd.Series(y_val).astype(float)
    mask = ~y_val_series.isna()
    if mask.sum() < len(y_val_series):
        print(f"[Warning] Detected {len(y_val_series) - mask.sum()} NaN labels in val set, dropping them for tuning.")

    y_clean = y_val_series[mask].astype(int).to_numpy()
    feat_clean = feat_val.loc[mask].reset_index(drop=True)

    if "label" in feat_clean.columns:
        feat_clean = feat_clean.drop(columns=["label"])

    best_t = None
    best_f1 = -1.0

    thresholds = np.arange(1.0, 7.0, 0.5)
    for t in tqdm(thresholds, desc="Scanning thresholds"):
        preds = rule_predict(feat_clean, t)
        f1 = f1_score(y_clean, preds, average="binary", pos_label=0)
        print(f"Threshold {t:.2f} -> F1(phishing positive) = {f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            best_t = t

    print(f"\n[Rule] Best threshold on val: {best_t:.2f}, F1 = {best_f1:.4f}\n")
    return best_t


def train_ml_model(feat_train: pd.DataFrame, y_train: pd.Series):
    print("=== Step 4: Training ML model (RandomForest) ===")
    X_train = feat_train.drop(columns=["label"])
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    rf.fit(X_train, y_train)
    print("RandomForest training finished.\n")
    return rf


def evaluate_model(name: str, y_true, y_pred, y_proba=None):
    y_true_arr = np.asarray(y_true)
    print(f"\n========== {name} ==========")
    print("Confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_true_arr, y_pred))
    print("\nClassification report:")
    print(classification_report(y_true_arr, y_pred, digits=4))
    if y_proba is not None:
        try:
            auc = roc_auc_score(y_true_arr, y_proba)
            print("ROC-AUC:", auc)
        except ValueError:
            pass

from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import numpy as np

def plot_roc_curve_ml(
    y_true,
    y_proba,
    title="ROC Curve (ML-based RandomForest)",
    save_path=None
):
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba).astype(float)

    fpr, tpr, _ = roc_curve(y_true, y_proba, pos_label=1)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    ax.plot(
        fpr, tpr,
        color="#4CC9F0",
        linewidth=2.5,
        label=f"AUC = {roc_auc:.4f}"
    )

    ax.plot(
        [0, 1], [0, 1],
        linestyle="--",
        linewidth=1.5,
        color="white",
        alpha=0.6
    )

    ax.set_xlabel("False Positive Rate", color="white", fontsize=11)
    ax.set_ylabel("True Positive Rate", color="white", fontsize=11)
    ax.set_title(title, color="white", fontsize=13, pad=10)

    ax.tick_params(axis="both", colors="white")

    for spine in ax.spines.values():
        spine.set_color("white")

    legend = ax.legend(
        loc="lower right",
        frameon=False,
        fontsize=10
    )
    for text in legend.get_texts():
        text.set_color("white")

    plt.tight_layout()

    if save_path:
        plt.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight",
            transparent=True
        )
        print(f"[Saved] Transparent ROC curve -> {save_path}")

    plt.close()

def main():
    df = load_data()

    print("=== Step 2: Splitting train/val/test ===")
    train_df, temp_df = train_test_split(
        df,
        test_size=0.3,
        stratify=df["status"],
        random_state=42,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        stratify=temp_df["status"],
        random_state=42,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    print("Train size:", len(train_df))
    print("Val size:", len(val_df))
    print("Test size:", len(test_df))
    print()

    train_feat = build_feature_dataframe(train_df, "train")
    val_feat = build_feature_dataframe(val_df, "val")
    test_feat = build_feature_dataframe(test_df, "test")

    print("NaN in train labels:", train_feat["label"].isna().sum())
    print("NaN in val labels:", val_feat["label"].isna().sum())
    print("NaN in test labels:", test_feat["label"].isna().sum())
    print()

    best_threshold = tune_rule_threshold(val_feat, val_feat["label"])

    print("=== Step 5: Evaluating rule-based detector on test set ===")
    rule_test_preds = rule_predict(test_feat.drop(columns=["label"]), best_threshold)
    evaluate_model("Rule-based detector", test_feat["label"], rule_test_preds)

    rf = train_ml_model(train_feat, train_feat["label"])

    print("=== Step 6: Evaluating ML-based detector on test set ===")
    X_test = test_feat.drop(columns=["label"])
    ml_test_preds = rf.predict(X_test)
    ml_test_proba = rf.predict_proba(X_test)[:, 1]
    evaluate_model(
        "ML-based detector (RandomForest)",
        test_feat["label"],
        ml_test_preds,
        ml_test_proba
    )

    plot_roc_curve_ml(
        y_true=test_feat["label"],
        y_proba=ml_test_proba,
        title="ROC Curve (ML-based RandomForest)",
        save_path="roc_curve_ml.png"
    )

    print("\n=== Step 7: Alert-level comparison ===")
    y_true = test_feat["label"].to_numpy()
    rule_fp = np.sum((y_true == 1) & (rule_test_preds == 0))
    rule_fn = np.sum((y_true == 0) & (rule_test_preds == 1))
    ml_fp = np.sum((y_true == 1) & (ml_test_preds == 0))
    ml_fn = np.sum((y_true == 0) & (ml_test_preds == 1))

    print(f"Rule-based: False Positives = {rule_fp}, False Negatives = {rule_fn}")
    print(f"ML-based  : False Positives = {ml_fp}, False Negatives = {ml_fn}")
    print("\n=== Done. ===")


if __name__ == "__main__":
    main()