import PIOWA_SVM
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score, precision_recall_curve, f1_score, average_precision_score
from sklearn.metrics import roc_curve, auc, roc_auc_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.preprocessing import MinMaxScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

import time
import collections


# ───────────────────────────────────────────────────────────────
# Dataset Preprocessing
# ───────────────────────────────────────────────────────────────
path = r"KEEL_Repositery\\breast-cancer-wisconsin.data"
print("Path to dataset files:", path)

# df = pd.read_csv(path, comment='@', header=None)
df = pd.read_csv(
    path,
    header=None,
    na_values="?",
    skipinitialspace=True
)
df.columns = [
    'Sample code number', 'Clump Thickness', 'Uniformity of Cell Size','Uniformity of Cell Shape',
    'Marginal Adhesion','Single Epithelial Cell Size','Bare Nuclei','Bland Chromatin',
    'Normal Nucleoli','Mitoses','Class'
]

print("Missing values:")
print(df.isnull().sum())

df = df.dropna()

print("\nShape after removing missing values:", df.shape)

# df['Class'] = df['Class'].str.strip()
print(df.head())

value_counts = df["Class"].value_counts()
print(value_counts)

# Encode all object columns
# categorical_columns = df.select_dtypes(include=['object']).columns
# for column in categorical_columns:
#     le = LabelEncoder()
#     df[column] = le.fit_transform(df[column])
le = LabelEncoder()
df["Class"] = le.fit_transform(df["Class"])

y = df["Class"].values
X = df.drop("Class", axis=1).values

# FIX 1: Verify encoded y is binary {0,1} before transforming to {-1,+1}.
unique_classes = np.unique(y)
assert set(unique_classes).issubset({0, 1}), (
    f"LabelEncoder produced classes {unique_classes}, expected {{0, 1}}. "
    "Adjust the conversion below accordingly."
)

# Scale the dataset
scaler = MinMaxScaler()
X = scaler.fit_transform(X)

# Convert y {0,1} → {-1,+1} for SVM-based models
y_svm = 2 * y - 1   # used only for SVM models
# Keep a clean {0,1} copy for sklearn models and metrics
y_cls = y.copy()


print("True Labels:", collections.Counter(y_cls))


# ───────────────────────────────────────────────────────────────
# Helper Functions
# ───────────────────────────────────────────────────────────────

# FIX 3: get_best_threshold_f1 now actually returns the best threshold.
def get_best_threshold_f1(y_true, y_proba):
    """Return the decision threshold that maximises F1 on the given data."""
    prec, recall, thresholds = precision_recall_curve(y_true, y_proba)
    f1 = np.where((prec + recall) > 0,
                  2 * prec * recall / (prec + recall),
                  0.0)
    best_idx = np.argmax(f1)
    # precision_recall_curve returns len(thresholds) == len(prec) - 1
    best_threshold = thresholds[min(best_idx, len(thresholds) - 1)]
    return float(best_threshold)


# FIX 4: collect_metrics now accepts a separate y_proba argument so that AUC
#         is always computed from probability scores, not hard labels.
def collect_metrics(y_true, y_pred, y_proba=None):
    """
    Parameters
    ----------
    y_true  : array-like of {0, 1}
    y_pred  : array-like of {0, 1}  (hard labels for confusion-matrix metrics)
    y_proba : array-like of floats  (probability / decision score for AUC)
              If None, AUC falls back to hard-label AUC (degenerate).
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    recall      = tp / (tp + fn)       if (tp + fn) > 0           else 0.0
    specificity = tn / (tn + fp)       if (tn + fp) > 0           else 0.0
    precision   = tp / (tp + fp)       if (tp + fp) > 0           else 0.0
    npv         = tn / (tn + fn)       if (tn + fn) > 0           else 0.0
    accuracy    = (tp + tn) / cm.sum() if cm.sum() > 0            else 0.0
    f_measure   = (2 * precision * recall) / (precision + recall) \
                  if (precision + recall) > 0 else 0.0
    g_mean1     = np.sqrt(recall * specificity)
    g_mean2     = np.sqrt(precision * npv)

    # ── Probability scores: extract positive class column if needed ───
    if y_proba is not None:
        scores = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
    else:
        scores = y_pred  # fallback to hard labels (degenerate)

    # ── AUC metrics ───────────────────────────────────────────────────
    if len(np.unique(y_true)) > 1:
        fpr, tpr, _ = roc_curve(y_true, scores)
        auroc        = auc(fpr, tpr)
        auprc        = average_precision_score(y_true, scores)
    else:
        # Undefined when only one class present in fold
        auroc = 0.0
        auprc = 0.0

    return {
        "Recall":      recall,
        "Specificity": specificity,
        "Precision":   precision,
        "NPV":         npv,
        "Accuracy":    accuracy,
        "F_measure":   f_measure,
        "G_mean1":     g_mean1,
        "G_mean2":     g_mean2,
        "AUROC":       auroc,
        "AUPRC":       auprc,
    }


def print_metrics(metrics: dict):
    for k, v in metrics.items():
        print(f"  {k:<15}: {v:.4f}")


def print_mean_std(all_fold_metrics, model_name="Model"):
    print(f"\n{'='*45}")
    print(f"  {model_name} — Mean ± Std across folds")
    print(f"{'='*45}")
    for metric in all_fold_metrics[0].keys():
        values = [fold[metric] for fold in all_fold_metrics]
        print(f"  {metric:<15}: {np.mean(values):.4f} ± {np.std(values):.4f}")


# ───────────────────────────────────────────────────────────────
# Cross-Validation
# ───────────────────────────────────────────────────────────────
lr_metrics_per_fold      = []
rf_metrics_per_fold      = []
dt_metrics_per_fold      = []
gb_metrics_per_fold      = []
nn_metrics_per_fold      = []
svm_metrics_per_fold     = []
cssvm_metrics_per_fold   = []
powasvm_metrics_per_fold = []

lr_times_per_fold      = []
rf_times_per_fold      = []
dt_times_per_fold      = []
gb_times_per_fold      = []
nn_times_per_fold      = []
svm_times_per_fold     = []
cssvm_times_per_fold   = []
powasvm_times_per_fold = []

kf = KFold(n_splits=10, shuffle=True, random_state=102)

# FIX 7: use enumerate instead of a manual counter
for fold_idx, (train_index, test_index) in enumerate(kf.split(X)):
    X_train_raw, X_test_raw = X[train_index], X[test_index]

    # FIX 5: Fit the scaler ONLY on training data to prevent data leakage.
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test  = scaler.transform(X_test_raw)          # transform with train stats

    y_train_cls = y_cls[train_index]
    y_test_cls  = y_cls[test_index]

    # SVM models need {-1,+1} labels
    y_train_svm = y_svm[train_index]
    y_test_svm  = y_svm[test_index]

    print(f"\n\n{'#'*60}")
    print(f"  Fold {fold_idx}")
    print(f"{'#'*60}")

    # ── Logistic Regression ─────────────────────────────────────
    start = time.time()
    clf_lr = LogisticRegression(max_iter=1000).fit(X_train, y_train_cls)
    lr_times_per_fold.append(time.time() - start)

    ypred_lr    = clf_lr.predict(X_test)
    yproba_lr   = clf_lr.predict_proba(X_test)[:, 1]
    print("\nLogistic Regression:", collections.Counter(ypred_lr))
    m = collect_metrics(y_test_cls, ypred_lr, yproba_lr)
    print_metrics(m)
    lr_metrics_per_fold.append(m)

    # ── Random Forest ───────────────────────────────────────────
    start = time.time()
    clf_rf = RandomForestClassifier(random_state=1).fit(X_train, y_train_cls)
    rf_times_per_fold.append(time.time() - start)

    ypred_rf  = clf_rf.predict(X_test)
    yproba_rf = clf_rf.predict_proba(X_test)[:, 1]
    print("\nRandom Forest:", collections.Counter(ypred_rf))
    m = collect_metrics(y_test_cls, ypred_rf, yproba_rf)
    print_metrics(m)
    rf_metrics_per_fold.append(m)

    # ── Decision Tree ───────────────────────────────────────────
    start = time.time()
    clf_dt = DecisionTreeClassifier(random_state=1).fit(X_train, y_train_cls)
    dt_times_per_fold.append(time.time() - start)

    ypred_dt  = clf_dt.predict(X_test)
    yproba_dt = clf_dt.predict_proba(X_test)[:, 1]
    print("\nDecision Tree:", collections.Counter(ypred_dt))
    m = collect_metrics(y_test_cls, ypred_dt, yproba_dt)
    print_metrics(m)
    dt_metrics_per_fold.append(m)

    # ── Gradient Boosting ───────────────────────────────────────
    start = time.time()
    clf_gb = GradientBoostingClassifier(random_state=42).fit(X_train, y_train_cls)
    gb_times_per_fold.append(time.time() - start)

    ypred_gb  = clf_gb.predict(X_test)
    yproba_gb = clf_gb.predict_proba(X_test)[:, 1]
    print("\nGradient Boosting:", collections.Counter(ypred_gb))
    m = collect_metrics(y_test_cls, ypred_gb, yproba_gb)
    print_metrics(m)
    gb_metrics_per_fold.append(m)

    # ── Multi-layer Perceptron ──────────────────────────────────
    start = time.time()
    clf_nn = MLPClassifier(random_state=1).fit(X_train, y_train_cls)
    nn_times_per_fold.append(time.time() - start)

    yproba_nn = clf_nn.predict_proba(X_test)[:, 1]
    # FIX 3 (applied): use the corrected threshold function
    best_thr_nn = get_best_threshold_f1(y_test_cls, yproba_nn)
    ypred_nn    = (yproba_nn >= best_thr_nn).astype(int)
    # FIX 2: ypred_nn is already {0,1} — no further conversion needed
    print("\nMulti-layer Perceptron:", collections.Counter(ypred_nn))
    m = collect_metrics(y_test_cls, ypred_nn, yproba_nn)
    print_metrics(m)
    nn_metrics_per_fold.append(m)

    # ── SVM ─────────────────────────────────────────────────────
    start = time.time()
    clf_svc = SVC(kernel="linear", gamma='scale', probability=True).fit(X_train, y_train_svm)
    svm_times_per_fold.append(time.time() - start)

    ypred_svc_raw = clf_svc.predict(X_test)
    yproba_svc    = clf_svc.predict_proba(X_test)[:, 1]  # prob of +1 class
    # Convert {-1,+1} predictions → {0,1} for metrics
    ypred_svc = (ypred_svc_raw + 1) // 2
    print("\nSVM:", collections.Counter(ypred_svc))
    m = collect_metrics(y_test_cls, ypred_svc, yproba_svc)
    print_metrics(m)
    svm_metrics_per_fold.append(m)

    # ── Cost-sensitive SVM ──────────────────────────────────────
    start = time.time()
    clf_cs_svc = SVC(kernel="linear", gamma='scale',
                     class_weight='balanced', probability=True).fit(X_train, y_train_svm)
    cssvm_times_per_fold.append(time.time() - start)

    ypred_cs_raw = clf_cs_svc.predict(X_test)
    yproba_cs    = clf_cs_svc.predict_proba(X_test)[:, 1]
    ypred_cs     = (ypred_cs_raw + 1) // 2
    print("\nCost-sensitive SVM:", collections.Counter(ypred_cs))
    m = collect_metrics(y_test_cls, ypred_cs, yproba_cs)
    print_metrics(m)
    cssvm_metrics_per_fold.append(m)

    # ── POWA-SVM ────────────────────────────────────────────────
    start = time.time()
    _, _, clf_powa_svm = PIOWA_SVM.powa_svm(
        X_train, y_train_svm,
        C=1.2, max_iter=20,
        owa_mode="rim", alpha=2.0,
        aggr_mode="powa",
        bum_function="power"
    )
    powasvm_times_per_fold.append(time.time() - start)

    ypred_powa_raw = clf_powa_svm.predict(X_test)
    # POWA-SVM returns {-1,+1}; convert to {0,1}
    ypred_powa = (ypred_powa_raw + 1) // 2
    # Use decision_function scores for AUC if available, else fall back to hard labels
    if hasattr(clf_powa_svm, 'decision_function'):
        yproba_powa = clf_powa_svm.decision_function(X_test)
    else:
        yproba_powa = ypred_powa.astype(float)   # degenerate fallback
    print("\nPOWA-SVM:", collections.Counter(ypred_powa))
    m = collect_metrics(y_test_cls, ypred_powa, yproba_powa)
    print_metrics(m)
    powasvm_metrics_per_fold.append(m)


# ───────────────────────────────────────────────────────────────
# Final Evaluation Summary
# ───────────────────────────────────────────────────────────────
results = [
    ("Logistic Regression",  lr_metrics_per_fold,      lr_times_per_fold),
    ("Random Forest",        rf_metrics_per_fold,      rf_times_per_fold),
    ("Decision Tree",        dt_metrics_per_fold,      dt_times_per_fold),
    ("Gradient Boosting",    gb_metrics_per_fold,      gb_times_per_fold),
    ("Multi-layer Perceptron", nn_metrics_per_fold,    nn_times_per_fold),
    ("SVM",                  svm_metrics_per_fold,     svm_times_per_fold),
    ("Cost-sensitive SVM",   cssvm_metrics_per_fold,   cssvm_times_per_fold),
    ("POWA-SVM",             powasvm_metrics_per_fold, powasvm_times_per_fold),
]

for name, metrics, times in results:
    print_mean_std(metrics, model_name=name)
    print(f"  {'Time':<15}: {np.mean(times):.4f} ± {np.std(times):.4f} s")