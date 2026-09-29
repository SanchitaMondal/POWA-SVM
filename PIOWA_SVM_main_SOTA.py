import PIOWA_SVM
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

import time
from sklearn.preprocessing import MinMaxScaler


# ___________Dataset Preprocessing______________________________________
# path = r"KEEL_Repositery\\abalone-3_vs_11.dat"
# path = r"KEEL_Repositery\\abalone-21_vs_8.dat"
# path = r"KEEL_Repositery\\dermatology-6.dat"
# path = r"KEEL_Repositery\\ecoli-0-1_vs_2-3-5.dat"
path = r"KEEL_Repositery\\ecoli-0-1-4-6_vs_5.dat"
print("Path to dataset files:", path)

# Load the dataset
df = pd.read_csv(path, comment='@', header=None)
df.columns = ['a1','a2','a3','a5','a6','a7', 'class']
df['class'] = df['class'].str.strip()
print(df.head()) 

value_counts = df["class"].value_counts()
print(value_counts)

categorical_columns = df.select_dtypes(include=['object']).columns
for column in categorical_columns:
    le = LabelEncoder()
    df[column] = le.fit_transform(df[column])

y = df["class"]
X = df.drop("class",axis=1)
print(X)
print(y)

# Convert y from {0,1} → {-1,+1}
y = 2 * y - 1
X= np.array(X)
y = np.array(y)

# Scale the dataset
scaler = MinMaxScaler()
X = scaler.fit_transform(X)

# # ____________________Prostate___________________________________
# path = r"AIME\\Prostate_Cancer.csv"
# print("Path to dataset files:", path)

# # Load the dataset
# df=pd.read_csv(path)
# df=df.drop('id',axis=1)
# print(df.head(3))

# categorical_columns = df.select_dtypes(include=['object']).columns
# for column in categorical_columns:
#     le = LabelEncoder()
#     df[column] = le.fit_transform(df[column])

# y = df["diagnosis_result"]
# X = df.drop("diagnosis_result",axis=1)
# print(X)
# print(y)

# # Convert y from {0,1} → {-1,+1}
# y = 2 * y - 1
# X= np.array(X)
# y = np.array(y)

# unique, counts = np.unique(y, return_counts=True)
# class_counts = dict(zip(unique, counts))
# print(class_counts)

# # Scale the dataset
# ss = StandardScaler()
# X= ss.fit_transform(X)

# ______________Train PIOWA_SVM Model_____________________________________

## Helper functions
import collections
from sklearn.metrics import precision_recall_curve, f1_score, accuracy_score, precision_score, recall_score, confusion_matrix

#CLASSIFIERS
def get_best_threshold_f1(X,y,y_pred):
  prec, recall, threshold = precision_recall_curve(y, y_pred)
  f1 = 2*prec*recall/(prec+recall)
  #return(threshold[np.where(f1==np.nanmax(f1))])
  return(0.5)

# def print_metrics(y_true,y_pred):
#   tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
#   specificity = tn / (tn+fp)
#   print(f"- Acc: {accuracy_score(y_true,y_pred)}\n- Rec: {recall_score(y_true,y_pred)}\n- Prec: {precision_score(y_true,y_pred)}\n- Spec: {specificity}\n- F1: {f1_score(y_true,y_pred)}")

def print_metrics(y_true, y_pred):
    # Get confusion matrix with explicit labels to ensure 2x2 shape
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    
    # Guard against division by zero
    recall      = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision   = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv         = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    accuracy    = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0

    # F-measure (F1): harmonic mean of precision and recall
    f_measure   = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    # G-mean1: geometric mean of sensitivity and specificity
    g_mean1     = np.sqrt(recall * specificity)
    # G-mean2: geometric mean of PPV and NPV (precision-based)
    g_mean2     = np.sqrt(precision * npv)

    # AUC - requires probabilities and both classes present
    if y_pred is not None and len(np.unique(y_true)) > 1:
        auc = roc_auc_score(y_true, y_pred)
    else:
        auc = 0.0   # undefined if only one class in fold

    print(f"Recall: {recall:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"Precision:   {precision:.4f}")
    print(f"NPV:         {npv:.4f}")
    print(f"Accuracy:    {accuracy:.4f}")
    print(f"f_measure:    {f_measure:.4f}")
    print(f"g_mean1:    {g_mean1:.4f}")
    print(f"g_mean2:    {g_mean2:.4f}")
    print(f"AUC:    {auc:.4f}")

def collect_metrics(y_true, y_pred):
    """Returns a dict of metrics for one fold."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    recall      = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision   = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv         = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    accuracy    = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0

    # F-measure (F1): harmonic mean of precision and recall
    f_measure   = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    # G-mean1: geometric mean of sensitivity and specificity
    g_mean1     = np.sqrt(recall * specificity)
    # G-mean2: geometric mean of PPV and NPV (precision-based)
    g_mean2     = np.sqrt(precision * npv)

    # AUC - requires probabilities and both classes present
    if y_pred is not None and len(np.unique(y_true)) > 1:
        auc = roc_auc_score(y_true, y_pred)
    else:
        auc = 0.0   # undefined if only one class in fold

    return {
        "Recall": recall,
        "Specificity": specificity,
        "Precision": precision,
        "npv": npv,
        "accuracy": accuracy,
        "f_measure": f_measure,
        "g_mean1": g_mean1,
        "g_mean2": g_mean2,
        "AUC": auc
    }

def print_mean_std(all_fold_metrics, model_name="Model"):
    """Accepts a list of dicts (one per fold) and prints mean ± std."""
    print(f"\n{'='*40}")
    print(f"{model_name} — Mean ± Std across folds")
    print(f"{'='*40}")
    for metric in all_fold_metrics[0].keys():
        values = [fold[metric] for fold in all_fold_metrics]
        print(f"{metric:<15}: {np.mean(values):.4f} ± {np.std(values):.4f}")



print("True Labels")
print(collections.Counter(y))
print()

# Lists to store outcomes
lr_metrics_per_fold = []   
rf_metrics_per_fold = []
dt_metrics_per_fold = []
gb_metrics_per_fold = []
nn_metrics_per_fold = []
svm_metrics_per_fold = []
cssvm_metrics_per_fold = []
powasvm_metrics_per_fold = []

lr_times_per_fold = []   
rf_times_per_fold = []
dt_times_per_fold = []
gb_times_per_fold = []
nn_times_per_fold = []
svm_times_per_fold = []
cssvm_times_per_fold = []
powasvm_times_per_fold = []

## K-fold cross-validation
classifier_dict = {}
classifier_thr = {}
kf = KFold(n_splits=10, shuffle=True, random_state=82)
i=0
fold_score = {}

# The cross-validation loop
for train_index, test_index in kf.split(X):
    # Split data based on loop indices
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    # Convert predictions back to {0, 1} for metrics
    y_test_01 = (y_test + 1) // 2

    print("\n\nFold ", i)

    print("######################## Black-box Prediction ####################")
    # Logistic Regression
    start = time.time()
    clf_lr = LogisticRegression().fit(X_train, y_train)
    end = time.time() - start
    lr_times_per_fold.append(end)
    ypred_lr = clf_lr.predict(X_test)
    print("\nLogistic Regression")
    print(collections.Counter(ypred_lr))
    ypred_lr01 = (ypred_lr + 1) // 2
    print_metrics(y_test_01, ypred_lr01)
    lr_metrics_per_fold.append(collect_metrics(y_test_01, ypred_lr01))

    # Random Forest
    start = time.time()
    clf_rf = RandomForestClassifier(random_state=1).fit(X_train, y_train)
    end = time.time() - start
    rf_times_per_fold.append(end)
    ypred_rf = clf_rf.predict(X_test)
    print("\nRandom Forest")
    print(collections.Counter(ypred_rf))
    ypred_rf01 = (ypred_rf + 1) // 2
    print_metrics(y_test_01, ypred_rf01)
    rf_metrics_per_fold.append(collect_metrics(y_test_01, ypred_rf01))

    # Decision tree
    start = time.time()
    clf_dt = DecisionTreeClassifier(random_state=1).fit(X_train, y_train)
    end = time.time() - start
    dt_times_per_fold.append(end)
    ypred_dt = clf_dt.predict(X_test)
    print("\nDecision tree")
    print(collections.Counter(ypred_dt))
    ypred_dt01 = (ypred_dt + 1) // 2
    print_metrics(y_test_01, ypred_dt01)
    dt_metrics_per_fold.append(collect_metrics(y_test_01, ypred_dt01))

    #Gradient Boosting
    start = time.time()
    clf_gb = GradientBoostingClassifier(random_state=42).fit(X_train, y_train)
    end = time.time() - start
    gb_times_per_fold.append(end)
    ypred_gb = clf_gb.predict(X_test)
    print("\nGradient Boosting")
    print(collections.Counter(ypred_gb))
    ypred_gb01 = (ypred_gb + 1) // 2
    print_metrics(y_test_01, ypred_gb01)
    gb_metrics_per_fold.append(collect_metrics(y_test_01, ypred_gb01))
        
    #Multi-layer perceptron (neural network)
    start = time.time()
    clf_nn = MLPClassifier(random_state=1).fit(X_train, y_train)
    end = time.time() - start
    nn_times_per_fold.append(end)
    ypred_proba = clf_nn.predict_proba(X_test)[:,1]
    sel_thr_nn = get_best_threshold_f1(X_test,y_test,ypred_proba)
    ypred_nn = (clf_nn.predict_proba(X_test)[:,1] >= sel_thr_nn).astype(int)
    print("\nMulti-layer Perceptron")
    print(collections.Counter(ypred_nn))
    ypred_nn01 = (ypred_nn + 1) // 2
    print_metrics(y_test_01, ypred_nn01)
    nn_metrics_per_fold.append(collect_metrics(y_test_01, ypred_nn01))

    # Support vector Machine
    start = time.time()
    clf_svc = SVC(kernel = "linear", gamma='scale').fit(X_train, y_train)
    end = time.time() - start
    svm_times_per_fold.append(end)
    ypred_svc = clf_svc.predict(X_test)
    print("\nSupport vector Machine")
    print(collections.Counter(ypred_svc))
    ypred_svc01 = (ypred_svc + 1) // 2
    print_metrics(y_test_01, ypred_svc01)
    svm_metrics_per_fold.append(collect_metrics(y_test_01, ypred_svc01))

    # Cost-sensitive Support vector Machine
    start = time.time()
    clf_cs_svc = SVC(kernel = "linear", gamma='scale', class_weight='balanced').fit(X_train, y_train)
    end = time.time() - start
    cssvm_times_per_fold.append(end)
    ypred_cs_svc = clf_cs_svc.predict(X_test)
    print("\nCost-sensitive Support vector Machine")
    print(collections.Counter(ypred_cs_svc))
    ypred_cs_svc01 = (ypred_cs_svc + 1) // 2
    print_metrics(y_test_01, ypred_cs_svc01)
    cssvm_metrics_per_fold.append(collect_metrics(y_test_01, ypred_cs_svc01))

    # POWA-SVM
    start = time.time()
    _, _, clf_powa_svm = PIOWA_SVM.powa_svm(X_train, y_train, C=1.2, max_iter=-1, 
                                                 owa_mode = "rim", alpha=2.0,
                                                 aggr_mode = "powa", 
                                                 bum_function = "quadratic"#"linear"# "exponential"##
                                                 )
    end = time.time() - start
    powasvm_times_per_fold.append(end)
    ypred_powa_svm = clf_powa_svm.predict(X_test)
    print("\nPOWA-SVM")
    print(collections.Counter(ypred_powa_svm))
    ypred_powa_svm01 = (ypred_powa_svm + 1) // 2
    print_metrics(y_test_01, ypred_powa_svm01)
    powasvm_metrics_per_fold.append(collect_metrics(y_test_01, ypred_powa_svm01))

    classifier_dict = {'LR': clf_lr, 'RF': clf_rf, 'DT': clf_dt, 'GB': clf_gb, 'NN': clf_nn, 
                       'SVC': clf_svc, 'CS_SVC': clf_cs_svc, 'POWA-SVM': clf_powa_svm}
    
    i=i+1

# ____________Evaluation_______________________________________
print_mean_std(lr_metrics_per_fold,  model_name="Logistic Regression")
print(f"Time: {np.mean(lr_times_per_fold):.4f} ± {np.std(lr_times_per_fold):.4f}")
print_mean_std(rf_metrics_per_fold,  model_name="Random Forest")
print(f"Time: {np.mean(rf_times_per_fold):.4f} ± {np.std(rf_times_per_fold):.4f}")
print_mean_std(dt_metrics_per_fold,  model_name="Decision Tree")
print(f"Time: {np.mean(dt_times_per_fold):.4f} ± {np.std(dt_times_per_fold):.4f}")
print_mean_std(gb_metrics_per_fold,  model_name="Gradiant Boosting")
print(f"Time: {np.mean(gb_times_per_fold):.4f} ± {np.std(gb_times_per_fold):.4f}")
print_mean_std(nn_metrics_per_fold,  model_name="Multi-layer Percepton")
print(f"Time: {np.mean(nn_times_per_fold):.4f} ± {np.std(nn_times_per_fold):.4f}")
print_mean_std(svm_metrics_per_fold, model_name="SVM")
print(f"Time: {np.mean(svm_times_per_fold):.4f} ± {np.std(svm_times_per_fold):.4f}")
print_mean_std(cssvm_metrics_per_fold, model_name="Cost-sensitive SVM")
print(f"Time: {np.mean(cssvm_times_per_fold):.4f} ± {np.std(cssvm_times_per_fold):.4f}")
print_mean_std(powasvm_metrics_per_fold, model_name="POWA-SVM")
print(f"Time: {np.mean(powasvm_times_per_fold):.4f} ± {np.std(powasvm_times_per_fold):.4f}")