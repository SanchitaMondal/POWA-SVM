import numpy as np
from sklearn.svm import SVC
from sklearn.inspection import DecisionBoundaryDisplay
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report


# Compute slack values
def compute_slack(X, y, w, b):
    margin = y * (X @ w + b)
    return np.maximum(0, 1 - margin)

# Calculate OWA weights
def owa_weights(n, mode="decreasing", alpha=None):

    if mode == "mean":
        w = np.ones(n)
    elif mode == "max":
        w = np.zeros(n)
        w[0] = 1
    elif mode == "decreasing":
        w = np.linspace(n, 1, n)
    elif mode == "rim":
        if alpha is None:
            raise ValueError("alpha parameter required for RIM quantifier")

        # RIM quantifier: Q(r) = r^alpha
        # OWA weight: w_i = Q(i/n) - Q((i-1)/n)
        w = np.zeros(n)
        for i in range(1, n + 1):
            q_i = (i / n) ** alpha
            q_i_minus_1 = ((i - 1) / n) ** alpha
            w[i - 1] = q_i - q_i_minus_1
    else:
        raise ValueError(f"Unknown OWA mode: {mode}")

    return w / np.sum(w)

## Compute PIOWA weights
# Support Measure
def support(a, b, method='proximity'):
    diff = abs(a - b)

    if method == 'proximity':
        max_diff = 1.0
        sup = max(0, 1 - diff / max_diff)
    else:
        raise ValueError(f"Unknown support method: {method}")

    return np.clip(sup, 0, 1)

# BUM funtion
# def bum(x, bum_function, alpha):

#     import math

#     if bum_function == 'linear':
#         return x * alpha
#     elif bum_function == 'quadratic':
#         return x ** alpha
#     elif bum_function == 'exponential':
#         return math.exp(-alpha * x)
#     else:
#         raise ValueError(f"Unknown BUM function: {bum_function}")
# BUM funtion
def bum(x, bum_function, alpha):

    if bum_function == 'linear':
        return x #* alpha
    elif bum_function == "power":
        # alpha < 1 → optimistic, alpha > 1 → pessimistic
        return np.power(x, alpha)
    elif bum_function == "exponential":
        if alpha == 0:
            return x  # Degenerates to linear
        # alpha > 0 → convex (pessimistic), alpha < 0 → concave (optimistic)
        return (np.exp(alpha * x) - 1) / (np.exp(alpha) - 1)
    elif bum_function == "logarithmic":
        # alpha > 0, concave → optimistic
        if alpha <= 0:
            raise ValueError("Alpha must be > 0 for logarithmic BUM.")
        return np.log(alpha * x + 1) / np.log(alpha + 1)
    elif bum_function == "polynomial":
        # S-shaped, no alpha needed
        return 3 * x**2 - 2 * x**3
    else:
        raise ValueError(f"Unknown BUM function: {bum_function}")

def calculate_powa_weights(X, y, w, b, bum_function='quadratic', alpha = 0.5,  minority_class=None):

    n_samples = len(X)

    # Compute slack variables
    slack_variables = compute_slack(X, y, w, b)
    #print('slack_variables: \n', slack_variables)

    # Identify non-zero slack variables
    non_zero_mask = slack_variables > 1e-10
    non_zero_slack_indices = np.where(non_zero_mask)[0]
    non_zero_slack_values = slack_variables[non_zero_mask]
    #print('non_zero_slack_values: \n', non_zero_slack_values)

    if len(non_zero_slack_indices) == 0:
        # No slack violations - return uniform weights
        return np.ones(n_samples), 0.0, minority_class # sample_weights, powa_loss, minority_class

    # Find minority class
    non_zero_slack_labels = y[non_zero_slack_indices]
    #print('non_zero_slack_labels: \n', non_zero_slack_labels)
    if minority_class is None:
        unique, counts = np.unique(non_zero_slack_labels, return_counts=True)
        #class_counts = dict(zip(unique, counts))
        #minority_class = min(class_counts, key=class_counts.get)
        minority_class = unique[np.argmin(counts)]
    #print('minority_class: \n', minority_class)

    # Get indices of minority and majority class samples
    minority_mask = non_zero_slack_labels == minority_class
    minority_indices = np.where(minority_mask)[0]
    majority_indices = np.where(~minority_mask)[0]

    # Sort each group by slack (descending)
    minority_sorted = minority_indices[np.argsort(-non_zero_slack_values[minority_indices])]
    majority_sorted = majority_indices[np.argsort(-non_zero_slack_values[majority_indices])]

    # Combine: minority first, then majority
    priority_order = np.concatenate([minority_sorted, majority_sorted])
    ordered_slack_values = non_zero_slack_values[priority_order]
    ordered_original_indices = non_zero_slack_indices[priority_order]
    #print('ordered_slack_values: \n', ordered_slack_values)
    #print('ordered_original_indices: \n', ordered_original_indices)

    # Normalize slack values
    normalized_slack = ordered_slack_values/np.sum(ordered_slack_values)
    #print('normalized_slack: \n', normalized_slack)

    # Compute POWA weights
    n = len(normalized_slack)
    ## Calculate similarity using support measure
    T = np.zeros(n)
    for i in range(n):
        for j in range(n):
            if i != j and i>j:
                T[i] += support(normalized_slack[i],
                                normalized_slack[j], method="proximity")
    #print('T values: ', T)
    ## Compute V_index(i) = 1 + T(a_index(i))
    V = 1 + T
    T_V = np.sum(V)
    # print(f"V values: {V}")
    # print(f"T_V (sum of V): {T_V}")
    ## Compute cumulative R_i
    R = np.cumsum(V)
    R_ = np.insert(R, 0, 0)
    #print(f"Cumulative R: {R_}")
    ## Compute POWA weights
    weights = np.zeros(n)
    #weights[0] = bum(R[0] / T_V, bum_function, alpha)
    for i in range(1, n+1):
        weights[i-1] = bum(R_[i] / T_V, bum_function, alpha) - bum(R_[i-1] / T_V, bum_function, alpha)
    ## Ensure weights are non-negative and normalized
    weights = np.maximum(weights, 0)
    #weights = weights / np.sum(weights)
    # print(f"POWA weights: {weights}")
    # print(f"Weights sum: {np.sum(weights)}")
    ## POWA loss
    powa_loss = np.sum(weights * ordered_slack_values)

    # Create sample_weight array for all training samples
    sample_weight = np.zeros(n_samples)
    #min_weight = 0.01
    #sample_weight = np.ones(n_samples) * min_weight

    # Assign calculated weights to non-zero slack samples
    for i in range(len(ordered_original_indices)):
        orig_idx = ordered_original_indices[i]
        sample_weight[orig_idx] = weights[i]

    return sample_weight, powa_loss, minority_class

## PIOWA-SVM Model
def powa_svm(X, y, C=1.2, max_iter=20, tol=1e-3, owa_mode = "rim",
             alpha = None, aggr_mode = "powa", bum_function = 'linear'):
    # X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=100)
    X_train, y_train = X, y
    n = len(y_train)

    # Step 1: initial classical SVM
    svm = SVC(kernel="linear", C=C, max_iter=1000, gamma='scale')#(kernel="linear", C=C)
    # svm = SVC(kernel="linear", gamma='scale')#(kernel="linear", C=C)
    svm.fit(X_train, y_train)

    # Evaluate
    # y_pred = svm.predict(X_test)
    # acc = accuracy_score(y_test, y_pred)
    # print(f"\nFirst Train Accuracy: {acc:.3f}")

    # print("First SVM Classification Report:")
    # print(classification_report(y_test, y_pred))

    w = svm.coef_[0]
    b = svm.intercept_[0]

    prev_obj = np.inf

    for _ in range(max_iter) if max_iter != -1 else iter(int, 1):

        if aggr_mode == 'powa':
             # Step 2: Compute sample weights, and POWA aggregration
            unique, counts = np.unique(y_train, return_counts=True)
            class_counts = dict(zip(unique, counts))
            minority_class = min(class_counts, key=class_counts.get)
            sample_weights, owa_loss, minority_class  = calculate_powa_weights(X_train, y_train, w, b,
                                                                               bum_function, alpha, minority_class)
            #print("sample_weights: ", sample_weights)
            #print("minority_class: ", minority_class)
        else:
            #'''
            # Step 2: compute slack
            slack = compute_slack(X_train, y_train, w, b)

            # Step 3: order slack
            order = np.argsort(slack)[::-1]
            ordered_slack = slack[order]

            # Step 4: OWA aggregation
            owa_w = owa_weights(n, owa_mode, alpha)
            owa_loss = np.sum(owa_w * ordered_slack)

            # Step 5: sample weights (mapped back)
            sample_weights = np.zeros(n)
            sample_weights[order] = owa_w
            #print("sample_weights: ", sample_weights)#'''

        # Clip weights to a small minimum instead of allowing true zeros
        MIN_WEIGHT = 1e-3
        sample_weights = np.clip(sample_weights, MIN_WEIGHT, None)
        # Normalize so weights sum to n_samples (sklearn convention)
        #sample_weights = sample_weights / sample_weights.sum() * len(sample_weights)

        # Step 6: retrain weighted SVM
        eps = 1e-6
        c_val = 0.25 / max(sample_weights.mean(), eps)
        # c_val = C
        # svm = SVC(kernel="linear", C=c_val, max_iter=1000, gamma='scale')
        svm = SVC(kernel="linear", C=c_val, gamma='scale')
        svm.fit(X_train, y_train, sample_weight=sample_weights)

        w = svm.coef_[0]
        b = svm.intercept_[0]

        # Objective value
        obj = 0.5 * np.dot(w, w) + C * owa_loss

        # Evaluate
        # y_pred = svm.predict(X_test)
        # acc = accuracy_score(y_test, y_pred)

        # print(f"Iter {it+1:02d} | OWA loss: {owa_loss:.4f} | Slack : {obj:.4f} | Test accuracy: {acc:.3f}")

        # Convergence check
        if abs(prev_obj - obj) < tol:
            print("Converged.")
            break

        prev_obj = obj

    return w, b, svm