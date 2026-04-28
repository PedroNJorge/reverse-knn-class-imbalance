import pandas as pd
import numpy as np
import os
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef, f1_score
from sklearn.preprocessing import StandardScaler
from scipy.stats import wilcoxon
from knn import KNNClassifier
import sys
import warnings

# Add current directory to path to import local modules
sys.path.append(os.getcwd())

warnings.filterwarnings('ignore', category=RuntimeWarning, module='sklearn.utils.extmath')


def load_datasets(directory):
    datasets = {}
    for file in os.listdir(directory):
        file_path = os.path.join(directory, file)
        df = pd.read_csv(file_path)

        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values
        datasets[file] = (X, y)
    return datasets


def inner_grid_search(X_train, y_train, k_values, weight_type):
    """Finds the best k for a specific weight type using internal CV."""
    best_k = k_values[0]
    best_score = -1

    # Inner CV for hyperparameter tuning
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for k in k_values:
        fold_scores = []
        for train_idx, val_idx in inner_cv.split(X_train, y_train):
            X_t, X_v = X_train[train_idx], X_train[val_idx]
            y_t, y_v = y_train[train_idx], y_train[val_idx]

            # Skip folds with only one class in validation
            if len(np.unique(y_v)) < 2:
                print("Skipping fold")
                continue

            # Skip if training set is too small for kNN
            if len(X_t) < k:
                print("Skipping fold")
                continue

            scaler = StandardScaler()
            X_t_scaled = scaler.fit_transform(X_t)
            X_v_scaled = scaler.transform(X_v)

            knn = KNNClassifier(k=k, weights=weight_type)
            knn.fit(X_t_scaled, y_t)
            y_pred = knn.predict(X_v_scaled)
            fold_scores.append(matthews_corrcoef(y_v, y_pred))

        avg_score = np.mean(fold_scores)
        if avg_score > best_score:
            best_score = avg_score
            best_k = k

    return best_k


def run_benchmark(datasets):
    k_values = [1, 3, 5, 7, 9]
    # 5-fold repeated 2 times for a total of 10 evaluations per dataset
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)

    final_results = []

    for name, (X, y) in datasets.items():
        print(f"\nProcessing {name}...")
        scores_uniform = {'balanced_acc': [], 'mcc': [], 'f1': []}
        # scores_weighted = {'balanced_acc': [], 'mcc': [], 'f1': []}

        fold_idx = 1
        for train_idx, test_idx in rskf.split(X, y):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # 1. Standard kNN (Uniform) - Find best k
            best_k_u = inner_grid_search(X_train, y_train, k_values, 'uniform')

            # 2. Modified kNN (Inverse Squared) - Find best k
            # best_k_w = inner_grid_search(X_train, y_train, k_values, 'inverse_squared')

            # Final Evaluation on this fold's test set
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # Score Uniform
            knn_u = KNNClassifier(k=best_k_u, weights='uniform')
            knn_u.fit(X_train_scaled, y_train)
            y_pred_u = knn_u.predict(X_test_scaled)
            scores_uniform['balanced_acc'].append(balanced_accuracy_score(y_test, y_pred_u))
            scores_uniform['mcc'].append(matthews_corrcoef(y_test, y_pred_u))
            scores_uniform['f1'].append(f1_score(y_test, y_pred_u))

            # Score Weighted
            """
            knn_w = KNNClassifier(k=best_k_w, weights='inverse_squared')
            knn_w.fit(X_train_scaled, y_train)
            y_pred_w = knn_w.predict(X_test_scaled)
            scores_weighted['balanced_acc'].append(balanced_accuracy_score(y_test, y_pred_w))
            scores_weighted['mcc'].append(matthews_corrcoef(y_test, y_pred_w))
            scores_weighted['f1'].append(f1_score(y_test, y_pred_w))
            """
            print(f"  Fold {fold_idx}/10 completed", end='\r')
            fold_idx += 1

        final_results.append({
            'Dataset': name,
            'Uniform_Balanced_ACC_Mean': np.mean(scores_uniform['balanced_acc']),
            # 'Weighted_Balanced_ACC_Mean': np.mean(scores_weighted['balanced_acc']),
            'Uniform_Balanced_ACC_Std': np.std(scores_uniform['balanced_acc']),
            # 'Weighted_Balanced_ACC_Std': np.std(scores_weighted['balanced_acc']),
            'Uniform_MCC_Mean': np.mean(scores_uniform['mcc']),
            # 'Weighted_MCC_Mean': np.mean(scores_weighted['mcc']),
            'Uniform_MCC_Std': np.std(scores_uniform['mcc']),
            # 'Weighted_MCC_Std': np.std(scores_weighted['mcc']),
            'Uniform_F1_Mean': np.mean(scores_uniform['f1']),
            # 'Weighted_F1_Mean': np.mean(scores_weighted['f1']),
            'Uniform_F1_Std': np.std(scores_uniform['f1']),
            # 'Weighted_F1_Std': np.std(scores_weighted['f1'])
        })
        print(pd.DataFrame(final_results).to_string(index=False))
        print(f"\n  {name} Done.")

    return pd.DataFrame(final_results)


def main():
    dataset_dir = './class_imbalance_processed/'
    datasets = load_datasets(dataset_dir)

    if not datasets:
        print(f"No datasets found. Please ensure CSV files are in {dataset_dir}")
        return

    print("Starting Rigorous Benchmarking (Repeated Stratified K-Fold)...")
    results_df = run_benchmark(datasets)

    print("\n" + "="*50)
    print("FINAL COMPARISON TABLE")
    print("="*50)
    print(results_df.to_string(index=False))

    # Perform Wilcoxon Signed-Rank Test
    """
    if len(results_df) >= 2:
        stat, p_value = wilcoxon(results_df['Uniform_Mean'], results_df['Weighted_Mean'])
        print("\n" + "="*50)
        print("STATISTICAL TEST (Wilcoxon Signed-Rank)")
        print("="*50)
        print(f"Statistic: {stat:.4f}")
        print(f"P-Value: {p_value:.4f}")
        if p_value < 0.05:
            print("Result: Statistically Significant Difference (p < 0.05)")
        else:
            print("Result: No Statistically Significant Difference (p >= 0.05)")
    else:
        print("\nNot enough datasets for a Wilcoxon test (need at least 2, preferably 10+).")
    """

    results_df.to_csv('./rigorous_results.csv', index=False)


if __name__ == "__main__":
    main()
