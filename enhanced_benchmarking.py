import pandas as pd
import numpy as np
import os
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef
from sklearn.preprocessing import StandardScaler
from knn import KNNClassifier
import sys

# Add current directory to path to import local modules
sys.path.append(os.getcwd())

def load_datasets(directory):
    datasets = {}
    
    # WDBC
    wdbc = pd.read_csv(os.path.join(directory, 'wdbc.csv'), header=None)
    X_wdbc = wdbc.iloc[:, 2:].values
    y_wdbc = (wdbc.iloc[:, 1] == 'M').astype(int).values
    datasets['WDBC (Breast Cancer)'] = (X_wdbc, y_wdbc)
    
    # Banknote
    banknote = pd.read_csv(os.path.join(directory, 'banknote.csv'), header=None)
    X_bank = banknote.iloc[:, :-1].values
    y_bank = banknote.iloc[:, -1].values
    datasets['Banknote Authentication'] = (X_bank, y_bank)
    
    # Ionosphere
    ionosphere = pd.read_csv(os.path.join(directory, 'ionosphere.csv'), header=None)
    X_iono = ionosphere.iloc[:, :-1].values
    y_iono = (ionosphere.iloc[:, -1] == 'g').astype(int).values
    datasets['Ionosphere'] = (X_iono, y_iono)
    
    return datasets

def grid_search_knn(X, y, k_values, weight_options):
    best_score = -1
    best_params = {}
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    for k in k_values:
        for weight in weight_options:
            fold_scores = []
            for train_idx, val_idx in skf.split(X, y):
                X_train, X_val = X[train_idx], X[val_idx]
                y_train, y_val = y[train_idx], y[val_idx]
                
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_val_scaled = scaler.transform(X_val)
                
                knn = KNNClassifier(k=k, weights=weight)
                knn.fit(X_train_scaled, y_train)
                y_pred = knn.predict(X_val_scaled)
                
                # Using Balanced Accuracy as the primary metric for grid search
                score = balanced_accuracy_score(y_val, y_pred)
                fold_scores.append(score)
            
            avg_score = np.mean(fold_scores)
            if avg_score > best_score:
                best_score = avg_score
                best_params = {'k': k, 'weights': weight}
                
    return best_params, best_score

def evaluate_final(X_train, y_train, X_test, y_test, params):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    knn = KNNClassifier(k=params['k'], weights=params['weights'])
    knn.fit(X_train_scaled, y_train)
    y_pred = knn.predict(X_test_scaled)
    
    return {
        'balanced_accuracy': balanced_accuracy_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'mcc': matthews_corrcoef(y_test, y_pred)
    }

def main():
    dataset_dir = '/home/ubuntu/datasets'
    datasets = load_datasets(dataset_dir)
    
    k_values = [1, 3, 5, 7, 9, 11]
    weight_options = ['uniform', 'distance', 'inverse_squared']
    
    results = []
    
    for name, (X, y) in datasets.items():
        print(f"\nBenchmarking dataset: {name}")
        unique, counts = np.unique(y, return_counts=True)
        imbalance_ratio = max(counts) / min(counts)
        print(f"Samples: {len(y)} | Imbalance Ratio: {imbalance_ratio:.2f}:1")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print("Running Grid Search...")
        best_params, best_cv_score = grid_search_knn(X_train, y_train, k_values, weight_options)
        print(f"Best Params: {best_params} (CV Balanced Acc: {best_cv_score:.4f})")
        
        print("Evaluating on Test Set...")
        test_metrics = evaluate_final(X_train, y_train, X_test, y_test, best_params)
        
        # Also evaluate baseline (k=5, uniform) for comparison
        baseline_params = {'k': 5, 'weights': 'uniform'}
        baseline_metrics = evaluate_final(X_train, y_train, X_test, y_test, baseline_params)
        
        results.append({
            'Dataset': name,
            'Imbalance': imbalance_ratio,
            'Best K': best_params['k'],
            'Best Weights': best_params['weights'],
            'Test Balanced Acc (Best)': test_metrics['balanced_accuracy'],
            'Test Balanced Acc (Base)': baseline_metrics['balanced_accuracy'],
            'Test F1 (Best)': test_metrics['f1'],
            'Test MCC (Best)': test_metrics['mcc']
        })
    
    results_df = pd.DataFrame(results)
    print("\nFinal Results Summary:")
    print(results_df.to_string(index=False))
    results_df.to_csv('/home/ubuntu/upload/enhanced_results.csv', index=False)

if __name__ == "__main__":
    main()
