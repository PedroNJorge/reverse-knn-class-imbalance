import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Your data as a dictionary
data = {
    'Dataset': [
        'dataset_1065_kc3.csv',
        'dataset_867_visualizing_livestock.csv',
        'dataset_463_backache.csv',
        'dataset_1000_hypothyroid.csv',
        'dataset_947_arsenic-male-bladder.csv',
        'dataset_980_optdigits.csv',
        'dataset_767_analcatdata_apnea1.csv',
        'dataset_1064_ar6.csv',
        'dataset_1049_pc4.csv',
        'dataset_1018_ipums_la_99-small.csv',
        'dataset_1045_kc1-top5.csv',
        'dataset_1004_synthetic_control.csv',
        'dataset_954_spectrometer.csv',
        'dataset_765_analcatdata_apnea2.csv',
        'dataset_450_analcatdata_lawsuit.csv',
        'dataset_1013_analcatdata_challenger.csv',
        'dataset_312_scene.csv',
        'dataset_1059_ar1.csv',
        'dataset_764_analcatdata_apnea3.csv',
        'dataset_950_arsenic-female-lung.csv',
        'dataset_984_analcatdata_draft.csv',
        'dataset_962_mfeat-morphological.csv',
        'dataset_968_analcatdata_birthday.csv',
        'dataset_311_oil_spill.csv'
    ],
    'Uniform_Balanced_ACC_Mean': [
        0.589240, 0.500000, 0.524194, 0.500000, 0.734696, 0.984822, 0.495733,
        0.604575, 0.693708, 0.552193, 0.558730, 1.000000, 0.850511, 0.511192,
        0.846088, 0.455538, 0.852135, 0.539032, 0.519390, 0.842130, 0.490299,
        0.992361, 0.646623, 0.670518
    ],
    'Uniform_Balanced_ACC_Std': [
        0.063158, 0.000000, 0.054672, 0.000000, 0.092938, 0.007848, 0.008623,
        0.132181, 0.040626, 0.010485, 0.157630, 0.000000, 0.064447, 0.026015,
        0.137788, 0.053113, 0.024445, 0.139513, 0.027341, 0.107512, 0.031972,
        0.008176, 0.057489, 0.093105
    ],
    'Uniform_MCC_Mean': [
        0.224090, 0.000000, 0.092193, 0.000000, 0.622759, 0.972671, -0.011829,
        0.248221, 0.398432, 0.201694, 0.102530, 1.000000, 0.717019, 0.030161,
        0.683880, -0.061040, 0.668647, 0.038514, 0.045262, 0.750814, -0.020781,
        0.990255, 0.321958, 0.396084
    ],
    'Uniform_MCC_Std': [
        0.138956, 0.000000, 0.175696, 0.000000, 0.125257, 0.012801, 0.025384,
        0.329198, 0.074517, 0.028083, 0.264589, 0.000000, 0.077387, 0.060672,
        0.188243, 0.065747, 0.049653, 0.172911, 0.057858, 0.158470, 0.063207,
        0.008942, 0.099193, 0.190576
    ],
    'Uniform_F1_Mean': [
        0.264279, 0.893617, 0.132381, 0.959879, 0.985609, 0.975402, 0.923091,
        0.305238, 0.467590, 0.965470, 0.958169, 1.000000, 0.739599, 0.907757,
        0.679791, 0.000000, 0.729769, 0.050000, 0.917678, 0.990704, 0.018182,
        0.991138, 0.399819, 0.402181
    ],
    'Uniform_F1_Std': [
        0.127996, 0.000000, 0.140904, 0.000271, 0.005819, 0.011526, 0.017822,
        0.300358, 0.067736, 0.001399, 0.018875, 0.000000, 0.072132, 0.022805,
        0.189783, 0.000000, 0.039932, 0.150000, 0.015513, 0.008738, 0.054545,
        0.008158, 0.085477, 0.190416
    ]
}

# Create DataFrame
df = pd.DataFrame(data)

# Save to CSV
df.to_csv('knn_benchmark_results.csv', index=False)
print("✓ Saved to 'knn_benchmark_results.csv'")

# Create visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

fig = plt.figure(figsize=(20, 16))

# 1. Bar plot of MCC scores (sorted)
ax1 = fig.add_subplot(3, 2, 1)
df_sorted_mcc = df.sort_values('Uniform_MCC_Mean', ascending=True)
colors_mcc = ['red' if x < 0 else 'orange' if x < 0.3 else 'green' for x in df_sorted_mcc['Uniform_MCC_Mean']]
bars1 = ax1.barh(range(len(df_sorted_mcc)), df_sorted_mcc['Uniform_MCC_Mean'], xerr=df_sorted_mcc['Uniform_MCC_Std'], 
                 capsize=3, color=colors_mcc, alpha=0.7, edgecolor='black')
ax1.set_yticks(range(len(df_sorted_mcc)))
ax1.set_yticklabels(df_sorted_mcc['Dataset'], fontsize=8)
ax1.set_xlabel('Matthews Correlation Coefficient (MCC)', fontsize=12)
ax1.set_title('MCC Scores by Dataset (with Std Dev)', fontsize=14, fontweight='bold')
ax1.axvline(x=0, color='black', linestyle='--', alpha=0.5)
ax1.axvline(x=0.3, color='orange', linestyle='--', alpha=0.5, label='Poor')
ax1.axvline(x=0.7, color='green', linestyle='--', alpha=0.5, label='Good')
ax1.set_xlim(-0.2, 1.05)
ax1.legend()

# 2. Bar plot of Balanced Accuracy
ax2 = fig.add_subplot(3, 2, 2)
df_sorted_ba = df.sort_values('Uniform_Balanced_ACC_Mean', ascending=True)
bars2 = ax2.barh(range(len(df_sorted_ba)), df_sorted_ba['Uniform_Balanced_ACC_Mean'], 
                 xerr=df_sorted_ba['Uniform_Balanced_ACC_Std'], capsize=3, 
                 color='steelblue', alpha=0.7, edgecolor='black')
ax2.set_yticks(range(len(df_sorted_ba)))
ax2.set_yticklabels(df_sorted_ba['Dataset'], fontsize=8)
ax2.set_xlabel('Balanced Accuracy', fontsize=12)
ax2.set_title('Balanced Accuracy by Dataset', fontsize=14, fontweight='bold')
ax2.axvline(x=0.5, color='red', linestyle='--', alpha=0.5, label='Random (0.5)')
ax2.axvline(x=0.8, color='green', linestyle='--', alpha=0.5, label='Good')
ax2.set_xlim(0.4, 1.05)
ax2.legend()

# 3. Scatter plot: MCC vs Balanced Accuracy
ax3 = fig.add_subplot(3, 2, 3)
scatter = ax3.scatter(df['Uniform_Balanced_ACC_Mean'], df['Uniform_MCC_Mean'], 
                      s=df['Uniform_F1_Mean']*500, alpha=0.6, c=df['Uniform_MCC_Mean'], 
                      cmap='RdYlGn', edgecolors='black', linewidth=1)
ax3.set_xlabel('Balanced Accuracy', fontsize=12)
ax3.set_ylabel('MCC', fontsize=12)
ax3.set_title('MCC vs Balanced Accuracy (size = F1 score)', fontsize=14, fontweight='bold')
ax3.axhline(y=0, color='red', linestyle='--', alpha=0.5)
ax3.axvline(x=0.5, color='red', linestyle='--', alpha=0.5)
ax3.grid(True, alpha=0.3)
plt.colorbar(scatter, ax=ax3, label='MCC Value')

# 4. Distribution of metrics
ax4 = fig.add_subplot(3, 2, 4)
metrics = ['Uniform_Balanced_ACC_Mean', 'Uniform_MCC_Mean', 'Uniform_F1_Mean']
colors_hist = ['steelblue', 'darkorange', 'forestgreen']
for i, metric in enumerate(metrics):
    ax4.hist(df[metric], bins=15, alpha=0.5, label=metric.replace('Uniform_', '').replace('_Mean', ''), 
             color=colors_hist[i], edgecolor='black')
ax4.set_xlabel('Score', fontsize=12)
ax4.set_ylabel('Frequency', fontsize=12)
ax4.set_title('Distribution of Performance Metrics', fontsize=14, fontweight='bold')
ax4.legend()
ax4.grid(True, alpha=0.3)

# 5. Top 5 and Bottom 5 by MCC
ax5 = fig.add_subplot(3, 2, 5)
top5 = df.nlargest(5, 'Uniform_MCC_Mean')[['Dataset', 'Uniform_MCC_Mean', 'Uniform_F1_Mean']]
bottom5 = df.nsmallest(5, 'Uniform_MCC_Mean')[['Dataset', 'Uniform_MCC_Mean', 'Uniform_F1_Mean']]
comparison = pd.concat([top5, bottom5])
colors_comp = ['green']*5 + ['red']*5
bars5 = ax5.barh(range(len(comparison)), comparison['Uniform_MCC_Mean'], color=colors_comp, alpha=0.7, edgecolor='black')
ax5.set_yticks(range(len(comparison)))
ax5.set_yticklabels([f"{d[:40]}..." if len(d) > 40 else d for d in comparison['Dataset']], fontsize=8)
ax5.set_xlabel('MCC Score', fontsize=12)
ax5.set_title('Top 5 and Bottom 5 Datasets by MCC', fontsize=14, fontweight='bold')
ax5.axvline(x=0, color='black', linestyle='--', alpha=0.5)

# Add F1 annotations
for i, (idx, row) in enumerate(comparison.iterrows()):
    ax5.text(row['Uniform_MCC_Mean'] + 0.02, i, f"F1={row['Uniform_F1_Mean']:.2f}", 
             va='center', fontsize=7)

# 6. Performance summary as text
ax6 = fig.add_subplot(3, 2, 6)
ax6.axis('off')
summary_text = f"""
PERFORMANCE SUMMARY
{'='*50}

Total Datasets: {len(df)}

MCC Performance:
  • Excellent (MCC > 0.7): {(df['Uniform_MCC_Mean'] > 0.7).sum()} datasets
  • Good (0.3 < MCC ≤ 0.7): {((df['Uniform_MCC_Mean'] > 0.3) & (df['Uniform_MCC_Mean'] <= 0.7)).sum()} datasets
  • Poor (0 < MCC ≤ 0.3): {((df['Uniform_MCC_Mean'] > 0) & (df['Uniform_MCC_Mean'] <= 0.3)).sum()} datasets
  • Bad (MCC ≤ 0): {(df['Uniform_MCC_Mean'] <= 0).sum()} datasets

Balanced Accuracy:
  • Good (BA > 0.8): {(df['Uniform_Balanced_ACC_Mean'] > 0.8).sum()} datasets
  • Medium (0.6 < BA ≤ 0.8): {((df['Uniform_Balanced_ACC_Mean'] > 0.6) & (df['Uniform_Balanced_ACC_Mean'] <= 0.8)).sum()} datasets
  • Poor (BA ≤ 0.6): {(df['Uniform_Balanced_ACC_Mean'] <= 0.6).sum()} datasets

Best Performing Datasets (Top 3 by MCC):
{df.nlargest(3, 'Uniform_MCC_Mean')[['Dataset', 'Uniform_MCC_Mean', 'Uniform_F1_Mean']].to_string(index=False, header=False)}

Worst Performing Datasets (Bottom 3 by MCC):
{df.nsmallest(3, 'Uniform_MCC_Mean')[['Dataset', 'Uniform_MCC_Mean', 'Uniform_F1_Mean']].to_string(index=False, header=False)}
"""
ax6.text(0.1, 0.95, summary_text, transform=ax6.transAxes, fontsize=9, verticalalignment='top',
         fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.suptitle('kNN Classifier Benchmark Results on Imbalanced Datasets', fontsize=18, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('knn_benchmark_visualization.png', dpi=300, bbox_inches='tight')
plt.show()

# Create additional detailed CSV with rankings
df_ranked = df.copy()
df_ranked['MCC_Rank'] = df_ranked['Uniform_MCC_Mean'].rank(ascending=False)
df_ranked['BA_Rank'] = df_ranked['Uniform_Balanced_ACC_Mean'].rank(ascending=False)
df_ranked['F1_Rank'] = df_ranked['Uniform_F1_Mean'].rank(ascending=False)
df_ranked['Overall_Rank'] = (df_ranked['MCC_Rank'] + df_ranked['BA_Rank'] + df_ranked['F1_Rank']) / 3

df_ranked = df_ranked.sort_values('Overall_Rank')
df_ranked.to_csv('knn_benchmark_rankings.csv', index=False)
print("✓ Saved rankings to 'knn_benchmark_rankings.csv'")

# Create heatmap of correlations
plt.figure(figsize=(8, 6))
correlation_matrix = df[['Uniform_Balanced_ACC_Mean', 'Uniform_MCC_Mean', 'Uniform_F1_Mean']].corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, fmt='.3f', square=True)
plt.title('Correlation Between Performance Metrics', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('knn_benchmark_correlation.png', dpi=300, bbox_inches='tight')
plt.show()

# Create boxplot comparison
fig, ax = plt.subplots(figsize=(10, 6))
df_melted = df.melt(id_vars=['Dataset'], value_vars=['Uniform_Balanced_ACC_Mean', 'Uniform_MCC_Mean', 'Uniform_F1_Mean'],
                    var_name='Metric', value_name='Score')
df_melted['Metric'] = df_melted['Metric'].str.replace('Uniform_', '').str.replace('_Mean', '')
boxplot = sns.boxplot(data=df_melted, x='Metric', y='Score', palette='Set2')
ax.set_title('Distribution of Performance Metrics Across All Datasets', fontsize=14, fontweight='bold')
ax.set_ylabel('Score', fontsize=12)
ax.set_xlabel('Metric', fontsize=12)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('knn_benchmark_boxplot.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n✓ All visualizations saved successfully!")
print("  - knn_benchmark_results.csv (raw data)")
print("  - knn_benchmark_rankings.csv (ranked data)")
print("  - knn_benchmark_visualization.png (main dashboard)")
print("  - knn_benchmark_correlation.png (correlation heatmap)")
print("  - knn_benchmark_boxplot.png (distribution boxplot)")
