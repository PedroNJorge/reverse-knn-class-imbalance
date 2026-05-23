# KNN on Class Imbalance
ML1 - 2nd Semester of 2nd Year of BSc In AI & DS

A machine learning research project focused on analyzing the impact of class imbalance on the performance of the k-Nearest Neighbors (kNN) algorithm across multiple datasets and proposing alteration to the said algorithm: **Reverse KNN**.
The project includes dataset preprocessing, experimentation, result comparison, and statistical analysis using a large collection of benchmark datasets.

## Objectives
* Study the effects of class imbalance on kNN classification
* Propose and implement a variation of KNN: Reverse KNN
* Compare the performance of both algorithms

## Reverse KNN
Class imbalance is a common issue in machine learning where some classes contain significantly fewer samples than others. This project investigates how imbalance affects the behavior and predictive performance of the kNN classifier. Our proposed solution is **Reverse KNN (RKNN)**:

Standard KNN asks *what are the k closest training points to x.*  
Reverse KNN asks *which training points p would include x among their k nearest neighbors.*

A training point `p` is a **reverse neighbor** of test point `x` if `x` is close enough to `p` that it would displace one of `p`'s current k nearest training neighbors. In a short way:

> p is a reverse neighbor of x ⟺  dist(p, x) ≤ dist(p, p's k-th nearest training neighbor)

For example: 

knn_graph = {
        0: [1, 2],
        1: [0, 2],
        2: [1, 3],
        3: [0, 2]
}

rknn_graph[0] = [1, 3]

**Why can it improve performance on imbalanced data?"**
Standard KNN is fundamentally biased toward majority density. Reverse KNN requires closeness in a sense, which can reduce the majority voting swamping.
So, RKNN tends to give higher relative weight to minority points, because they are more likely to be reverse neighbors of each other.
(We include mathematical and theorical proofs in this repository. This section works as a intuitive way of understanding the algorithm)

## Results
Experimental outputs are stored in:

```text
knn_results.csv
knn_reverse_results.csv
```
These files contain comparative metrics generated during experimentation.

For each algorithm we measured the balanced accyracy, MCC and F1-Score.
When comparing the performance of both algorithms (RKNN-KNN, for each metric), we performed the following statistical tests:
- Shapiro-Wilk test to verify normality:
- If data is normally distributed:
  - Perform paired t-test
  - Else, perform Wilcoxon signed-rank-test
- Apply Bonferroni correction to all values
- Compute Cohen's d to study the magintude and the direction of the differences

## Project Structure
```text
AC1-Project/
├── class_imbalance/                 # Original datasets
├── class_imbalance_processed/       # Preprocessed datasets
├── knn_class_imbalance.ipynb        # Main experimental notebook
├── knn_results.csv                  # Experimental results
├── knn_reverse_results.csv          # Reverse evaluation results
├── KNN - Class Imbalance.pdf        # Project report / research document
├── kNN_Bias.pdf                     # Supporting paper on kNN bias
```

* **Raw datasets** (`class_imbalance/`)
* **Processed datasets** (`class_imbalance_processed/`)

## Technologies Used
* Python
* Jupyter Notebook
* pandas
* NumPy
* scikit-learn
* Matplotlib
* CSV-based datasets

## Running the Project
Run the notebook cells sequentially to:

* Load datasets
* Preprocess data
* Train kNN models
* Evaluate performance
* Generate experimental results

We recommend running them in the following order: `knn.ipnyb` > `knn_reverse.ipynb` > `results.ipynb`

## Other Documents

### `KNN - Class Imbalance.pdf`
Contains the main project report, methodology, experimental setup, and conclusions.

### `kNN_Bias.pdf`
Supporting material discussing classifier bias and the behavior of kNN under class imbalance.


This project builds upon:

* scikit-learn
* Open benchmark datasets
* Research on class imbalance and nearest-neighbor classification
