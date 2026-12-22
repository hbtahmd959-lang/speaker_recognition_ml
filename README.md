# Speaker Recognition (KNN, SVM & K-Means)

A baseline machine learning project for **Speaker Recognition** using audio feature extraction (such as **MFCC**) and comparing three classical algorithms:

- **K-Nearest Neighbors (KNN):** Supervised classification that compares MFCC features of a new recording against training samples using distance metrics and majority voting.
- **Support Vector Machine (SVM):** Supervised classification that finds an optimal decision boundary (e.g., Linear or RBF kernel) to separate speakers.
- **K-Means Clustering:** Unsupervised clustering that groups audio feature vectors into `K` clusters without speaker labels during training, allowing comparison against actual speaker labels for evaluation.

---

## Project Structure

```text
.
├── data/               # Audio recordings / datasets (keep large or private data out of Git)
├── notebooks/          # Experiments, EDA, MFCC visualizations
├── src/                # Preprocessing, MFCC extraction, training & evaluation scripts
├── requirements.txt
└── README.md