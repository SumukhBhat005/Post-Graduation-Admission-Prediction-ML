<div align="center">

# 🎓 MBA Admission Prediction using Machine Learning

### *A Comparative Study of Supervised & Unsupervised Learning Models for Graduate Admissions*

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Classifier-006600?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![Pandas](https://img.shields.io/badge/Pandas-Data_Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

---

*Built an end-to-end machine learning pipeline to predict MBA admission outcomes (Admit vs. Waitlist) using 6,194 applicant records. Achieved **96.92% accuracy** with a Random Forest classifier after rigorous preprocessing, feature engineering, and class balancing.*

[Explore the Notebook »](MBA_ADMISSION_PREDICTION.ipynb)

</div>

---

## 📋 Table of Contents

- [Problem Statement](#-problem-statement)
- [Dataset Overview](#-dataset-overview)
- [Methodology](#-methodology)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Feature Engineering](#-feature-engineering)
- [Model Benchmarking](#-model-benchmarking--results)
- [Unsupervised Clustering](#-unsupervised-learning--k-means-clustering)
- [Interactive Prediction](#-interactive-prediction-system)
- [Tech Stack](#%EF%B8%8F-tech-stack)
- [Getting Started](#-getting-started)
- [Project Structure](#-project-structure)
- [Key Takeaways](#-key-takeaways)
- [License](#-license)

---

## 🎯 Problem Statement

MBA admissions are highly competitive, with acceptance rates at top business schools hovering around **20–30%**. Admissions committees evaluate a complex interplay of academic performance, standardized test scores, professional experience, and demographic factors. This project aims to:

1. **Identify the key drivers** behind MBA admission decisions through data-driven analysis.
2. **Build and benchmark multiple ML models** to predict whether an applicant will be *Admitted* or *Waitlisted*.
3. **Engineer meaningful features** that capture non-obvious relationships between applicant attributes.
4. **Handle real-world data challenges** — including missing values, class imbalance, and outliers.

---

## 📊 Dataset Overview

| Property | Details |
|:---|:---|
| **Source** | MBA Admissions Dataset |
| **Total Records** | 6,194 applicants |
| **Labeled Records** | 1,000 (used for supervised learning) |
| **Features** | 10 columns |
| **Target Variable** | `admission` — Admit / Waitlist |

### Feature Dictionary

| Feature | Type | Description |
|:---|:---:|:---|
| `application_id` | Integer | Unique applicant identifier |
| `gender` | Categorical | Male / Female |
| `international` | Boolean | International student status |
| `gpa` | Continuous | Undergraduate GPA (2.65 – 3.77) |
| `major` | Categorical | Undergraduate major field |
| `race` | Categorical | Ethnicity (contains ~30% missing values) |
| `gmat` | Continuous | GMAT score (570 – 780) |
| `work_exp` | Continuous | Years of work experience (1 – 9) |
| `work_industry` | Categorical | Industry of professional experience |
| `admission` | Binary Target | Admit (1) / Waitlist (0) |

---

## 🔬 Methodology

The project follows a structured, industry-standard ML pipeline:

```
┌──────────────┐    ┌──────────────┐    ┌──────────────────┐    ┌──────────────┐
│   Data       │───▶│  Exploratory │───▶│   Feature        │───▶│   Model      │
│   Ingestion  │    │  Data        │    │   Engineering    │    │   Training & │
│   & Cleaning │    │  Analysis    │    │   & Encoding     │    │   Evaluation │
└──────────────┘    └──────────────┘    └──────────────────┘    └──────────────┘
       │                   │                     │                     │
  • Handle nulls     • Distribution       • GPA×GMAT Score      • 5 Supervised
  • Filter labeled     plots              • Exp/GPA Ratio         Models
    records          • Correlation        • Label Encoding      • K-Means
  • Type casting       analysis           • Standard Scaling      Clustering
                     • Box plots                                • Confusion
                                                                  Matrices
```

### Pipeline Stages:

1. **Data Cleaning** — Filtered 1,000 labeled records; imputed missing `race` values with `'Not Reported'`.
2. **EDA** — Visualized feature distributions, class separability, and correlation structures.
3. **Feature Engineering** — Created composite features (`gpa_gmat_score`, `experience_per_gpa`) to capture cross-variable interactions.
4. **Class Balancing** — Applied **oversampling** on the minority class to prevent model bias.
5. **Outlier Removal** — Used **Z-score filtering** (threshold = 3σ) on continuous features.
6. **Standardization** — Applied `StandardScaler` for distance-based and gradient-based models.
7. **Model Training** — Benchmarked 5 supervised classifiers + K-Means clustering.
8. **Evaluation** — Compared Accuracy, F1-Score, and Precision across all models.

---

## 📈 Exploratory Data Analysis

Key insights uncovered during analysis:

- **GPA & GMAT** are the strongest predictors — admitted students show noticeably higher scores in both.
- **Work Experience** of 4–6 years correlates with higher admission rates.
- **Class Imbalance** — The raw dataset has significantly more `Admit` labels than `Waitlist`, necessitating resampling.
- **Gender & International Status** show marginal but measurable effects on outcomes.

*Visualizations include histograms, box plots, scatter plots, count plots, and a correlation heatmap — all generated in the notebook.*

---

## ⚙️ Feature Engineering

Two engineered features were created to improve model discriminability:

| Feature | Formula | Rationale |
|:---|:---|:---|
| `gpa_gmat_score` | `(GPA × GMAT) / 100` | Captures the combined academic strength in a single metric |
| `experience_per_gpa` | `Work_Exp / GPA` | Measures professional experience normalized by academic performance |

These features improved model performance by providing the classifiers with richer, non-linear feature interactions.

---

## 🏆 Model Benchmarking & Results

Five supervised learning algorithms were trained and evaluated on a held-out test set:

| # | Model | Accuracy | F1-Score | Precision |
|:---:|:---|:---:|:---:|:---:|
| 1 | **🥇 Random Forest** | **96.92%** | **0.967** | **1.000** |
| 2 | 🥈 XGBoost | 94.68% | 0.942 | 1.000 |
| 3 | 🥉 K-Nearest Neighbors | 81.51% | 0.776 | 0.950 |
| 4 | AdaBoost | 63.59% | 0.631 | 0.624 |
| 5 | Logistic Regression | 63.03% | 0.619 | 0.622 |

### Key Observations

- **Random Forest** achieved the best performance across all metrics, with **perfect precision** (zero false positives for admissions).
- **XGBoost** closely followed, validating that ensemble tree-based methods excel on structured tabular data.
- **KNN** performed reasonably well after feature scaling, though sensitivity to the choice of `k` was observed.
- **Logistic Regression** and **AdaBoost** underperformed, suggesting the decision boundary is non-linear.

---

## 🔍 Unsupervised Learning — K-Means Clustering

Beyond supervised classification, **K-Means Clustering** was applied to discover natural groupings in the applicant pool:

- **Elbow Method** was used to determine the optimal number of clusters (`k=3`).
- Clusters were labeled based on their average admission rate:
  - 🟢 `Strong Admit` — High GPA, High GMAT, Moderate Experience
  - 🟡 `Borderline` — Average across metrics
  - 🔴 `Likely Waitlist` — Lower academic scores

This unsupervised analysis validates the supervised model's findings and provides interpretable applicant segmentation.

---

## 🖥️ Interactive Prediction System

The notebook includes an **interactive CLI-based prediction tool** that allows users to input applicant details and receive real-time predictions:

```
Enter Applicant Details:
  Gender (Male/Female): Female
  International Student? (True/False): False
  GPA: 3.5
  Major: Business
  Race: White
  GMAT Score: 720
  Work Experience (years): 5
  Work Industry: Consulting

🎉 Prediction: Admitted
```

The system uses the best-performing Random Forest model trained on the full cleaned dataset.

---

## 🛠️ Tech Stack

| Category | Technologies |
|:---|:---|
| **Language** | Python 3.10+ |
| **Data Manipulation** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Machine Learning** | scikit-learn, XGBoost |
| **Statistical Analysis** | SciPy (Z-score outlier detection) |
| **Environment** | Jupyter Notebook |

---

## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3.8+ installed.

### Installation

```bash
# Clone the repository
git clone https://github.com/SumukhBhat005/MBA-Admission-Prediction-ML.git
cd MBA-Admission-Prediction-ML

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn xgboost scipy jupyter

# Launch the notebook
jupyter notebook MBA_ADMISSION_PREDICTION.ipynb
```

---

## 📁 Project Structure

```
MBA-Admission-Prediction-ML/
│
├── MBA_ADMISSION_PREDICTION.ipynb   # Complete ML pipeline notebook
├── MBA.csv                          # Dataset (6,194 applicant records)
├── README.md                        # Project documentation (this file)
└── .gitignore                       # Git ignore rules
```

---

## 💡 Key Takeaways

- **Ensemble methods dominate** — Random Forest and XGBoost significantly outperform linear and instance-based models on this task.
- **Feature engineering matters** — Composite features like `gpa_gmat_score` boosted model accuracy by capturing cross-feature interactions.
- **Class imbalance must be addressed** — Without oversampling, models were biased toward predicting "Admit" for all applicants.
- **Data cleaning is critical** — Z-score based outlier removal improved generalization.
- **Unsupervised learning complements supervised models** — K-Means clustering provided interpretable applicant segmentation that validated classification results.

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).

---

<div align="center">

**Built with ❤️ by [Sumukh Bhat](https://github.com/SumukhBhat005)**

*If you found this useful, consider giving it a ⭐!*

</div>
