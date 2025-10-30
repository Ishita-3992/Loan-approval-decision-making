
# LendingClub Loan Data Analysis & Modeling

This repository contains two main Jupyter notebooks — one for **Exploratory Data Analysis (EDA)** and another for **Machine Learning (Modeling)** using TensorFlow and traditional ML methods. The README below explains the **entire workflow**, step-by-step, from raw data to model evaluation.

---

## 📘 Project Overview

The project focuses on analyzing LendingClub loan data to understand key patterns and build predictive models for **loan default risk**. The pipeline includes:

* Data loading & cleaning
* Exploratory Data Analysis (EDA)
* Feature engineering & encoding
* Handling missing values & outliers
* Data preparation for ML models
* Model training (TensorFlow, XGBoost, etc.)
* Model evaluation & interpretation

---

## 🧰 Environment Setup

### 1. Prerequisites

* Python 3.9 or above
* Git, pip (or conda)
* Jupyter Lab / Notebook
* 8GB+ RAM recommended (16GB for full dataset)

### 2. Clone repository

```bash
git clone <your-repo-url>
cd <repo-folder>
```

### 3. Create virtual environment

```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Launch Jupyter

```bash
jupyter lab
```

Open notebooks in `/notebooks` folder.

---

## 📊 Step-by-Step Pipeline

### 🔹 1. Data Loading & Initial Exploration

* Import libraries: `pandas`, `numpy`, `matplotlib`, `seaborn`
* Read CSV data from `data/` folder using `pd.read_csv()`
* Identify **date columns** and parse them properly using `parse_dates`.
* Inspect structure: `df.shape`, `df.info()`, `df.describe()`
* Check null values using `df.isnull().sum()`

### 🔹 2. Data Cleaning

* Remove columns with more than **80% null values** (configurable threshold)
* Correct data types (numerical, categorical, datetime)
* Handle inconsistent categorical values (e.g., `emp_length`, `term`)
* Drop irrelevant columns (IDs, URLs, etc.)

### 🔹 3. Exploratory Data Analysis (EDA)

* **Numerical Analysis:** Distribution plots using `sns.histplot`, `sns.boxplot`
* **Categorical Analysis:** Countplots for loan grade, purpose, and state
* **Correlations:** Heatmap of numeric variables (`sns.heatmap(df.corr())`)
* **Target Variable Analysis:** `loan_status` distribution, imbalance detection
* **Feature Relationships:** Scatter and violin plots between `int_rate`, `dti`, and loan outcome

### 🔹 4. Feature Engineering

* Handle missing values via:

  * Imputation (mean/median for numeric)
  * Mode or placeholder for categorical
* Encode categorical features using:

  * Label Encoding or One-Hot Encoding (via `pd.get_dummies()` or `sklearn.preprocessing`)
* Normalize or scale numerical data using `StandardScaler` or `MinMaxScaler`
* Derived features such as:

  * `loan_to_income = loan_amnt / annual_inc`
  * Extract month/year from issue date

### 🔹 5. Splitting Data

* Define **feature matrix (X)** and **target variable (y)**
* Perform **train-test split** (e.g., 80%-20%) using `train_test_split()`

```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

### 🔹 6. Model Training

#### a. Traditional ML Models

* Logistic Regression
* Random Forest
* XGBoost / LightGBM

Evaluate models using metrics:

* Accuracy
* Precision / Recall / F1-score
* ROC-AUC

#### b. TensorFlow / Deep Learning Model

* Create a Sequential model in TensorFlow/Keras:

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history = model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.2)
```

#### c. Save the trained model

```python
model.save('outputs/lendingclub_model.h5')
```

---

### 🔹 7. Model Evaluation

* Generate predictions: `y_pred = model.predict(X_test)`
* Evaluate classification metrics using `classification_report()`
* Plot confusion matrix & ROC curve

```python
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
print(classification_report(y_test, (y_pred>0.5)))
```

### 🔹 8. Model Optimization

* Hyperparameter tuning using `GridSearchCV` (for ML models)
* For deep learning:

  * Tune layers, neurons, learning rate
  * Use callbacks like `EarlyStopping` and `ReduceLROnPlateau`

---

## 💾 Outputs

All trained models, plots, and processed data should be saved in:

```
outputs/
├── figures/
├── processed_data/
├── models/
│   └── lendingclub_model.h5
└── reports/
```

---

## 🧠 Key Insights

* High correlation found between `loan_amnt`, `installment`, and `funded_amnt`
* Income-to-loan ratio and credit history strongly influence loan status
* Class imbalance requires special treatment (e.g., SMOTE, class weights)

---

## ⚙️ Reproducibility

To reproduce the full pipeline:

1. Place raw data in `data/`
2. Run the EDA notebook first → `Loan Data - EDA.ipynb`
3. Then run the modeling notebook → `TF_ML_LendingClub_Loan_Data_Modeling.ipynb`
4. Outputs will be saved in `outputs/`



