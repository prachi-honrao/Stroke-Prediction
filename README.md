# Stroke Prediction: Machine Learning Project

## 1. Project Overview

This project uses Machine Learning to predict whether a patient is likely to have experienced a stroke based on health and lifestyle information.

It is a supervised binary classification problem developed using Python and Scikit-learn. The project covers data exploration, preprocessing, pipeline creation, model training, and evaluation.

## 2. Problem Statement

Stroke is a serious health condition, and identifying patterns associated with stroke cases can help us understand potential risk factors.

The objective of this project is to build a classification model that predicts the `stroke` outcome using patient information.

- **Type:** Supervised Learning
- **Problem:** Binary Classification
- **Target Variable:** `stroke`
- **Target Values:** 0 = No Stroke, 1 = Stroke

## 3. Dataset

The project uses the Stroke Prediction Dataset from Kaggle.

**Dataset:** [Stroke Prediction Dataset – Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)

- Total records: 5,110
- Total columns: 12
- Target column: `stroke`
- Missing values: 201 in the `bmi` column

The dataset contains patient information such as age, gender, hypertension, heart disease, work type, average glucose level, BMI, and smoking status.

**Note:** Download `healthcare-dataset-stroke-data.csv` from Kaggle and place it in the same folder as the notebook before running the project.

## 4. Algorithms Considered

Three algorithms were considered for this classification problem:

- **Logistic Regression:** Predicts the probability of a patient belonging to a particular class.
- **Decision Tree:** Uses decision rules to classify patients based on their features.
- **Random Forest:** Combines many decision trees to give more stable predictions than a single tree.

**Selected Algorithm: Logistic Regression**

Logistic Regression was selected as a beginner-friendly baseline for binary classification. I also used `class_weight='balanced'` to give more importance to the minority stroke class.

## 5. Project Workflow

### Part 1: Understanding AI, ML, and DL
- Explored the concepts of Artificial Intelligence, Machine Learning, and Deep Learning.
- Understood their relationship and real-world applications.

### Part 2: Problem Selection
- Selected the Stroke Prediction Dataset.
- Identified the target variable and classification problem.
- Defined the objective of the project.

### Part 3: Exploratory Data Analysis (EDA)
- Checked dataset shape, data types, and missing values.
- Examined the target distribution.
- Created histograms, count plots, scatter plots, box plots, and a correlation heatmap.
- Identified missing BMI values and class imbalance.
- Examined numerical outliers and retained genuine observations.

### Part 4: Train-Test Split
- Separated features (`X`) and target (`y`).
- Dropped the `id` column.
- Split the data into 80% training and 20% testing sets.
- Used stratified sampling with `random_state=42`.

### Part 5: Data Preprocessing
- Used `SimpleImputer` with median strategy for numerical missing values.
- Applied `StandardScaler` to numerical features.
- Used most-frequent imputation for categorical features.
- Applied `OneHotEncoder` to categorical columns.
- Kept binary columns as they were.

### Part 6: Building the ML Pipeline
- Combined preprocessing steps using `ColumnTransformer`.
- Created a complete Scikit-learn `Pipeline`.
- Added Logistic Regression with balanced class weights.
- Fitted the pipeline on training data and evaluated it on testing data.

### Part 7: Model Evaluation
Evaluated the model using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## 6. Model Results

The following results were obtained on the test dataset:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 0.746 |
| Precision | 0.138 |
| Recall | 0.800 |
| F1-score | 0.235 |

**Confusion Matrix Interpretation:**

- True stroke cases correctly identified: 40
- Real stroke cases missed: 10
- False stroke predictions: 250

The model identifies 80% of actual stroke cases, but its low precision indicates that it also produces many false alarms.

Therefore, it is a useful first ML baseline for learning purposes, not a reliable medical diagnostic tool.

## 7. Key Insights and Learnings

This project addressed the problem of predicting stroke outcomes using patient health and lifestyle information. I explored a real-world healthcare dataset and developed a complete Machine Learning pipeline using Logistic Regression.

One interesting insight from the data was the strong relationship between age and stroke occurrence. Stroke cases appeared more frequently among older patients. I also observed that the dataset was highly imbalanced, with approximately 95% of patients belonging to the No Stroke category and only about 5% belonging to the Stroke category. Another observation was that around 30% of smoking-status values were recorded as Unknown, so I retained Unknown as a separate category rather than guessing the missing information.

The most surprising thing I learned was how easily data leakage can happen during preprocessing. Even operations such as filling missing values and scaling numerical features can introduce leakage if they are performed before splitting the data. I learned to split the data first and place preprocessing steps inside a Scikit-learn pipeline.

The final Logistic Regression model achieved 80% recall but only 13.8% precision. This helped me understand why accuracy alone is not sufficient for an imbalanced classification problem.

Overall, this project strengthened my understanding of EDA, feature preprocessing, classification algorithms, pipelines, data leakage, and model evaluation.

## 8. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## 9. Dataset Source

[Stroke Prediction Dataset – Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)

The dataset is not uploaded to this repository. Download it from Kaggle and place the CSV file next to the notebook to run the project.

## 10. Project Structure

```text
Stroke-Prediction/
│
├── Stroke Prediction.ipynb
└── README.md
```
