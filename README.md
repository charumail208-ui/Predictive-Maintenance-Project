# Predictive Maintenance and Equipment Failure Prediction

## Project Overview

Predictive Maintenance and Equipment Failure Prediction is a machine learning-based web application developed to estimate the probability of industrial equipment failure using machine sensor readings.

Unexpected machine failures can cause production delays, financial losses, and increased maintenance costs. This project aims to address this problem by analyzing historical machine data and predicting potential equipment failure risks.

The application provides an interactive dashboard where users can explore the dataset, compare machine learning models, and enter sensor readings to estimate failure probability.

## Objectives

- Analyze industrial machine sensor data.
- Preprocess and prepare data for machine learning.
- Train and compare multiple classification algorithms.
- Predict the probability of equipment failure.
- Display failure risk through an interactive web application.

## Technologies Used

- **Python** – Programming language
- **Streamlit** – Web application development
- **Pandas** – Data manipulation and analysis
- **NumPy** – Numerical operations
- **Scikit-learn** – Machine learning algorithms
- **Imbalanced-learn** – Handling imbalanced datasets
- **Plotly** – Interactive data visualization

## Dataset

This project uses the **AI4I 2020 Predictive Maintenance Dataset**.

The dataset contains industrial machine information and sensor readings, including:

- Product Type
- Air Temperature [K]
- Process Temperature [K]
- Rotational Speed [rpm]
- Torque [Nm]
- Tool Wear [min]
- Machine Failure status

The dataset is used to train and evaluate machine learning models for equipment failure prediction.

## Machine Learning Algorithms

Three classification algorithms are implemented:

### 1. Logistic Regression
A classification algorithm used to estimate the probability of machine failure.

### 2. Random Forest
An ensemble learning algorithm that combines multiple decision trees to improve prediction performance.

### 3. Gradient Boosting
An ensemble algorithm that builds models sequentially, with each model learning from the errors of previous models.

## Project Features

### 1. Overview
- Displays dataset information.
- Shows total records and failure distribution.
- Provides a preview of machine sensor readings.

### 2. Model Comparison
- Compares Logistic Regression, Random Forest, and Gradient Boosting.
- Displays Accuracy, Precision, Recall, F1-score, and ROC-AUC.
- Provides confusion matrices and performance visualizations.

### 3. Predict Failure
- Allows users to enter machine sensor readings.
- Estimates the probability of equipment failure.
- Displays the predicted risk category.

### 4. About Project
- Provides information about the dataset.
- Explains the machine learning methods and project objectives.

## Project Structure

```text
Predictive-Maintenance-Project/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
│
├── data/
│   └── ai4i2020.csv
│
├── Final_Project_Report.docx
└── Final_Project_Report.pdf
```

## Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/charumail208-ui/Predictive-Maintenance-Project.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Predictive-Maintenance-Project
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your web browser.

## Model Evaluation

The models are evaluated using the following metrics:

| Metric | Description |
|---|---|
| Accuracy | Measures the overall correctness of predictions. |
| Precision | Measures how many predicted failures are actual failures. |
| Recall | Measures how many actual failures are correctly identified. |
| F1-score | Balances precision and recall. |
| ROC-AUC | Measures the model's ability to distinguish between failure and non-failure cases. |

## Limitations

- The system uses historical dataset information rather than live industrial sensor readings.
- Predictions depend on the quality and characteristics of the training data.
- Model predictions are estimates and are not guaranteed failure warnings.
- Further validation using real industrial equipment data is required.

## Future Enhancements

- Integration with IoT sensors for real-time machine monitoring.
- Real-time failure alerts and notifications.
- Improved prediction performance using additional industrial datasets.
- Maintenance recommendations based on predicted failure risks.
- Deployment