# Employee Attrition Prediction Using Machine Learning

**Internship Project – Week 2**

A machine learning project that analyzes employee data, identifies factors associated with employee attrition, and develops predictive models to help organizations understand and address employee turnover.

## Project Overview

Employee attrition refers to employees leaving an organization, either voluntarily or involuntarily. High attrition can affect workforce stability, productivity, and recruitment costs.

The objective of this project is to analyze employee-related factors and predict whether an employee is likely to leave the organization. Using exploratory data analysis and supervised machine learning, the project identifies important attrition patterns and evaluates multiple classification models.

## Dataset

- **Dataset:** IBM HR Analytics Employee Attrition
- **Source:** [Kaggle – IBM HR Analytics Employee Attrition Dataset](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
- **Total Records:** 1,470 employees
- **Initial Features:** 35 columns
- **Target Variable:** `Attrition`

The dataset includes employee information related to:

- Demographics and marital status
- Department and job role
- Monthly income and compensation
- Business travel and overtime
- Job satisfaction and work-life balance
- Years of experience and tenure

The target variable indicates whether an employee stayed (`No`) or left (`Yes`) the organization.

## Project Workflow

### 1. Data Loading and Exploration

- Loaded and examined the IBM HR Analytics dataset using Pandas.
- Inspected dataset dimensions, data types, and feature distributions.
- Checked for missing values and examined the target variable distribution.
- Identified class imbalance in the dataset.

**Initial class distribution:**

| Employee Status | Count | Percentage |
|---|---:|---:|
| Stayed | 1,233 | 83.88% |
| Left | 237 | 16.12% |
| **Total** | **1,470** | **100%** |

### 2. Data Cleaning and Preprocessing

- Removed non-informative columns: `EmployeeNumber`, `EmployeeCount`, `Over18`, and `StandardHours`.
- Converted the target variable into binary values (`Yes = 1`, `No = 0`).
- Applied One-Hot Encoding to categorical features.
- Standardized numerical features using `StandardScaler`.
- Used stratified train-test splitting to preserve the target class distribution.

The processed dataset contained **44 features**.

### 3. Exploratory Data Analysis (EDA)

Analyzed employee attrition patterns across departments, job roles, monthly income, work-life balance, and years of service.

Key visualizations included:

- Department-wise attrition rates
- Job-role-wise attrition rates
- Monthly income distribution by attrition status
- Work-life balance and attrition
- Years at company and attrition

### 4. Model Development

Three supervised classification algorithms were implemented and compared:

| Model | Configuration |
|---|---|
| Logistic Regression | `class_weight='balanced'`, `max_iter=1000` |
| Random Forest | 300 estimators, `class_weight='balanced'` |
| Gradient Boosting | 200 estimators, learning rate = 0.05 |

The dataset was divided into training and testing sets using an 80:20 split with stratification and `random_state=42`.

### 5. Model Evaluation

The models were evaluated using:

- Precision
- Recall
- F1-Score
- ROC-AUC Score

ROC curves were plotted to compare the classification performance of all three models.

**ROC-AUC comparison:**

| Model | ROC-AUC |
|---|---:|
| Logistic Regression | 0.8036 |
| Random Forest | 0.7784 |
| Gradient Boosting | 0.8048 |

**Selected Model: Logistic Regression**

Although Gradient Boosting achieved a marginally higher ROC-AUC, Logistic Regression achieved the highest recall and F1-score. Since identifying employees who may leave is the primary objective, recall was prioritized during model selection.

### 6. Logistic Regression Performance

The selected Logistic Regression model achieved the following results on the test set:

| Metric | Score |
|---|---:|
| Precision | 0.3563 |
| Recall | 0.6596 |
| F1-Score | 0.4627 |
| ROC-AUC | 0.8036 |
| Accuracy | 76% |

**Confusion Matrix:**

| Actual / Predicted | Stayed | Left |
|---|---:|---:|
| Stayed | 191 | 56 |
| Left | 16 | 31 |

The model correctly identified 31 out of 47 employees who actually left the organization, corresponding to a recall of approximately 65.96%.

## Key Findings and Business Insights

The exploratory analysis and model results highlighted several important patterns:

1. **Department-wise attrition:** The Sales department recorded the highest attrition rate at approximately 20.6%, followed by Human Resources at approximately 19%. Research & Development had the lowest rate.

2. **Job-role-wise attrition:** Sales Representatives experienced the highest attrition rate at approximately 39.8%, followed by Laboratory Technicians and Human Resources employees.

3. **Monthly income:** Employees who left generally had lower monthly incomes than employees who stayed.

4. **Employee tenure:** Attrition was more common among employees with fewer years of service, highlighting the importance of early employee retention.

5. **Important predictive features:** Overtime, frequent business travel, job roles, marital status, and total working years were among the prominent features in the Logistic Regression model.

## Feature Importance Analysis

The top 10 features were identified using the absolute values of the Logistic Regression model coefficients.

The most prominent features included:

- `OverTime_Yes`
- `BusinessTravel_Travel_Frequently`
- `JobRole_Laboratory Technician`
- `JobRole_Sales Representative`
- `JobRole_Research Director`
- `EducationField_Other`
- `BusinessTravel_Travel_Rarely`
- `MaritalStatus_Single`
- `JobRole_Human Resources`
- `TotalWorkingYears`

These features indicate that workload, business travel, job role, and employee experience are important factors associated with attrition predictions.

*Note: Absolute coefficient magnitudes indicate the strength of the model's learned associations, not causal effects.*

## HR Recommendations

Based on the analysis, the following strategies may help organizations improve employee retention:

- **Workload monitoring:** Review overtime patterns and workload distribution to reduce employee burnout.
- **Targeted retention initiatives:** Prioritize departments and job roles with higher attrition rates, particularly Sales Representatives.
- **Employee development:** Strengthen onboarding, mentoring, and career development programs for employees in their early years.
- **Travel-related support:** Monitor employees who frequently travel for business and evaluate their workload and well-being.
- **Periodic retention discussions:** Conduct regular employee feedback sessions to identify potential dissatisfaction and retention concerns.

## Technology Stack

| Category | Tools and Libraries |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Development Environment | Jupyter Notebook |

## Repository Structure

```text
Employee-Attrition-Prediction/
│
├── analysis.ipynb
├── WA_Fn-UseC_-HR-Employee-Attrition.csv
├── summary.pdf
├── requirements.txt
├── README.md
│
└── charts/
    ├── attrition_by_department.webp
    ├── attrition_by_jobrole.webp
    ├── attrition_department_jobrole.webp
    ├── confusion_matrix.webp
    ├── monthly_income_vs_attrition.webp
    ├── roc_curve.webp
    └── top10_feature_importance.webp
```

## How to Run the Project

**1. Clone the repository**

```bash
git clone <your-repository-url>
```

**2. Navigate to the project directory**

```bash
cd Employee-Attrition-Prediction
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Launch Jupyter Notebook**

```bash
jupyter notebook
```

**5. Open `analysis.ipynb` and execute the cells.**

Ensure that the dataset CSV file is present in the project directory before running the notebook.

## Project Limitations

- The dataset is imbalanced, with only 16.12% of employees belonging to the attrition class.
- Model predictions are based on historical employee attributes and may not capture personal circumstances or organizational changes.
- Feature associations should not be interpreted as proof of causation.
- The model is intended to support HR analysis and workforce planning, not replace human judgment.

## Conclusion

This project demonstrates the use of exploratory data analysis and supervised machine learning to study employee attrition. By comparing Logistic Regression, Random Forest, and Gradient Boosting, the project identifies Logistic Regression as the preferred model for detecting employees at risk of leaving, based on its recall and F1-score.

The findings provide actionable insights into employee turnover patterns and demonstrate how machine learning can support data-driven HR decisions.
