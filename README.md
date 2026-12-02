# Customer Churn Prediction Pipeline

An end-to-end machine learning workflow predicting customer attrition across **505,000+ customer records**, comparing gradient-boosted decision trees (**XGBoost**) against a **Multilayer Perceptron (MLP) Neural Network**.

## Overview & Methodology
* **Data Preprocessing:** Handled missing values, encoded categorical variables (`Subscription Type`, `Contract Length`, `Gender`), and applied feature standardization (`StandardScaler`).
* **Models Trained:**
  * **XGBoost Classifier:** Hyperparameter-tuned using `GridSearchCV` with cross-validation.
  * **MLP Neural Network:** Built with TensorFlow/Keras using `ReLU` activations, `Dropout` regularization layers, and the `Adam` optimizer.

## Model Performance (Test Set)
| Model | Accuracy | F1-Score | Recall |
| :--- | :---: | :---: | :---: |
| **XGBoost Classifier** | **93.61%** | **0.9455** | **99.78%** |
| **MLP Neural Network** | 93.49% | 0.9444 | 99.61% |

## Key Business Insights
* **Top Churn Drivers:** Feature importance and correlation analysis identified **Customer Support Calls**, **Payment Delays**, and **Contract Length** (specifically month-to-month plans) as the primary indicators of customer attrition.
* **Model Selection:** XGBoost outperformed the neural network in predictive accuracy, recall, and training speed on structured tabular data.

## Tech Stack
* **Languages & Libraries:** Python, Pandas, NumPy, Scikit-learn, XGBoost, TensorFlow/Keras, Matplotlib, Seaborn

## How to Run
1. Clone this repository:
   ```bash
   git clone [https://github.com/subasinghe-sank/customer-churn-prediction.git](https://github.com/subasinghe-sank/customer-churn-prediction.git)
   ```
2. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn xgboost tensorflow matplotlib seaborn
   ```
3. Open and run the `.ipynb` notebook in Jupyter Notebook or Google Colab.
