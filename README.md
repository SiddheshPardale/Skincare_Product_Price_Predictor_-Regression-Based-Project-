# ✨ Skincare Product Price Predictor

A Machine Learning Regression Project that predicts the estimated price of skincare products based on product information such as brand, category, and size.

The project implements multiple regression algorithms, compares their performance using evaluation metrics, and provides an interactive **Streamlit web application** for product price prediction.

---

## 📌 Project Overview

Skincare products are available across different brands, categories, and product sizes, making price estimation an interesting regression problem.

This project uses product-related features to train machine learning regression models and estimate skincare product prices.

The complete workflow includes:
- Data preprocessing and feature engineering.
- Exploratory Data Analysis (EDA).
- Training multiple regression algorithms.
- Model evaluation and performance comparison.
- Interactive price prediction using Streamlit.

## 🎯 Project Objectives

- Analyze skincare product information and pricing patterns.
- Perform data cleaning and feature engineering.
- Implement and compare different regression algorithms.
- Identify the best-performing model using multiple evaluation metrics.
- Develop an interactive application for predicting product prices.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data analysis |
| Scikit-learn | Machine learning and evaluation |
| XGBoost | Gradient boosting regression |
| Joblib | Saving and loading trained models |
| Streamlit | Interactive web application |

## 📂 Project Structure

```text
Skincare Product Price Predictor/
│
├── data/
│   ├── raw/
│   │   └── product_info_Updated.csv
│   │
│   └── processed/
│       └── featured.csv
│
├── models/
│   ├── linear_regression.pkl
│   ├── decision_tree_regression.pkl
│   ├── random_forest_regression.pkl
│   ├── support_vector_regression.pkl
│   └── xgboost_regression.pkl
│
├── graphs/
│   └── model_comparison.png
│
├── outputs/
│   └── graphs/
│
├── src/
│   ├── preprocessing.py
│   ├── training.py
│   ├── evaluation.py
│   └── predict.py
│
├── app.py
├── requirements.txt
└── README.md
```

## 🔄 Machine Learning Workflow

1. **Data Loading:** Load the skincare product dataset.
2. **Data Cleaning:** Handle missing values, duplicates, and data inconsistencies.
3. **Exploratory Data Analysis:** Analyze price distributions, categories, brands, and numerical features.
4. **Feature Engineering:** Prepare numerical and categorical features for model training.
5. **Data Preprocessing:** Apply One-Hot Encoding and median imputation.
6. **Train-Test Split:** Divide the dataset into training and testing sets using an 80:20 ratio.
7. **Model Training:** Train five different regression algorithms.
8. **Model Evaluation:** Compare model performance using MAE, MSE, and R².
9. **Price Prediction:** Use trained models to estimate product prices through Streamlit.

## 🤖 Machine Learning Algorithms

The following regression algorithms are implemented:

1. Linear Regression
2. Decision Tree Regression
3. Random Forest Regression
4. Support Vector Regression (SVR)
5. XGBoost Regression

Each model is trained independently and saved as a `.pkl` file using Joblib.

## 📊 Model Evaluation

The trained models are evaluated using three regression metrics:

| Metric | Description | Preferred Value |
|---|---|---|
| MAE | Mean Absolute Error | Lower |
| MSE | Mean Squared Error | Lower |
| R² | Coefficient of Determination | Higher |

### Model Comparison

The initial evaluation produced the following results:

| Algorithm | MAE | MSE | R² |
|---|---:|---:|---:|
| Linear Regression | 21.1482 | 1220.3018 | 0.6528 |
| Decision Tree Regression | 25.3279 | 2283.1161 | 0.3504 |
| Random Forest Regression | 19.1437 | 1473.1580 | 0.5808 |
| Support Vector Regression | 21.2884 | 2122.6441 | 0.3960 |
| XGBoost Regression | 19.7789 | 1237.8861 | 0.6478 |

### Best Performing Model

**Linear Regression** achieved the best overall ranking based on the combined ranking of MAE, MSE, and R².

- MAE: 21.1482
- MSE: 1220.3018
- R² Score: 0.6528
- Overall Rank: 1

## 🖥️ Streamlit Application

The project includes an interactive web application built using Streamlit.

### Application Features

- Simple and user-friendly interface.
- Product brand name input.
- Secondary and tertiary category inputs.
- Product size input.
- Selection between five trained regression models.
- Instant estimated price prediction.
- Product input summary.

### Prediction Workflow

```text
User Enters Product Details
          |
          v
     Preprocessing
          |
          v
    Select ML Model
          |
          v
   Generate Prediction
          |
          v
  Display Estimated Price
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone [https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git](https://github.com/SiddheshPardale/Skincare_Product_Price_Predictor_-Regression-Based-Project-.git)
```

### 2. Navigate to the Project Directory

```bash
cd "Skincare Product Price Predictor"
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**
```bash
.venv\Scripts\activate
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Train the Regression Models

```bash
python src/training.py
```

### 6. Evaluate the Models

```bash
python src/evaluation.py
```

### 7. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your default browser.

## 📈 Key Learnings

- Understanding the end-to-end machine learning regression workflow.
- Performing exploratory data analysis and feature engineering.
- Implementing multiple regression algorithms.
- Comparing machine learning models using different evaluation metrics.
- Understanding One-Hot Encoding and missing-value imputation.
- Saving and loading trained machine learning models.
- Integrating trained regression models with a Streamlit application.

## 🚀 Future Improvements

- Improve prediction accuracy through feature selection and hyperparameter tuning.
- Apply cross-validation for more reliable model comparison.
- Improve handling of previously unseen brands and categories.
- Add prediction history and downloadable prediction reports.
- Deploy the Streamlit application online.

## 👨‍💻 Author

**Siddhesh Pardale**

B.Tech Computer Science and Engineering

GitHub: [@SiddheshPardale](https://github.com/SiddheshPardale)

---

⭐ If you find this project interesting, consider giving the repository a star!
