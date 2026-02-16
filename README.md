# Credit Score Classification - Machine Learning Project

## Problem Statement

This project aims to develop a **multi-class classification system** to predict credit scores of individuals based on their financial and demographic information. The system classifies credit scores into three categories:
- **Good**: Individuals with excellent credit history and financial management
- **Standard**: Individuals with average creditworthiness
- **Poor**: Individuals with poor credit history or high financial risk

The goal is to implement and compare multiple machine learning algorithms to identify the most effective model for credit score prediction, which can help financial institutions make informed lending decisions.

## Dataset Description

### Source
- **Dataset Name**: Credit Score Classification Dataset
- **Source**: Public dataset for educational purposes
- **Format**: CSV (Comma-Separated Values)

### Dataset Characteristics
- **Total Instances**: 100,000 rows
- **Total Features**: 28 columns (23 after preprocessing)
- **Target Variable**: Credit_Score (3 classes: Good, Standard, Poor)
- **Problem Type**: Multi-class Classification
- **Class Distribution**:
  - Standard: 53,174 instances (53.2%)
  - Poor: 28,998 instances (29.0%)
  - Good: 17,828 instances (17.8%)

### Features Description

#### Numerical Features
1. **Age**: Age of the individual
2. **Annual_Income**: Yearly income of the individual
3. **Monthly_Inhand_Salary**: Monthly take-home salary
4. **Num_Bank_Accounts**: Number of bank accounts held
5. **Num_Credit_Card**: Number of credit cards owned
6. **Interest_Rate**: Interest rate on loans
7. **Num_of_Loan**: Number of active loans
8. **Delay_from_due_date**: Average days of delay from due date
9. **Num_of_Delayed_Payment**: Number of delayed payments
10. **Changed_Credit_Limit**: Change in credit limit
11. **Num_Credit_Inquiries**: Number of credit inquiries
12. **Outstanding_Debt**: Total outstanding debt
13. **Credit_Utilization_Ratio**: Ratio of credit used to credit available
14. **Total_EMI_per_month**: Total EMI paid per month
15. **Amount_invested_monthly**: Monthly investment amount
16. **Monthly_Balance**: Monthly balance in accounts

#### Categorical Features
1. **Occupation**: Profession of the individual
2. **Type_of_Loan**: Types of loans taken
3. **Credit_Mix**: Classification of credit mix
4. **Payment_of_Min_Amount**: Whether minimum amount is paid
5. **Payment_Behaviour**: Payment behavior pattern
6. **Credit_History_Age**: Age of credit history

#### Excluded Features (Not Used for Prediction)
- **ID**: Unique identifier for records
- **Customer_ID**: Customer identification number
- **Name**: Name of the individual
- **SSN**: Social Security Number
- **Month**: Month of data recording

### Data Preprocessing Steps
1. **Handling Missing Values**: Median imputation for numerical features
2. **Categorical Encoding**: Label encoding for categorical variables
3. **Feature Scaling**: StandardScaler normalization
4. **Train-Test Split**: 80-20 split with stratification

## Models Used

### Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|--------------|----------|-----|-----------|--------|-------|------|
| Logistic Regression | 0.5899 | 0.7193 | 0.5850 | 0.5899 | 0.5681 | 0.2686 |
| Decision Tree | 0.6788 | 0.7271 | 0.6793 | 0.6788 | 0.6790 | 0.4673 |
| kNN | 0.6024 | 0.7278 | 0.6031 | 0.6024 | 0.6023 | 0.3372 |
| Naive Bayes | 0.5864 | 0.7198 | 0.6019 | 0.5864 | 0.5905 | 0.3394 |
| Random Forest (Ensemble) | 0.7834 | 0.8934 | 0.7831 | 0.7834 | 0.7832 | 0.6389 |
| XGBoost (Ensemble) | 0.6945 | 0.8294 | 0.6967 | 0.6945 | 0.6927 | 0.4853 |

### Model Performance Observations

| ML Model Name | Observation about model performance |
|--------------|-------------------------------------|
| Logistic Regression | **Baseline Performance**: Shows moderate performance with 58.99% accuracy. Struggles with non-linear relationships in credit data. The linear nature of the algorithm limits its ability to capture complex patterns in financial behavior. AUC of 0.7193 indicates reasonable class separation but room for improvement. |
| Decision Tree | **Improved Classification**: Achieves 67.88% accuracy with better performance than logistic regression. Capable of capturing non-linear decision boundaries. However, prone to overfitting as evidenced by the single tree structure. MCC of 0.4673 shows moderate correlation between predictions and actual values. |
| kNN | **Distance-Based Learning**: Achieves 60.24% accuracy with good AUC (0.7278). Performance indicates that similar financial profiles tend to have similar credit scores. However, sensitive to feature scaling and curse of dimensionality with 22 features. Computational cost is high during prediction phase. |
| Naive Bayes | **Probabilistic Approach**: Shows 58.64% accuracy with strong assumption of feature independence. While this assumption is likely violated in financial data (e.g., income correlates with debt), the model still provides reasonable probabilistic estimates. Fast training and prediction make it suitable for real-time scoring. |
| Random Forest (Ensemble) | **🏆 Best Performer**: Outstanding performance with 78.34% accuracy and highest AUC of 0.8934. The ensemble of 100 decision trees provides robust predictions by reducing overfitting. Excellent MCC of 0.6389 indicates strong correlation with true labels. Handles complex feature interactions well and provides feature importance insights. Recommended for production deployment. |
| XGBoost (Ensemble) | **Gradient Boosting Strength**: Achieves 69.45% accuracy with excellent AUC of 0.8294. Sequential boosting approach effectively learns from previous errors. Good balance between bias and variance. While not the top performer here, still shows strong results and would benefit from hyperparameter tuning. Computationally intensive but highly accurate. |

### Key Insights

1. **Ensemble Superiority**: Ensemble methods (Random Forest and XGBoost) significantly outperform single models, demonstrating the power of combining multiple learners.

2. **Non-linearity Matters**: Tree-based models (Decision Tree, Random Forest, XGBoost) outperform linear models, indicating that credit scoring requires capturing non-linear relationships.

3. **Random Forest Winner**: Random Forest emerges as the clear winner with 78.34% accuracy, suggesting that averaging predictions from multiple diverse trees effectively reduces prediction variance.

4. **Model Selection Guidance**: 
   - **For Production**: Random Forest (best accuracy and robustness)
   - **For Speed**: Naive Bayes (fastest training and prediction)
   - **For Interpretability**: Decision Tree (easy to visualize and explain)
   - **For Fine-tuning**: XGBoost (high potential with hyperparameter optimization)

## Project Structure

```
credit-score-classification/
│
├── app.py                              # Streamlit web application
├── credit_score_classification.py      # Model training script
├── requirements.txt                    # Python dependencies
├── README.md                          # This file
│
├── model/                             # Saved model files
│   ├── logistic_regression_model.pkl
│   ├── decision_tree_model.pkl
│   ├── knn_model.pkl
│   ├── naive_bayes_model.pkl
│   ├── random_forest_model.pkl
│   └── xgboost_model.pkl
│
├── scaler.pkl                         # Fitted StandardScaler
├── label_encoder_y.pkl                # Target label encoder
├── feature_columns.pkl                # Feature column names
└── model_comparison.csv               # Performance comparison table
```

## Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Local Setup

1. **Clone the repository**
```bash
git clone <your-repo-url>
cd credit-score-classification
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Train models** (Optional - models are already trained)
```bash
python credit_score_classification.py
```

4. **Run Streamlit app**
```bash
streamlit run app.py
```

5. **Access the app**
- Open your browser and navigate to `http://localhost:8501`

## Streamlit App Features

The interactive web application includes:

✅ **Dataset Upload**: Upload CSV files for prediction (supports test data)
✅ **Model Selection**: Choose from 6 different ML models via dropdown
✅ **Evaluation Metrics Display**: View Accuracy, AUC, Precision, Recall, F1, and MCC scores
✅ **Confusion Matrix**: Visual representation of prediction performance
✅ **Classification Report**: Detailed per-class performance metrics
✅ **Prediction Download**: Export predictions as CSV file
✅ **Interactive Visualizations**: Charts showing prediction distributions
✅ **Model Comparison**: Side-by-side comparison of all models

## Deployment on Streamlit Community Cloud

### Steps to Deploy

1. **Push code to GitHub**
```bash
git add .
git commit -m "Initial commit"
git push origin main
```

2. **Deploy on Streamlit**
   - Go to [streamlit.io/cloud](https://streamlit.io/cloud)
   - Sign in with GitHub
   - Click "New App"
   - Select your repository
   - Choose branch (main)
   - Set main file path: `app.py`
   - Click "Deploy"

3. **Access your deployed app**
   - Your app will be live at: `https://your-username-app-name.streamlit.app`

## Usage Guide

### For Predictions

1. **Prepare your data**
   - Format: CSV file
   - Include same features as training data
   - Optionally include 'Credit_Score' column for evaluation

2. **Upload and predict**
   - Select a model from dropdown
   - Upload CSV file
   - View predictions instantly

3. **Analyze results**
   - Review evaluation metrics
   - Examine confusion matrix
   - Download predictions

### Example Test Data Format

```csv
Age,Occupation,Annual_Income,Monthly_Inhand_Salary,Num_Bank_Accounts,...
25,Scientist,50000,4166,3,...
```

## Model Training Details

### Hyperparameters Used

- **Logistic Regression**: max_iter=1000, random_state=42
- **Decision Tree**: random_state=42
- **KNN**: n_neighbors=5
- **Naive Bayes**: Default (GaussianNB)
- **Random Forest**: n_estimators=100, random_state=42
- **XGBoost**: n_estimators=100, random_state=42

### Evaluation Strategy

- **Train-Test Split**: 80-20 ratio
- **Stratification**: Maintained class distribution
- **Cross-validation**: Could be added for robust evaluation
- **Metrics**: 6 comprehensive metrics for thorough assessment

## Future Enhancements

1. **Model Improvements**
   - Hyperparameter tuning using GridSearchCV
   - Feature engineering for better predictive power
   - Ensemble stacking for improved accuracy

2. **App Features**
   - Real-time prediction API
   - Feature importance visualization
   - ROC curve and PR curve plots
   - Model explainability (SHAP values)

3. **Deployment**
   - Docker containerization
   - CI/CD pipeline
   - Monitoring and logging

## Technologies Used

- **Python 3.8+**
- **Streamlit**: Web application framework
- **Scikit-learn**: Machine learning library
- **Pandas**: Data manipulation
- **NumPy**: Numerical computing
- **Matplotlib/Seaborn**: Visualization
- **XGBoost**: Gradient boosting

## Author

**BITS Pilani M.Tech (AIML/DSE)**
Machine Learning Assignment 2

## License

This project is created for educational purposes as part of the Machine Learning course.

## Acknowledgments

- BITS Pilani for the assignment structure
- Scikit-learn documentation
- Streamlit community
- Open-source ML community

---

**Note**: This project was completed on BITS Virtual Lab as per assignment requirements.
