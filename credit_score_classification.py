"""
Credit Score Classification - Complete ML Pipeline
===================================================
This script trains 6 different ML models on credit score data
and saves them for use in the Streamlit app.

EDUCATIONAL GUIDE:
- Each section is clearly marked and explained
- Follow along to understand the ML workflow
"""

# ============================================================================
# STEP 1: IMPORT LIBRARIES
# ============================================================================
# Why we need each library:
# - pandas: To work with data (like Excel in Python)
# - numpy: For mathematical operations and arrays
# - sklearn: The main machine learning library
# - pickle: To save trained models for later use

import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')

# ML Models - These are the 6 classifiers we'll use
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# Preprocessing - To prepare data for ML models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer

# Metrics - To evaluate how good our models are
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, matthews_corrcoef,
    confusion_matrix, classification_report
)

print("✓ All libraries imported successfully!")


# ============================================================================
# STEP 2: LOAD THE DATASET
# ============================================================================
print("\n" + "="*70)
print("LOADING DATASET")
print("="*70)

# Load data
df = pd.read_csv('./train.csv')
print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# Display basic information
print(f"\nTarget variable distribution:")
print(df['Credit_Score'].value_counts())


# ============================================================================
# STEP 3: DATA PREPROCESSING
# ============================================================================
print("\n" + "="*70)
print("DATA PREPROCESSING")
print("="*70)

# CONCEPT: Real-world data is messy! We need to clean it.
# Common issues:
# 1. Missing values (empty cells)
# 2. Wrong data types (numbers stored as text)
# 3. Irrelevant columns (IDs, names)
# 4. Categorical values (text) that need to be converted to numbers

# Make a copy to avoid modifying original data
data = df.copy()

# Drop columns that don't help prediction
# WHY? ID, Name, Customer_ID, SSN don't contain predictive information
columns_to_drop = ['ID', 'Customer_ID', 'Name', 'SSN', 'Month']
data = data.drop(columns=columns_to_drop, errors='ignore')
print(f"Dropped irrelevant columns: {columns_to_drop}")

# Separate features (X) and target (y)
# CONCEPT: X = input features, y = what we want to predict
X = data.drop('Credit_Score', axis=1)
y = data['Credit_Score']

print(f"\nFeatures shape: {X.shape}")
print(f"Target shape: {y.shape}")


# ============================================================================
# STEP 4: HANDLE CATEGORICAL VARIABLES
# ============================================================================
print("\n" + "="*70)
print("HANDLING CATEGORICAL VARIABLES")
print("="*70)

# CONCEPT: ML models only understand numbers, not text
# We need to convert text categories to numbers

# Identify categorical columns (object/string type)
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
print(f"Categorical columns found: {categorical_cols}")

# For each categorical column, convert to numeric
# METHOD: Label Encoding (Good=0, Standard=1, Poor=2, etc.)
label_encoders = {}

for col in categorical_cols:
    if col in X.columns:
        # Create a label encoder for this column
        le = LabelEncoder()
        
        # Handle missing values - replace with 'Unknown'
        X[col] = X[col].fillna('Unknown')
        
        # Convert categories to numbers
        X[col] = le.fit_transform(X[col].astype(str))
        
        # Save encoder in case we need it later
        label_encoders[col] = le

print(f"✓ Encoded {len(categorical_cols)} categorical columns")


# ============================================================================
# STEP 5: HANDLE NUMERIC VARIABLES & MISSING VALUES
# ============================================================================
print("\n" + "="*70)
print("HANDLING NUMERIC VARIABLES")
print("="*70)

# Convert all columns to numeric (some might be stored as strings)
for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors='coerce')

# Check for missing values
missing_counts = X.isnull().sum()
print(f"\nMissing values per column:")
print(missing_counts[missing_counts > 0])

# CONCEPT: We need to fill missing values
# STRATEGY: Use median (middle value) - robust to outliers
imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X)
X = pd.DataFrame(X_imputed, columns=X.columns)

print(f"✓ Filled missing values using median imputation")


# ============================================================================
# STEP 6: ENCODE TARGET VARIABLE
# ============================================================================
print("\n" + "="*70)
print("ENCODING TARGET VARIABLE")
print("="*70)

# Convert target labels to numbers
# Good → 0, Standard → 1, Poor → 2
label_encoder_y = LabelEncoder()
y_encoded = label_encoder_y.fit_transform(y)

print("Target encoding mapping:")
for i, label in enumerate(label_encoder_y.classes_):
    print(f"  {label} → {i}")

# Save the encoder for later use in predictions
with open('./label_encoder_y.pkl', 'wb') as f:
    pickle.dump(label_encoder_y, f)


# ============================================================================
# STEP 7: SPLIT DATA INTO TRAINING AND TESTING SETS
# ============================================================================
print("\n" + "="*70)
print("SPLITTING DATA")
print("="*70)

# CONCEPT: Never test on data you trained on!
# ANALOGY: Don't practice with the same questions that will be on the exam
# SPLIT: 80% for training, 20% for testing

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, 
    test_size=0.2,      # 20% for testing
    random_state=42,    # For reproducibility
    stratify=y_encoded  # Keep same class distribution
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Testing set: {X_test.shape[0]} samples")


# ============================================================================
# STEP 8: FEATURE SCALING
# ============================================================================
print("\n" + "="*70)
print("FEATURE SCALING")
print("="*70)

# CONCEPT: Different features have different ranges
# Example: Age (20-80) vs Income (10,000-500,000)
# SOLUTION: Standardize all features to similar scale
# FORMULA: (value - mean) / standard_deviation

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("✓ Features scaled using StandardScaler")
print(f"  Mean of scaled features: {X_train_scaled.mean():.4f}")
print(f"  Std of scaled features: {X_train_scaled.std():.4f}")

# Save scaler for later use
with open('./scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)


# ============================================================================
# STEP 9: DEFINE EVALUATION FUNCTION
# ============================================================================
def evaluate_model(model, X_test, y_test, model_name):
    """
    Evaluate a model and return all required metrics
    
    Parameters:
    -----------
    model : trained model
    X_test : test features
    y_test : true labels
    model_name : name of the model
    
    Returns:
    --------
    dict : dictionary containing all metrics
    """
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Get probability predictions for AUC
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X_test)
    else:
        y_proba = None
    
    # Calculate metrics
    metrics = {}
    
    # 1. ACCURACY: Overall correctness
    metrics['Accuracy'] = accuracy_score(y_test, y_pred)
    
    # 2. PRECISION: Of predicted positives, how many are correct?
    metrics['Precision'] = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    
    # 3. RECALL: Of actual positives, how many did we find?
    metrics['Recall'] = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    
    # 4. F1 SCORE: Harmonic mean of precision and recall
    metrics['F1'] = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    # 5. AUC: Area under ROC curve (multi-class)
    if y_proba is not None:
        try:
            metrics['AUC'] = roc_auc_score(y_test, y_proba, 
                                          multi_class='ovr', 
                                          average='weighted')
        except:
            metrics['AUC'] = 0.0
    else:
        metrics['AUC'] = 0.0
    
    # 6. MCC: Matthews Correlation Coefficient
    metrics['MCC'] = matthews_corrcoef(y_test, y_pred)
    
    # Print results
    print(f"\n{model_name} Results:")
    print("-" * 50)
    for metric_name, value in metrics.items():
        print(f"{metric_name:12s}: {value:.4f}")
    
    return metrics, y_pred


# ============================================================================
# STEP 10: TRAIN ALL 6 MODELS
# ============================================================================
print("\n" + "="*70)
print("TRAINING MODELS")
print("="*70)

# Dictionary to store all results
results = {}
models_dict = {}

# -----------------------------
# MODEL 1: LOGISTIC REGRESSION
# -----------------------------
print("\n[1/6] Training Logistic Regression...")
lr_model = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
lr_model.fit(X_train_scaled, y_train)
results['Logistic Regression'], _ = evaluate_model(lr_model, X_test_scaled, y_test, 
                                                     'Logistic Regression')
models_dict['Logistic Regression'] = lr_model

# -----------------------------
# MODEL 2: DECISION TREE
# -----------------------------
print("\n[2/6] Training Decision Tree...")
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train_scaled, y_train)
results['Decision Tree'], _ = evaluate_model(dt_model, X_test_scaled, y_test, 
                                             'Decision Tree')
models_dict['Decision Tree'] = dt_model

# -----------------------------
# MODEL 3: K-NEAREST NEIGHBORS
# -----------------------------
print("\n[3/6] Training K-Nearest Neighbors...")
knn_model = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
knn_model.fit(X_train_scaled, y_train)
results['kNN'], _ = evaluate_model(knn_model, X_test_scaled, y_test, 
                                   'K-Nearest Neighbors')
models_dict['kNN'] = knn_model

# -----------------------------
# MODEL 4: NAIVE BAYES
# -----------------------------
print("\n[4/6] Training Naive Bayes...")
nb_model = GaussianNB()
nb_model.fit(X_train_scaled, y_train)
results['Naive Bayes'], _ = evaluate_model(nb_model, X_test_scaled, y_test, 
                                           'Naive Bayes')
models_dict['Naive Bayes'] = nb_model

# -----------------------------
# MODEL 5: RANDOM FOREST
# -----------------------------
print("\n[5/6] Training Random Forest...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train_scaled, y_train)
results['Random Forest'], _ = evaluate_model(rf_model, X_test_scaled, y_test, 
                                             'Random Forest (Ensemble)')
models_dict['Random Forest'] = rf_model

# -----------------------------
# MODEL 6: GRADIENT BOOSTING (Alternative to XGBoost)
# -----------------------------
print("\n[6/6] Training Gradient Boosting...")
xgb_model = GradientBoostingClassifier(n_estimators=100, random_state=42)
xgb_model.fit(X_train_scaled, y_train)
results['XGBoost'], _ = evaluate_model(xgb_model, X_test_scaled, y_test, 
                                       'XGBoost (Ensemble)')
models_dict['XGBoost'] = xgb_model


# ============================================================================
# STEP 11: CREATE COMPARISON TABLE
# ============================================================================
print("\n" + "="*70)
print("MODEL COMPARISON TABLE")
print("="*70)

# Create DataFrame for easy comparison
comparison_df = pd.DataFrame(results).T
comparison_df = comparison_df[['Accuracy', 'AUC', 'Precision', 'Recall', 'F1', 'MCC']]
print("\n" + comparison_df.to_string())

# Save results to CSV
comparison_df.to_csv('./model_comparison.csv')
print("\n✓ Results saved to 'model_comparison.csv'")


# ============================================================================
# STEP 12: SAVE ALL MODELS
# ============================================================================
print("\n" + "="*70)
print("SAVING MODELS")
print("="*70)

# Save each model
for model_name, model in models_dict.items():
    filename = f'./{model_name.replace(" ", "_").lower()}_model.pkl'
    with open(filename, 'wb') as f:
        pickle.dump(model, f)
    print(f"✓ Saved: {filename}")

# Save feature columns
with open('./feature_columns.pkl', 'wb') as f:
    pickle.dump(X.columns.tolist(), f)

print("\n" + "="*70)
print("✅ ALL MODELS TRAINED AND SAVED SUCCESSFULLY!")
print("="*70)
print("\nNext steps:")
print("1. Review the comparison table above")
print("2. Analyze which models performed best")
print("3. Use these saved models in the Streamlit app")
