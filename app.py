"""
Credit Score Classification - Streamlit App
===========================================
An interactive web application to demonstrate ML model predictions

FEATURES:
1. Upload test data (CSV)
2. Select ML model
3. View predictions and evaluation metrics
4. Display confusion matrix and classification report
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, matthews_corrcoef,
    confusion_matrix, classification_report
)
from sklearn.preprocessing import LabelEncoder

# Set page configuration
st.set_page_config(
    page_title="Credit Score Classifier",
    page_icon="💳",
    layout="wide"
)

# Custom CSS for better appearance
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stAlert {
        padding: 1rem;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

@st.cache_resource
def load_models():
    """Load all saved models"""
    models = {
        'Logistic Regression': 'logistic_regression_model.pkl',
        'Decision Tree': 'decision_tree_model.pkl',
        'K-Nearest Neighbors': 'knn_model.pkl',
        'Naive Bayes': 'naive_bayes_model.pkl',
        'Random Forest': 'random_forest_model.pkl',
        'XGBoost (Gradient Boosting)': 'xgboost_model.pkl'
    }
    
    loaded_models = {}
    for name, filename in models.items():
        try:
            with open(filename, 'rb') as f:
                loaded_models[name] = pickle.load(f)
        except:
            st.error(f"Could not load {name}")
    
    return loaded_models


@st.cache_resource
def load_preprocessing_objects():
    """Load scaler and label encoder"""
    try:
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        with open('label_encoder_y.pkl', 'rb') as f:
            label_encoder = pickle.load(f)
        with open('feature_columns.pkl', 'rb') as f:
            feature_columns = pickle.load(f)
        return scaler, label_encoder, feature_columns
    except:
        return None, None, None


def preprocess_data(df, scaler, feature_columns):
    """Preprocess uploaded data"""
    # Make a copy
    data = df.copy()
    
    # Drop irrelevant columns if present
    columns_to_drop = ['ID', 'Customer_ID', 'Name', 'SSN', 'Month']
    for col in columns_to_drop:
        if col in data.columns:
            data = data.drop(col, axis=1)
    
    # Separate target if present
    if 'Credit_Score' in data.columns:
        y = data['Credit_Score']
        X = data.drop('Credit_Score', axis=1)
    else:
        y = None
        X = data
    
    # Handle categorical variables
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    
    for col in categorical_cols:
        if col in X.columns:
            le = LabelEncoder()
            X[col] = X[col].fillna('Unknown')
            X[col] = le.fit_transform(X[col].astype(str))
    
    # Convert to numeric
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')
    
    # Fill missing values
    X = X.fillna(X.median())
    
    # Ensure all feature columns are present
    for col in feature_columns:
        if col not in X.columns:
            X[col] = 0
    
    # Keep only required columns in correct order
    X = X[feature_columns]
    
    # Scale features
    X_scaled = scaler.transform(X)
    
    return X_scaled, y


def evaluate_predictions(y_true, y_pred, y_proba, label_encoder):
    """Calculate all evaluation metrics"""
    metrics = {}
    
    # Encode y_true if it's not already numeric
    if isinstance(y_true.iloc[0], str):
        y_true_encoded = label_encoder.transform(y_true)
    else:
        y_true_encoded = y_true
    
    # Calculate metrics
    metrics['Accuracy'] = accuracy_score(y_true_encoded, y_pred)
    metrics['Precision'] = precision_score(y_true_encoded, y_pred, average='weighted', zero_division=0)
    metrics['Recall'] = recall_score(y_true_encoded, y_pred, average='weighted', zero_division=0)
    metrics['F1 Score'] = f1_score(y_true_encoded, y_pred, average='weighted', zero_division=0)
    
    # AUC Score
    if y_proba is not None:
        try:
            metrics['AUC Score'] = roc_auc_score(y_true_encoded, y_proba, 
                                                 multi_class='ovr', 
                                                 average='weighted')
        except:
            metrics['AUC Score'] = 0.0
    else:
        metrics['AUC Score'] = 0.0
    
    # MCC
    metrics['MCC Score'] = matthews_corrcoef(y_true_encoded, y_pred)
    
    return metrics, y_true_encoded


def plot_confusion_matrix(y_true, y_pred, labels):
    """Create confusion matrix plot"""
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels,
                ax=ax)
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    ax.set_title('Confusion Matrix')
    
    return fig


# ============================================================================
# MAIN APP
# ============================================================================

def main():
    # Header
    st.title("💳 Credit Score Classification System")
    st.markdown("""
    This application demonstrates **6 different Machine Learning models** for credit score classification.
    Upload your test dataset and select a model to see predictions and evaluation metrics.
    """)
    
    # Load models and preprocessing objects
    with st.spinner("Loading models..."):
        models = load_models()
        scaler, label_encoder, feature_columns = load_preprocessing_objects()
    
    if not models:
        st.error("❌ Failed to load models. Please ensure model files are present.")
        return
    
    if scaler is None or label_encoder is None:
        st.error("❌ Failed to load preprocessing objects.")
        return
    
    st.success(f"✅ Successfully loaded {len(models)} models!")
    
    # Sidebar for inputs
    st.sidebar.header("⚙️ Configuration")
    
    # Model selection
    st.sidebar.subheader("1️⃣ Select Model")
    selected_model_name = st.sidebar.selectbox(
        "Choose a classification model:",
        list(models.keys()),
        index=4  # Default to Random Forest
    )
    
    selected_model = models[selected_model_name]
    
    # Display model info
    st.sidebar.info(f"""
    **Selected Model:** {selected_model_name}
    
    **Model Type:** {type(selected_model).__name__}
    """)
    
    # File upload
    st.sidebar.subheader("2️⃣ Upload Test Data")
    uploaded_file = st.sidebar.file_uploader(
        "Upload CSV file",
        type=['csv'],
        help="Upload a CSV file containing test data"
    )
    
    # Main content area
    if uploaded_file is not None:
        try:
            # Load data
            df = pd.read_csv(uploaded_file)
            
            st.header("📊 Data Overview")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Rows", len(df))
            with col2:
                st.metric("Total Columns", len(df.columns))
            with col3:
                has_target = 'Credit_Score' in df.columns
                st.metric("Has Target", "✅ Yes" if has_target else "❌ No")
            
            # Show sample data
            with st.expander("👀 View Sample Data (first 10 rows)"):
                st.dataframe(df.head(10))
            
            # Preprocess data
            with st.spinner("Preprocessing data..."):
                X_scaled, y_true = preprocess_data(df, scaler, feature_columns)
            
            st.success("✅ Data preprocessed successfully!")
            
            # Make predictions
            st.header("🔮 Predictions")
            
            with st.spinner(f"Making predictions with {selected_model_name}..."):
                y_pred = selected_model.predict(X_scaled)
                
                # Get probabilities if available
                if hasattr(selected_model, 'predict_proba'):
                    y_proba = selected_model.predict_proba(X_scaled)
                else:
                    y_proba = None
                
                # Decode predictions
                y_pred_labels = label_encoder.inverse_transform(y_pred)
            
            # Show predictions
            predictions_df = pd.DataFrame({
                'Index': range(len(y_pred_labels)),
                'Predicted Credit Score': y_pred_labels
            })
            
            if y_true is not None:
                if isinstance(y_true.iloc[0], str):
                    predictions_df['Actual Credit Score'] = y_true.values
                else:
                    predictions_df['Actual Credit Score'] = label_encoder.inverse_transform(y_true)
                
                predictions_df['Correct'] = predictions_df['Predicted Credit Score'] == predictions_df['Actual Credit Score']
            
            with st.expander("📋 View Predictions (first 50 rows)"):
                st.dataframe(predictions_df.head(50))
            
            # Download predictions
            csv = predictions_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Predictions as CSV",
                data=csv,
                file_name=f"predictions_{selected_model_name.replace(' ', '_')}.csv",
                mime="text/csv"
            )
            
            # Evaluation Metrics (only if true labels are available)
            if y_true is not None:
                st.header("📈 Evaluation Metrics")
                
                metrics, y_true_encoded = evaluate_predictions(y_true, y_pred, y_proba, label_encoder)
                
                # Display metrics in columns
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Accuracy", f"{metrics['Accuracy']:.4f}")
                    st.metric("AUC Score", f"{metrics['AUC Score']:.4f}")
                
                with col2:
                    st.metric("Precision", f"{metrics['Precision']:.4f}")
                    st.metric("Recall", f"{metrics['Recall']:.4f}")
                
                with col3:
                    st.metric("F1 Score", f"{metrics['F1 Score']:.4f}")
                    st.metric("MCC Score", f"{metrics['MCC Score']:.4f}")
                
                # Confusion Matrix
                st.header("🎯 Confusion Matrix")
                
                fig = plot_confusion_matrix(y_true_encoded, y_pred, label_encoder.classes_)
                st.pyplot(fig)
                
                # Classification Report
                st.header("📊 Classification Report")
                
                report = classification_report(
                    y_true_encoded, 
                    y_pred, 
                    target_names=label_encoder.classes_,
                    output_dict=True
                )
                
                report_df = pd.DataFrame(report).transpose()
                st.dataframe(report_df.style.format("{:.4f}"))
                
            else:
                st.warning("⚠️ No true labels found in dataset. Showing predictions only.")
            
            # Distribution of predictions
            st.header("📊 Prediction Distribution")
            
            fig, ax = plt.subplots(figsize=(10, 6))
            pred_counts = pd.Series(y_pred_labels).value_counts()
            pred_counts.plot(kind='bar', ax=ax, color=['#2ecc71', '#f39c12', '#e74c3c'])
            ax.set_xlabel('Credit Score Category')
            ax.set_ylabel('Count')
            ax.set_title('Distribution of Predicted Credit Scores')
            ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
            
            st.pyplot(fig)
            
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")
            st.exception(e)
    
    else:
        # Instructions when no file is uploaded
        st.info("""
        ### 📝 Instructions:
        
        1. **Select a Model** from the sidebar dropdown
        2. **Upload your test data** (CSV file) using the file uploader in the sidebar
        3. The app will automatically:
           - Preprocess your data
           - Make predictions using the selected model
           - Display evaluation metrics (if true labels are present)
           - Show confusion matrix and classification report
           - Provide downloadable predictions
        
        ### 📋 Data Format Requirements:
        
        - CSV file format
        - Should contain the same features as the training data
        - Optionally include a 'Credit_Score' column for evaluation
        - Missing values will be handled automatically
        """)
        
        # Show model comparison
        st.header("🏆 Model Performance Comparison")
        
        try:
            comparison_df = pd.read_csv('model_comparison.csv', index_col=0)
            
            st.dataframe(
                comparison_df.style.highlight_max(axis=0, color='lightgreen')
                              .format("{:.4f}")
            )
            
            st.markdown("""
            **Interpretation:**
            - **Accuracy**: Overall correctness of predictions
            - **AUC**: Ability to distinguish between classes (higher is better)
            - **Precision**: Of predicted positives, how many are correct
            - **Recall**: Of actual positives, how many were found
            - **F1**: Harmonic mean of Precision and Recall
            - **MCC**: Quality metric considering all confusion matrix elements (-1 to +1)
            
            🥇 **Best performing model**: Random Forest with 78.34% accuracy!
            """)
            
        except:
            st.warning("Model comparison table not found.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center'>
        <p>Built with ❤️ using Streamlit | Machine Learning Assignment 2</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
