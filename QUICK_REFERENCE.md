# 📋 QUICK REFERENCE CHEAT SHEET

## 🎯 Assignment Requirements at a Glance

### Mandatory Deliverables:
1. ✅ GitHub Repository Link
2. ✅ Live Streamlit App Link
3. ✅ BITS Lab Screenshot
4. ✅ README content in PDF

### Dataset Requirements:
- ✅ Min 12 features → We have 23 ✓
- ✅ Min 500 instances → We have 100,000 ✓
- ✅ Classification problem → 3 classes ✓

### Models (All 6 Required):
1. ✅ Logistic Regression
2. ✅ Decision Tree
3. ✅ K-Nearest Neighbors
4. ✅ Naive Bayes (Gaussian)
5. ✅ Random Forest
6. ✅ XGBoost (Gradient Boosting)

### Metrics (All 6 Required):
1. ✅ Accuracy
2. ✅ AUC Score
3. ✅ Precision
4. ✅ Recall
5. ✅ F1 Score
6. ✅ MCC Score

### Streamlit Features (All 4 Required):
1. ✅ CSV upload
2. ✅ Model selection dropdown
3. ✅ Display metrics
4. ✅ Confusion matrix / classification report

---

## 🔑 Key Commands

### Python - Training Models
```bash
python3 credit_score_classification.py
```

### Streamlit - Run Locally
```bash
streamlit run app.py
```

### Git - Basic Workflow
```bash
git init
git add .
git commit -m "Your message"
git push origin main
```

---

## 📊 Your Model Results

```
Model               Accuracy  Best For
─────────────────────────────────────────
Logistic Regression  58.99%   Baseline
Decision Tree        67.88%   Interpretability
KNN                  60.24%   Small datasets
Naive Bayes          58.64%   Speed
Random Forest        78.34%   ⭐ Production
XGBoost              69.45%   Fine-tuning
```

**Winner: Random Forest** 🏆

---

## 🎨 Streamlit Code Patterns

### Upload File
```python
uploaded_file = st.file_uploader("Upload CSV", type=['csv'])
if uploaded_file:
    df = pd.read_csv(uploaded_file)
```

### Dropdown Selection
```python
model = st.selectbox("Choose model", 
    ['Logistic Regression', 'Decision Tree', ...])
```

### Display Metrics
```python
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Accuracy", f"{accuracy:.4f}")
```

### Show Plot
```python
fig, ax = plt.subplots()
# ... create plot ...
st.pyplot(fig)
```

---

## 🔍 File Checklist

**Python Files:**
- [ ] app.py (Streamlit app)
- [ ] credit_score_classification.py (Training)

**Model Files:**
- [ ] logistic_regression_model.pkl
- [ ] decision_tree_model.pkl
- [ ] knn_model.pkl
- [ ] naive_bayes_model.pkl
- [ ] random_forest_model.pkl
- [ ] xgboost_model.pkl

**Preprocessing Files:**
- [ ] scaler.pkl
- [ ] label_encoder_y.pkl
- [ ] feature_columns.pkl

**Documentation:**
- [ ] requirements.txt
- [ ] README.md

**Data:**
- [ ] test_data_sample.csv (optional)

---

## ⚡ Common Issues - Quick Fixes

### Issue: "Module not found"
```bash
pip install -r requirements.txt
```

### Issue: "Shape mismatch"
→ Check feature_columns.pkl exists
→ Ensure same preprocessing

### Issue: "Can't load model"
→ Check all .pkl files uploaded to GitHub
→ Use correct file paths (relative, not absolute)

### Issue: "Deployment failed"
→ Check requirements.txt format
→ Ensure Python 3.9 compatibility
→ Check Streamlit Cloud logs

---

## 📝 README Template Quick Copy

```markdown
# Credit Score Classification

## Problem Statement
Multi-class classification to predict credit scores (Good/Standard/Poor)

## Dataset
- Instances: 100,000
- Features: 23
- Classes: 3

## Models & Results
[Insert comparison table]

## Observations
[Insert observation table]
```

---

## 🎯 Evaluation Metrics - Quick Reference

| Metric | Formula | When to Use |
|--------|---------|-------------|
| Accuracy | TP+TN / Total | Balanced classes |
| Precision | TP / (TP+FP) | Avoid false positives |
| Recall | TP / (TP+FN) | Avoid false negatives |
| F1 | 2×P×R/(P+R) | Balance P and R |
| AUC | Area under ROC | Overall performance |
| MCC | φ coefficient | Imbalanced classes |

---

## 🚀 Deployment URLs

**Streamlit Cloud:**
```
https://streamlit.io/cloud
```

**Your App Will Be:**
```
https://[username]-credit-score-classification.streamlit.app
```

**GitHub:**
```
https://github.com/[username]/credit-score-classification
```

---

## ⏰ Time Management

```
Task                    Time
──────────────────────────────
Setup files            30 min
Train models           15 min
Test locally           15 min
Create GitHub          10 min
Deploy Streamlit        5 min
Create PDF             45 min
──────────────────────────────
TOTAL:              ~2 hours
```

**Start 3 days before deadline!**

---

## 📚 Key Concepts - One Liners

**Overfitting**: Model memorizes training data
**Underfitting**: Model too simple
**Cross-validation**: Test on multiple splits
**Ensemble**: Combine multiple models
**Feature scaling**: Normalize feature ranges
**One-hot encoding**: Convert categories to binary
**Confusion matrix**: Table of predictions vs actual
**Train-test split**: Separate data for evaluation

---

## 🎓 Before You Submit

Final Checks:
- [ ] All links work (test in incognito)
- [ ] PDF has all sections
- [ ] Screenshots clear and labeled
- [ ] No placeholder text
- [ ] Grammar checked
- [ ] File named correctly
- [ ] Submitted (not draft!)

---

## 💡 Pro Tips

1. **Screenshot everything** as you go
2. **Test links in incognito mode**
3. **Keep local backup** of all files
4. **Deploy early**, iterate later
5. **Read error messages** carefully
6. **One change at a time** when debugging

---

## 🆘 Help Resources

**If stuck:**
1. Check this cheat sheet
2. Read full tutorial (ML_TUTORIAL_COMPLETE.md)
3. Check deployment guide (DEPLOYMENT_GUIDE.md)
4. Google the specific error
5. Check Streamlit documentation
6. Ask in assignment forum

---

## ✅ Success Indicators

You're on track when:
- ✅ Training script runs without errors
- ✅ Local Streamlit app works
- ✅ All files on GitHub
- ✅ Deployed app loads
- ✅ Can upload and predict
- ✅ PDF complete

**If all checked → Submit! 🎉**

---

**Quick Start: 5 Steps to Success**

1. Run `credit_score_classification.py` → Screenshot
2. Test `streamlit run app.py` locally
3. Upload all files to GitHub
4. Deploy on Streamlit Cloud
5. Create PDF with links + screenshots

**That's it! You're ready! 🚀**
