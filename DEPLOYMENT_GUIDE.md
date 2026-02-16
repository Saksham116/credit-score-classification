# 🚀 STEP-BY-STEP DEPLOYMENT GUIDE

## Overview
This guide will walk you through deploying your ML assignment from start to finish.

---

## ✅ PHASE 1: Local Setup and Testing (BITS Virtual Lab)

### Step 1: Organize Your Files

Create this folder structure:
```
credit-score-ml/
├── app.py
├── credit_score_classification.py
├── requirements.txt
├── README.md
├── test_data_sample.csv
└── (model files will be generated)
```

### Step 2: Run Training Script on BITS Lab

```bash
# Navigate to your folder
cd credit-score-ml

# Run the training script
python3 credit_score_classification.py
```

**Expected output**: You should see training progress and model comparison table

**⚠️ IMPORTANT**: Take a screenshot of this output for your submission!

### Step 3: Test Streamlit App Locally

```bash
# Install streamlit if needed
pip install streamlit

# Run the app
streamlit run app.py
```

**Expected**: Browser opens at `http://localhost:8501`

**Test**:
1. Upload `test_data_sample.csv`
2. Select a model (try Random Forest)
3. Check if predictions appear
4. Verify metrics are displayed
5. Check confusion matrix shows

**⚠️ IMPORTANT**: Take screenshots of the working app!

---

## ✅ PHASE 2: GitHub Repository Setup

### Step 1: Create GitHub Account
- Go to https://github.com
- Sign up if you don't have an account
- Verify your email

### Step 2: Create New Repository

1. Click "New" or "New Repository"
2. Repository name: `credit-score-classification`
3. Description: "ML Assignment 2 - Credit Score Classification"
4. ✅ Public (required for free Streamlit deployment)
5. ✅ Add README file
6. Click "Create repository"

### Step 3: Upload Files to GitHub

**Option A: Web Interface** (Easiest)
1. Click "Add file" → "Upload files"
2. Drag and drop ALL files:
   - app.py
   - credit_score_classification.py
   - requirements.txt
   - README.md
   - All .pkl files
   - model_comparison.csv
   - test_data_sample.csv
3. Commit message: "Initial commit - ML Assignment 2"
4. Click "Commit changes"

**Option B: Git Command Line**
```bash
# In your project folder
git init
git add .
git commit -m "Initial commit - ML Assignment 2"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/credit-score-classification.git
git push -u origin main
```

### Step 4: Verify Upload

Check your GitHub repo has:
- ✅ All Python files
- ✅ All model .pkl files
- ✅ requirements.txt
- ✅ README.md

---

## ✅ PHASE 3: Streamlit Cloud Deployment

### Step 1: Go to Streamlit Cloud

1. Visit: https://streamlit.io/cloud
2. Click "Sign in" → "Continue with GitHub"
3. Authorize Streamlit to access your GitHub

### Step 2: Deploy New App

1. Click "New app"
2. **Repository**: Select `YOUR_USERNAME/credit-score-classification`
3. **Branch**: `main`
4. **Main file path**: `app.py`
5. **Advanced settings** (optional):
   - Python version: 3.9
6. Click "Deploy!"

### Step 3: Wait for Deployment

**Status indicators**:
- 🟡 Building... (2-3 minutes)
- 🟢 Running (Success!)
- 🔴 Error (Check logs)

### Step 4: Test Deployed App

1. Your app URL: `https://YOUR_USERNAME-credit-score-classification.streamlit.app`
2. Test all features:
   - Upload CSV file
   - Select different models
   - Check predictions
   - Verify visualizations

### Step 5: Copy Your Links

**For submission, you need**:
1. **GitHub Repo**: `https://github.com/YOUR_USERNAME/credit-score-classification`
2. **Live App**: `https://YOUR_USERNAME-credit-score-classification.streamlit.app`

---

## ✅ PHASE 4: Create Submission PDF

### What to Include (in order):

1. **Page 1: Cover**
   - Assignment title
   - Your name and ID
   - Date

2. **Page 2: Links**
   ```
   GitHub Repository:
   https://github.com/YOUR_USERNAME/credit-score-classification
   
   Live Streamlit App:
   https://YOUR_USERNAME-credit-score-classification.streamlit.app
   ```

3. **Page 3: BITS Lab Screenshot**
   - Screenshot of training script running
   - Must show terminal with output

4. **Pages 4-10: README Content**
   - Copy your entire README.md
   - Problem statement
   - Dataset description
   - Model comparison table
   - Model observations

5. **Pages 11-12: App Screenshots**
   - Screenshot of Streamlit app interface
   - Screenshot showing predictions
   - Screenshot showing metrics

### Tools for Creating PDF:

**Option A: Word → PDF**
1. Create Word document with all content
2. File → Save As → PDF

**Option B: Google Docs → PDF**
1. Create Google Doc
2. File → Download → PDF

**Option C: Markdown → PDF**
1. Use an online converter
2. Upload your README.md
3. Download as PDF

---

## ✅ PHASE 5: Submission Checklist

Before you submit, verify:

- [ ] GitHub repo is PUBLIC
- [ ] GitHub repo has ALL files
- [ ] README.md is complete with all sections
- [ ] Streamlit app loads without errors
- [ ] Streamlit app can accept file uploads
- [ ] Streamlit app shows predictions correctly
- [ ] PDF has GitHub link (clickable)
- [ ] PDF has Streamlit link (clickable)
- [ ] PDF has BITS Lab screenshot
- [ ] PDF has complete README content
- [ ] PDF has app screenshots
- [ ] Submitted to Taxila (not draft!)

---

## 🔧 Troubleshooting

### Problem: Streamlit app won't deploy

**Solution 1: Check requirements.txt**
```
streamlit==1.31.0
pandas==2.0.3
numpy==1.24.3
scikit-learn==1.3.2
matplotlib==3.7.1
seaborn==0.13.1
```

**Solution 2: Check file paths in app.py**
- Use relative paths, not absolute
- Example: `'model.pkl'` not `'C:/Users/me/model.pkl'`

**Solution 3: Check logs**
- In Streamlit Cloud, click "Manage app" → "Logs"
- Look for error messages

### Problem: Models too large for GitHub

**Solution**: Use Git LFS (Large File Storage)
```bash
git lfs install
git lfs track "*.pkl"
git add .gitattributes
git commit -m "Add LFS"
git push
```

### Problem: App loads but can't make predictions

**Checklist**:
1. Are all .pkl files uploaded?
2. Is scaler.pkl present?
3. Is label_encoder_y.pkl present?
4. Is feature_columns.pkl present?

### Problem: Wrong predictions

**Check**:
1. Is preprocessing same as training?
2. Are features in same order?
3. Is data scaled?

---

## 📊 Expected Results

### Model Performance (Your results should be similar):

| Model | Accuracy |
|-------|----------|
| Logistic Regression | ~59% |
| Decision Tree | ~68% |
| KNN | ~60% |
| Naive Bayes | ~59% |
| Random Forest | ~78% ⭐ |
| XGBoost | ~69% |

### App Features Working:
- ✅ File upload
- ✅ Model selection dropdown
- ✅ Predictions table
- ✅ Metrics display
- ✅ Confusion matrix
- ✅ Classification report
- ✅ Download predictions

---

## 🎯 Final Tips

1. **Test everything locally first**
   - Don't deploy until local version works

2. **Keep it simple**
   - Don't add fancy features that might break

3. **Submit on time**
   - Deploy 1-2 days before deadline
   - No extensions allowed!

4. **Save everything**
   - Keep backups of all files
   - Take screenshots at each step

5. **Ask for help early**
   - Don't wait until last minute
   - Use assignment forums

---

## 📝 Submission Template

**File name**: `YourName_Assignment2.pdf`

**Page 1 Example**:
```
Machine Learning Assignment 2
Credit Score Classification

Name: [Your Name]
ID: [Your ID]
Date: February 13, 2026

M.Tech (AIML/DSE)
BITS Pilani
```

**Page 2 Example**:
```
SUBMISSION LINKS

1. GitHub Repository:
   https://github.com/username/credit-score-classification
   
2. Live Streamlit App:
   https://username-credit-score-classification.streamlit.app
   
3. BITS Virtual Lab Execution:
   Screenshot included on next page
```

---

## ⏰ Time Estimates

- Setting up files: 30 minutes
- Running training (BITS Lab): 10-15 minutes
- Creating GitHub repo: 10 minutes
- Uploading to GitHub: 15 minutes
- Deploying to Streamlit: 5 minutes
- Testing deployed app: 10 minutes
- Creating PDF: 30-45 minutes
- **Total: ~2 hours**

**Recommended**: Start 3-4 days before deadline!

---

## ✅ Success Criteria

You'll know you're successful when:

1. ✅ GitHub repo opens and shows all files
2. ✅ Streamlit link opens and shows your app
3. ✅ You can upload CSV and see predictions
4. ✅ Metrics are displayed correctly
5. ✅ PDF contains all required sections
6. ✅ Submitted to Taxila (confirmed)

---

**Good luck! You've got this! 🚀**

Questions? Problems? Check the troubleshooting section or ask for help!
