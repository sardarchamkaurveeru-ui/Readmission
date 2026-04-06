# 🏥 Hospital Readmission Prediction

Predict whether a diabetic patient will be readmitted to the hospital within 30 days.

---

## 📁 Folder Structure

```
readmission_project/
├── app.py                  ← Streamlit UI (run this)
├── model.py                ← Standalone training script
├── requirements.txt        ← All dependencies
├── READMISSIONDATASET.csv  ← Dataset
└── README.md
```

---

## 🚀 How to Run

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Run the Streamlit app
```bash
streamlit run app.py
```

### Step 3 — Upload dataset in the app
- Open the browser (auto-opens at http://localhost:8501)
- Upload `READMISSIONDATASET.csv` from the sidebar
- Navigate through the tabs

---

## 📋 App Pages

| Page | Description |
|---|---|
| 🏠 Home | Project overview and pipeline steps |
| 📊 Data Overview | Dataset preview, charts, distributions |
| 🔧 Preprocessing | Missing values, encoding, SMOTE |
| 🤖 Train Models | Logistic Regression + Random Forest |
| 🎛️ GridSearchCV | Hyperparameter tuning |
| 📈 Evaluation | Accuracy, confusion matrix, reports |
| 🔮 Predict Patient | Enter details → get prediction |

---

## 🛠️ Tech Stack

- **Python** — pandas, numpy, scikit-learn
- **Models** — Logistic Regression, Random Forest
- **Tuning** — GridSearchCV (5-fold CV)
- **Imbalance** — SMOTE
- **UI** — Streamlit
- **Plots** — Matplotlib, Seaborn
