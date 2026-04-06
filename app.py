import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE

# ──────────────────────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Readmission Prediction",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ──────────────────────────────────────────────────────────────
# CSS
# ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.main { background: #f1f5f9; }

.card {
    background: white;
    border-radius: 14px;
    padding: 22px 24px;
    box-shadow: 0 1px 6px rgba(0,0,0,0.07);
    margin-bottom: 16px;
}
.metric-card {
    background: white;
    border-radius: 12px;
    padding: 18px;
    text-align: center;
    box-shadow: 0 1px 6px rgba(0,0,0,0.07);
    border-top: 4px solid #2563eb;
    height: 100%;
}
.metric-val  { font-size: 2rem; font-weight: 700; color: #1e40af; line-height: 1.1; }
.metric-lbl  { font-size: 0.78rem; color: #64748b; margin-top: 5px; }

.section-title {
    font-size: 1.05rem; font-weight: 700; color: #1e293b;
    border-left: 4px solid #2563eb;
    padding-left: 10px; margin-bottom: 14px;
}
.badge-blue   { background:#dbeafe; color:#1d4ed8; border-radius:20px; padding:3px 10px; font-size:0.75rem; font-weight:600; }
.badge-green  { background:#dcfce7; color:#15803d; border-radius:20px; padding:3px 10px; font-size:0.75rem; font-weight:600; }
.badge-orange { background:#ffedd5; color:#c2410c; border-radius:20px; padding:3px 10px; font-size:0.75rem; font-weight:600; }

.predict-yes { background:#fee2e2; border:1.5px solid #fca5a5; border-radius:12px; padding:20px; text-align:center; }
.predict-no  { background:#dcfce7; border:1.5px solid #86efac; border-radius:12px; padding:20px; text-align:center; }

div[data-testid="stSidebar"] { background: #1e293b !important; }
div[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
div[data-testid="stSidebar"] .stButton > button { background: #2563eb !important; color: white !important; border:none; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────
def map_diag(code):
    try:
        code = str(code)
        if code.startswith('V') or code.startswith('E'): return 'Other'
        c = float(code)
        if 390 <= c <= 459:   return 'Circulatory'
        elif 460 <= c <= 519: return 'Respiratory'
        elif 520 <= c <= 579: return 'Digestive'
        elif 250 <= c <= 251: return 'Diabetes'
        elif 800 <= c <= 999: return 'Injury'
        elif 710 <= c <= 739: return 'Musculoskeletal'
        elif 580 <= c <= 629: return 'Genitourinary'
        elif 140 <= c <= 239: return 'Neoplasms'
        else:                 return 'Other'
    except:
        return 'Other'

@st.cache_data(show_spinner=False)
def load_and_preprocess(file_bytes):
    import io
    df = pd.read_csv(io.BytesIO(file_bytes))
    raw_shape = df.shape
    raw_target = df['readmitted'].value_counts().to_dict()

    df.replace('?', np.nan, inplace=True)
    df['target'] = (df['readmitted'] == '<30').astype(int)
    df.drop(columns=['readmitted'], inplace=True)

    drop_cols = ['encounter_id', 'patient_nbr', 'weight',
                 'payer_code', 'medical_specialty', 'examide', 'citoglipton']
    df.drop(columns=drop_cols, inplace=True, errors='ignore')
    df.dropna(subset=['diag_1', 'diag_2', 'diag_3'], inplace=True)

    age_map = {'[0-10)':5,'[10-20)':15,'[20-30)':25,'[30-40)':35,
               '[40-50)':45,'[50-60)':55,'[60-70)':65,
               '[70-80)':75,'[80-90)':85,'[90-100)':95}
    df['age'] = df['age'].map(age_map)

    for col in ['diag_1','diag_2','diag_3']:
        df[col] = df[col].apply(map_diag)

    le = LabelEncoder()
    for col in df.select_dtypes(include='object').columns:
        df[col] = le.fit_transform(df[col].astype(str))

    return df, raw_shape, raw_target

@st.cache_data(show_spinner=False)
def prepare_data(_df):
    X = _df.drop(columns=['target'])
    y = _df['target']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train_bal)
    X_test_sc  = scaler.transform(X_test)
    return X_train_bal, X_test, X_train_sc, X_test_sc, y_train_bal, y_test, scaler

@st.cache_resource(show_spinner=False)
def train_models(_X_train_bal, _X_test, _X_train_sc, _X_test_sc, _y_train_bal, _y_test):
    # Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(_X_train_sc, _y_train_bal)
    lr_preds = lr.predict(_X_test_sc)
    lr_acc   = accuracy_score(_y_test, lr_preds)
    lr_cv    = cross_val_score(lr, _X_train_sc, _y_train_bal, cv=5, scoring='accuracy')

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(_X_train_bal, _y_train_bal)
    rf_preds = rf.predict(_X_test)
    rf_acc   = accuracy_score(_y_test, rf_preds)
    rf_cv    = cross_val_score(rf, _X_train_bal, _y_train_bal, cv=5, scoring='accuracy')

    return (lr, rf, lr_preds, rf_preds,
            lr_acc, rf_acc, lr_cv, rf_cv)

def plot_cm(y_true, preds, title, cmap):
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    cm = confusion_matrix(y_true, preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, ax=ax,
                xticklabels=['Not Readmit', 'Readmit'],
                yticklabels=['Not Readmit', 'Readmit'],
                linewidths=0.5, cbar=False)
    ax.set_title(title, fontweight='bold', fontsize=11)
    ax.set_ylabel('Actual', fontsize=9)
    ax.set_xlabel('Predicted', fontsize=9)
    plt.tight_layout()
    return fig


# ──────────────────────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏥 Readmission App")
    st.markdown("---")
    uploaded = st.file_uploader("📂 Upload READMISSIONDATASET.csv", type=["csv"])
    st.markdown("---")
    st.markdown("### Navigation")
    page = st.radio("Go to", [
        "🏠 Home",
        "📊 Data Overview",
        "🔧 Preprocessing",
        "🤖 Train Models",
        "🎛️ GridSearchCV Tuning",
        "📈 Evaluation",
        "🔮 Predict Patient"
    ], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("<small>Built with Scikit-learn + Streamlit</small>", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# HOME
# ──────────────────────────────────────────────────────────────
if page == "🏠 Home":
    st.markdown("# 🏥 Hospital Readmission Prediction")
    st.markdown("### Diabetes 130-US Hospitals Dataset")
    st.markdown("---")

    c1, c2, c3 = st.columns(3)
    for col, icon, title, desc in zip(
        [c1, c2, c3],
        ["🎯", "🗃️", "⚙️"],
        ["Objective", "Dataset", "Approach"],
        [
            "Predict if a diabetic patient will be readmitted within **30 days** of discharge.",
            "**101,766** hospital records from **130 US hospitals** (1999–2008), with **50 features**.",
            "Preprocessing → Logistic Regression → Random Forest → GridSearchCV Tuning"
        ]
    ):
        col.markdown(f"""
        <div class="card">
            <div style="font-size:2rem">{icon}</div>
            <div style="font-weight:700;font-size:1rem;margin:8px 0 6px">{title}</div>
            <div style="font-size:0.85rem;color:#475569">{desc}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("### 📋 Pipeline Steps")
    steps = [
        ("1", "Load Dataset", "Read CSV with Pandas", "#2563eb"),
        ("2", "Preprocessing", "Missing values, Label Encoding, StandardScaler, SMOTE", "#7c3aed"),
        ("3", "Logistic Regression", "Baseline classification model", "#0891b2"),
        ("4", "Random Forest", "Ensemble model with 100 trees", "#059669"),
        ("5", "GridSearchCV", "Hyperparameter tuning with 5-fold CV", "#d97706"),
        ("6", "Evaluation", "Accuracy, Confusion Matrix, Classification Report", "#dc2626"),
    ]
    cols = st.columns(6)
    for col, (num, title, desc, color) in zip(cols, steps):
        col.markdown(f"""
        <div style="background:white; border-radius:12px; padding:14px 10px;
                    text-align:center; box-shadow:0 1px 6px rgba(0,0,0,0.07);
                    border-top: 4px solid {color}">
            <div style="background:{color};color:white;border-radius:50%;
                        width:28px;height:28px;display:flex;align-items:center;
                        justify-content:center;margin:0 auto 8px;font-weight:700;font-size:0.9rem">{num}</div>
            <div style="font-weight:700;font-size:0.82rem;margin-bottom:4px">{title}</div>
            <div style="font-size:0.72rem;color:#64748b">{desc}</div>
        </div>""", unsafe_allow_html=True)

    if not uploaded:
        st.markdown("---")
        st.info("👈 Upload **READMISSIONDATASET.csv** from the sidebar to begin.")

# ──────────────────────────────────────────────────────────────
# LOAD DATA (shared across pages)
# ──────────────────────────────────────────────────────────────
if uploaded and page != "🏠 Home":
    file_bytes = uploaded.read()
    with st.spinner("Loading and preprocessing..."):
        df, raw_shape, raw_target = load_and_preprocess(file_bytes)
        X_train_bal, X_test, X_train_sc, X_test_sc, y_train_bal, y_test, scaler = prepare_data(df)

    # ────────── DATA OVERVIEW ──────────
    if page == "📊 Data Overview":
        st.markdown("# 📊 Data Overview")

        c1,c2,c3,c4 = st.columns(4)
        for col, lbl, val in zip(
            [c1,c2,c3,c4],
            ["Total Rows","Total Columns","Readmitted <30d","Not Readmitted"],
            [f"{raw_shape[0]:,}", str(raw_shape[1]),
             f"{raw_target.get('<30',0):,}",
             f"{raw_target.get('NO',0):,}"]
        ):
            col.markdown(f"""<div class="metric-card">
                <div class="metric-val">{val}</div>
                <div class="metric-lbl">{lbl}</div></div>""", unsafe_allow_html=True)

        st.markdown("---")
        import io
        raw_df = pd.read_csv(io.BytesIO(file_bytes))
        st.markdown('<div class="section-title">Raw Data Preview</div>', unsafe_allow_html=True)
        st.dataframe(raw_df.head(10), use_container_width=True)

        st.markdown('<div class="section-title">Target Distribution</div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            cats = pd.Series(raw_target)
            colors = ['#2563eb', '#16a34a', '#dc2626']
            ax.bar(cats.index, cats.values, color=colors[:len(cats)], edgecolor='white', linewidth=1.5)
            for i, v in enumerate(cats.values):
                ax.text(i, v + 200, f'{v:,}', ha='center', fontweight='bold', fontsize=10)
            ax.set_title('Readmission Categories', fontweight='bold')
            ax.set_ylabel('Count')
            plt.tight_layout()
            st.pyplot(fig); plt.close()
        with col2:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            no_readmit = sum(v for k,v in raw_target.items() if k != '<30')
            readmit    = raw_target.get('<30', 0)
            ax.pie([no_readmit, readmit],
                   labels=['Not Readmitted\nwithin 30d', 'Readmitted\n<30d'],
                   autopct='%1.1f%%', colors=['#93c5fd','#1d4ed8'],
                   wedgeprops={'edgecolor':'white','linewidth':2},
                   startangle=90)
            ax.set_title('Binary Target Split', fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig); plt.close()

        st.markdown('<div class="section-title">Feature Distribution</div>', unsafe_allow_html=True)
        num_features = ['time_in_hospital','num_lab_procedures','num_medications',
                        'number_diagnoses','number_inpatient','number_outpatient']
        avail = [f for f in num_features if f in raw_df.columns]
        fig, axes = plt.subplots(2, 3, figsize=(13, 6))
        axes = axes.flatten()
        colors_hist = ['#3b82f6','#8b5cf6','#10b981','#f59e0b','#ef4444','#06b6d4']
        for i, (feat, color) in enumerate(zip(avail, colors_hist)):
            raw_df[feat].hist(ax=axes[i], bins=20, color=color, edgecolor='white')
            axes[i].set_title(feat.replace('_',' ').title(), fontweight='bold', fontsize=10)
        plt.suptitle('Key Feature Distributions', fontsize=13, fontweight='bold', y=1.01)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    # ────────── PREPROCESSING ──────────
    elif page == "🔧 Preprocessing":
        st.markdown("# 🔧 Preprocessing")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="section-title">Missing Values (before cleaning)</div>', unsafe_allow_html=True)
            import io
            raw_df = pd.read_csv(io.BytesIO(file_bytes)).replace('?', np.nan)
            missing = raw_df.isnull().sum()
            missing = missing[missing > 0].sort_values(ascending=False)
            fig, ax = plt.subplots(figsize=(5.5, 3.5))
            missing.plot(kind='bar', ax=ax, color='#ef4444', edgecolor='white')
            ax.set_title('Missing Values per Column', fontweight='bold')
            ax.tick_params(axis='x', rotation=45)
            ax.set_ylabel('Count')
            plt.tight_layout()
            st.pyplot(fig); plt.close()

        with col2:
            st.markdown('<div class="section-title">Steps Applied</div>', unsafe_allow_html=True)
            for step in [
                ("🔄", "Replace '?' with NaN"),
                ("🗑️", "Drop high-missing columns (weight, payer_code, medical_specialty)"),
                ("🗑️", "Drop ID columns (encounter_id, patient_nbr)"),
                ("🩺", "Map ICD-9 diagnosis codes → 9 disease categories"),
                ("🔢", "Map age groups → numeric midpoints"),
                ("🏷️", "Label Encoding on all categorical columns"),
                ("⚖️", "SMOTE to balance class imbalance"),
                ("📏", "StandardScaler for feature scaling"),
            ]:
                st.markdown(f"**{step[0]}** {step[1]}")

        st.markdown("---")
        st.markdown('<div class="section-title">Class Balance — Before vs After SMOTE</div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        before_counts = pd.Series(y_test).value_counts().sort_index()
        after_counts  = pd.Series(y_train_bal).value_counts().sort_index()
        for col, counts, title, clrs in zip(
            [col1, col2],
            [before_counts, after_counts],
            ['Before SMOTE (Test Set)', 'After SMOTE (Balanced Train Set)'],
            [['#93c5fd','#ef4444'], ['#86efac','#16a34a']]
        ):
            fig, ax = plt.subplots(figsize=(4.5, 3))
            ax.bar(['Not Readmitted','Readmitted'], counts.values,
                   color=clrs, edgecolor='white', linewidth=1.5)
            for i, v in enumerate(counts.values):
                ax.text(i, v + 100, f'{v:,}', ha='center', fontweight='bold')
            ax.set_title(title, fontweight='bold')
            ax.set_ylabel('Count')
            plt.tight_layout()
            col.pyplot(fig); plt.close()

        st.markdown("---")
        c1,c2,c3 = st.columns(3)
        c1.markdown(f"""<div class="metric-card">
            <div class="metric-val">{df.shape[0]:,}</div>
            <div class="metric-lbl">Rows after cleaning</div></div>""", unsafe_allow_html=True)
        c2.markdown(f"""<div class="metric-card">
            <div class="metric-val">{df.shape[1]-1}</div>
            <div class="metric-lbl">Features</div></div>""", unsafe_allow_html=True)
        c3.markdown(f"""<div class="metric-card">
            <div class="metric-val">{df['target'].mean()*100:.1f}%</div>
            <div class="metric-lbl">Readmission Rate</div></div>""", unsafe_allow_html=True)

    # ────────── TRAIN MODELS ──────────
    elif page == "🤖 Train Models":
        st.markdown("# 🤖 Train Models")
        with st.spinner("Training Logistic Regression & Random Forest..."):
            lr, rf, lr_preds, rf_preds, lr_acc, rf_acc, lr_cv, rf_cv = train_models(
                X_train_bal, X_test, X_train_sc, X_test_sc, y_train_bal, y_test)

        st.session_state.update({
            'lr':lr,'rf':rf,'lr_preds':lr_preds,'rf_preds':rf_preds,
            'lr_acc':lr_acc,'rf_acc':rf_acc,'lr_cv':lr_cv,'rf_cv':rf_cv,
            'X_test':X_test,'X_test_sc':X_test_sc,'y_test':y_test,'scaler':scaler
        })

        col1, col2 = st.columns(2)
        for col, name, acc, cv, color, badge in zip(
            [col1, col2],
            ['Logistic Regression','Random Forest'],
            [lr_acc, rf_acc],
            [lr_cv, rf_cv],
            ['#2563eb','#16a34a'],
            ['badge-blue','badge-green']
        ):
            col.markdown(f"""
            <div class="card" style="border-top:4px solid {color}">
                <div style="display:flex;justify-content:space-between;align-items:center">
                    <span style="font-weight:700;font-size:1rem">{name}</span>
                    <span class="{badge}">Supervised Learning</span>
                </div>
                <div style="font-size:2.5rem;font-weight:700;color:{color};margin:10px 0">{acc*100:.2f}%</div>
                <div style="font-size:0.85rem;color:#64748b">Test Accuracy</div>
                <hr style="margin:12px 0">
                <div style="font-size:0.85rem">
                    5-Fold CV Mean: <b>{cv.mean()*100:.2f}%</b> &nbsp;±&nbsp; {cv.std()*100:.2f}%
                </div>
            </div>""", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown('<div class="section-title">Cross Validation Scores per Fold</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(9, 4))
        x = np.arange(5)
        bars1 = ax.bar(x-0.2, lr_cv*100, 0.35, label='Logistic Regression',
                       color='#2563eb', edgecolor='white')
        bars2 = ax.bar(x+0.2, rf_cv*100, 0.35, label='Random Forest',
                       color='#16a34a', edgecolor='white')
        ax.set_xticks(x)
        ax.set_xticklabels([f'Fold {i+1}' for i in range(5)])
        ax.set_ylabel('Accuracy (%)')
        ax.set_title('5-Fold Cross Validation', fontweight='bold')
        ax.legend()
        ax.set_ylim(0, 105)
        for bar in [*bars1, *bars2]:
            ax.text(bar.get_x()+bar.get_width()/2,
                    bar.get_height()+0.3,
                    f'{bar.get_height():.1f}', ha='center', fontsize=8, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    # ────────── GRIDSEARCHCV ──────────
    elif page == "🎛️ GridSearchCV Tuning":
        st.markdown("# 🎛️ GridSearchCV Hyperparameter Tuning")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Logistic Regression — Param Grid**")
            lr_c      = st.multiselect("C values", [0.01, 0.1, 1, 10], default=[0.1, 1, 10])
            lr_solver = st.multiselect("Solvers", ["lbfgs","liblinear"], default=["lbfgs","liblinear"])
        with col2:
            st.markdown("**Random Forest — Param Grid**")
            rf_n   = st.multiselect("n_estimators", [50,100,200], default=[100,200])
            rf_dep = st.multiselect("max_depth", [8,12,20], default=[8,12])

        if st.button("▶ Run GridSearchCV", type="primary", use_container_width=True):
            if not lr_c or not lr_solver or not rf_n or not rf_dep:
                st.error("Please select at least one option for each parameter.")
            else:
                with st.spinner("Tuning Logistic Regression..."):
                    lr_grid = GridSearchCV(
                        LogisticRegression(max_iter=1000, random_state=42),
                        param_grid={'C':lr_c,'solver':lr_solver},
                        cv=5, scoring='accuracy', n_jobs=-1)
                    lr_grid.fit(X_train_sc, y_train_bal)
                    best_lr_preds = lr_grid.best_estimator_.predict(X_test_sc)
                    best_lr_acc   = accuracy_score(y_test, best_lr_preds)

                with st.spinner("Tuning Random Forest..."):
                    rf_grid = GridSearchCV(
                        RandomForestClassifier(random_state=42, n_jobs=-1),
                        param_grid={'n_estimators':rf_n,'max_depth':rf_dep},
                        cv=5, scoring='accuracy', n_jobs=-1)
                    rf_grid.fit(X_train_bal, y_train_bal)
                    best_rf_preds = rf_grid.best_estimator_.predict(X_test)
                    best_rf_acc   = accuracy_score(y_test, best_rf_preds)

                st.session_state.update({
                    'best_lr_preds':best_lr_preds,'best_rf_preds':best_rf_preds,
                    'best_lr_acc':best_lr_acc,'best_rf_acc':best_rf_acc,
                    'lr_grid':lr_grid,'rf_grid':rf_grid
                })
                st.success("GridSearchCV complete!")

                col1, col2 = st.columns(2)
                col1.markdown(f"""<div class="card" style="border-top:4px solid #2563eb">
                    <b>Logistic Regression</b><br>
                    🏆 Best Params: <code>{lr_grid.best_params_}</code><br>
                    📈 Best CV Score: <b>{lr_grid.best_score_*100:.2f}%</b><br>
                    🎯 Test Accuracy: <b>{best_lr_acc*100:.2f}%</b>
                </div>""", unsafe_allow_html=True)
                col2.markdown(f"""<div class="card" style="border-top:4px solid #16a34a">
                    <b>Random Forest</b><br>
                    🏆 Best Params: <code>{rf_grid.best_params_}</code><br>
                    📈 Best CV Score: <b>{rf_grid.best_score_*100:.2f}%</b><br>
                    🎯 Test Accuracy: <b>{best_rf_acc*100:.2f}%</b>
                </div>""", unsafe_allow_html=True)

                # Comparison chart
                lr_default = st.session_state.get('lr_acc', 0)
                rf_default = st.session_state.get('rf_acc', 0)
                fig, ax = plt.subplots(figsize=(9, 4))
                names  = ['LR\nDefault','LR\nTuned','RF\nDefault','RF\nTuned']
                vals   = [lr_default*100, best_lr_acc*100, rf_default*100, best_rf_acc*100]
                clrs   = ['#93c5fd','#1d4ed8','#86efac','#15803d']
                bars   = ax.bar(names, vals, color=clrs, edgecolor='white', linewidth=1.5, width=0.5)
                for b, v in zip(bars, vals):
                    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.3,
                            f'{v:.2f}%', ha='center', fontweight='bold', fontsize=11)
                ax.set_ylim(0,105)
                ax.set_ylabel('Accuracy (%)')
                ax.set_title('Default vs Tuned Model Accuracy', fontweight='bold')
                plt.tight_layout()
                st.pyplot(fig); plt.close()
        else:
            st.info("Configure the parameter grids above and click **Run GridSearchCV**.")

    # ────────── EVALUATION ──────────
    elif page == "📈 Evaluation":
        st.markdown("# 📈 Model Evaluation")

        if 'lr_preds' not in st.session_state:
            st.warning("Please go to **Train Models** first.")
        else:
            use_tuned = st.toggle("Use tuned model results", value=False)
            lr_p = st.session_state.get('best_lr_preds' if use_tuned else 'lr_preds')
            rf_p = st.session_state.get('best_rf_preds' if use_tuned else 'rf_preds')
            y_t  = st.session_state['y_test']

            if use_tuned and lr_p is None:
                st.warning("Run GridSearchCV tuning first.")
            else:
                lr_acc_show = accuracy_score(y_t, lr_p)
                rf_acc_show = accuracy_score(y_t, rf_p)

                col1,col2 = st.columns(2)
                col1.markdown(f"""<div class="metric-card" style="border-top-color:#2563eb">
                    <div class="metric-val">{lr_acc_show*100:.2f}%</div>
                    <div class="metric-lbl">Logistic Regression Accuracy<br>{'(Tuned)' if use_tuned else '(Default)'}</div>
                </div>""", unsafe_allow_html=True)
                col2.markdown(f"""<div class="metric-card" style="border-top-color:#16a34a">
                    <div class="metric-val">{rf_acc_show*100:.2f}%</div>
                    <div class="metric-lbl">Random Forest Accuracy<br>{'(Tuned)' if use_tuned else '(Default)'}</div>
                </div>""", unsafe_allow_html=True)

                st.markdown("---")
                st.markdown('<div class="section-title">Confusion Matrices</div>', unsafe_allow_html=True)
                col1, col2 = st.columns(2)
                col1.pyplot(plot_cm(y_t, lr_p, 'Logistic Regression', 'Blues'))
                col2.pyplot(plot_cm(y_t, rf_p, 'Random Forest', 'Greens'))
                plt.close('all')

                st.markdown("---")
                st.markdown('<div class="section-title">Classification Reports</div>', unsafe_allow_html=True)
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Logistic Regression**")
                    rep = classification_report(y_t, lr_p,
                        target_names=['Not Readmitted','Readmitted'], output_dict=True)
                    st.dataframe(pd.DataFrame(rep).T.round(3), use_container_width=True)
                with col2:
                    st.markdown("**Random Forest**")
                    rep = classification_report(y_t, rf_p,
                        target_names=['Not Readmitted','Readmitted'], output_dict=True)
                    st.dataframe(pd.DataFrame(rep).T.round(3), use_container_width=True)

                st.markdown("---")
                st.markdown('<div class="section-title">Sample Predictions (First 15 Patients)</div>', unsafe_allow_html=True)
                results_df = pd.DataFrame({
                    'Actual':     y_t.values[:15],
                    'LR Pred':    lr_p[:15],
                    'RF Pred':    rf_p[:15]
                })
                lmap = {0:'Not Readmitted', 1:'Readmitted'}
                results_df['Actual Label'] = results_df['Actual'].map(lmap)
                results_df['LR Label']     = results_df['LR Pred'].map(lmap)
                results_df['RF Label']     = results_df['RF Pred'].map(lmap)
                results_df['LR Correct']   = results_df['Actual'] == results_df['LR Pred']
                results_df['RF Correct']   = results_df['Actual'] == results_df['RF Pred']
                st.dataframe(results_df[['Actual Label','LR Label','RF Label',
                                          'LR Correct','RF Correct']],
                             use_container_width=True)

    # ────────── PREDICT ──────────
    elif page == "🔮 Predict Patient":
        st.markdown("# 🔮 Predict Patient Readmission")

        if 'rf' not in st.session_state:
            st.warning("Please go to **Train Models** first.")
        else:
            st.markdown("Enter patient details below to get a readmission prediction.")
            st.markdown("---")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown("**Patient Info**")
                age = st.select_slider("Age Group",
                    options=[5,15,25,35,45,55,65,75,85,95],
                    value=65,
                    format_func=lambda x: f"{x-4}–{x+4} yrs")
                time_in_hospital  = st.slider("Time in Hospital (days)", 1, 14, 4)
                num_medications   = st.slider("Number of Medications", 1, 81, 15)
            with col2:
                st.markdown("**Lab & Procedures**")
                num_lab_procedures = st.slider("Lab Procedures", 1, 132, 44)
                num_procedures     = st.slider("Procedures Performed", 0, 6, 1)
                number_diagnoses   = st.slider("Number of Diagnoses", 1, 16, 7)
            with col3:
                st.markdown("**Prior Visits**")
                number_inpatient  = st.slider("Prior Inpatient Visits", 0, 21, 0)
                number_outpatient = st.slider("Prior Outpatient Visits", 0, 42, 0)
                number_emergency  = st.slider("Prior Emergency Visits", 0, 76, 0)

            st.markdown("---")
            if st.button("🔮 Predict Now", type="primary", use_container_width=True):
                X_test_df = st.session_state['X_test']
                sample = X_test_df.median().to_dict()
                sample.update({
                    'age': age,
                    'time_in_hospital': time_in_hospital,
                    'num_medications': num_medications,
                    'num_lab_procedures': num_lab_procedures,
                    'num_procedures': num_procedures,
                    'number_diagnoses': number_diagnoses,
                    'number_inpatient': number_inpatient,
                    'number_outpatient': number_outpatient,
                    'number_emergency': number_emergency
                })
                sample_df = pd.DataFrame([sample])

                rf_pred = st.session_state['rf'].predict(sample_df)[0]
                rf_prob = st.session_state['rf'].predict_proba(sample_df)[0]

                # LR prediction
                sc = st.session_state['scaler']
                sample_sc = sc.transform(sample_df)
                lr_pred = st.session_state['lr'].predict(sample_sc)[0]
                lr_prob = st.session_state['lr'].predict_proba(sample_sc)[0]

                st.markdown("### Prediction Result")
                col1, col2, col3 = st.columns([2, 2, 3])

                with col1:
                    if rf_pred == 1:
                        st.markdown("""<div class="predict-yes">
                            <div style="font-size:2.5rem">⚠️</div>
                            <div style="font-weight:700;font-size:1.1rem;color:#991b1b;margin-top:6px">
                                READMITTED
                            </div>
                            <div style="font-size:0.8rem;color:#b91c1c">within 30 days</div>
                        </div>""", unsafe_allow_html=True)
                    else:
                        st.markdown("""<div class="predict-no">
                            <div style="font-size:2.5rem">✅</div>
                            <div style="font-weight:700;font-size:1.1rem;color:#166534;margin-top:6px">
                                NOT READMITTED
                            </div>
                            <div style="font-size:0.8rem;color:#15803d">within 30 days</div>
                        </div>""", unsafe_allow_html=True)

                with col2:
                    st.metric("RF Readmission Probability", f"{rf_prob[1]*100:.1f}%")
                    st.metric("LR Readmission Probability", f"{lr_prob[1]*100:.1f}%")
                    st.metric("RF Prediction", "Readmitted" if rf_pred==1 else "Not Readmitted")
                    st.metric("LR Prediction", "Readmitted" if lr_pred==1 else "Not Readmitted")

                with col3:
                    fig, ax = plt.subplots(figsize=(5, 3.5))
                    models_pred = ['LR\nNot Readmit','LR\nReadmit','RF\nNot Readmit','RF\nReadmit']
                    probs_pred  = [lr_prob[0]*100, lr_prob[1]*100, rf_prob[0]*100, rf_prob[1]*100]
                    clrs_pred   = ['#86efac','#fca5a5','#86efac','#fca5a5']
                    bars = ax.bar(models_pred, probs_pred, color=clrs_pred, edgecolor='white', linewidth=1.5)
                    for b, v in zip(bars, probs_pred):
                        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.5,
                                f'{v:.1f}%', ha='center', fontweight='bold', fontsize=10)
                    ax.set_ylim(0, 115)
                    ax.set_ylabel('Probability (%)')
                    ax.set_title('Prediction Probabilities', fontweight='bold')
                    plt.tight_layout()
                    st.pyplot(fig); plt.close()

elif page != "🏠 Home":
    st.info("👈 Upload **READMISSIONDATASET.csv** from the sidebar to continue.")
