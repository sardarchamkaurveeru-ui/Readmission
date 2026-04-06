import pandas as pd
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE


# ─────────────────────────────────────────────
# HELPER: Map ICD-9 diagnosis codes to category
# ─────────────────────────────────────────────
def map_diag(code):
    try:
        code = str(code)
        if code.startswith('V') or code.startswith('E'):
            return 'Other'
        c = float(code)
        if 390 <= c <= 459:    return 'Circulatory'
        elif 460 <= c <= 519:  return 'Respiratory'
        elif 520 <= c <= 579:  return 'Digestive'
        elif 250 <= c <= 251:  return 'Diabetes'
        elif 800 <= c <= 999:  return 'Injury'
        elif 710 <= c <= 739:  return 'Musculoskeletal'
        elif 580 <= c <= 629:  return 'Genitourinary'
        elif 140 <= c <= 239:  return 'Neoplasms'
        else:                  return 'Other'
    except:
        return 'Other'


# ─────────────────────────────────────────────
# STEP 1: LOAD
# ─────────────────────────────────────────────
def load_data(path='READMISSIONDATASET.csv'):
    df = pd.read_csv(path)
    print(f"Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


# ─────────────────────────────────────────────
# STEP 2: PREPROCESS
# ─────────────────────────────────────────────
def preprocess(df):
    df = df.copy()

    # Replace '?' with NaN
    df.replace('?', np.nan, inplace=True)

    # Binary target: 1 = readmitted within 30 days
    df['target'] = (df['readmitted'] == '<30').astype(int)
    df.drop(columns=['readmitted'], inplace=True)

    # Drop useless / high-missing columns
    drop_cols = ['encounter_id', 'patient_nbr', 'weight',
                 'payer_code', 'medical_specialty',
                 'examide', 'citoglipton']
    df.drop(columns=drop_cols, inplace=True, errors='ignore')

    # Drop rows with missing diagnosis
    df.dropna(subset=['diag_1', 'diag_2', 'diag_3'], inplace=True)

    # Map age to numeric midpoint
    age_map = {
        '[0-10)': 5,   '[10-20)': 15,  '[20-30)': 25,
        '[30-40)': 35, '[40-50)': 45,  '[50-60)': 55,
        '[60-70)': 65, '[70-80)': 75,  '[80-90)': 85,
        '[90-100)': 95
    }
    df['age'] = df['age'].map(age_map)

    # Simplify diagnosis codes
    for col in ['diag_1', 'diag_2', 'diag_3']:
        df[col] = df[col].apply(map_diag)

    # Label encode all categorical columns
    le = LabelEncoder()
    for col in df.select_dtypes(include='object').columns:
        df[col] = le.fit_transform(df[col].astype(str))

    print(f"After preprocessing: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"Readmission rate: {df['target'].mean()*100:.2f}%")
    return df


# ─────────────────────────────────────────────
# STEP 3: SPLIT + SMOTE + SCALE
# ─────────────────────────────────────────────
def split_scale(df):
    X = df.drop(columns=['target'])
    y = df['target']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # SMOTE for class imbalance
    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

    # Standard scaling
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train_bal)
    X_test_sc  = scaler.transform(X_test)

    print(f"Train: {X_train_bal.shape[0]:,} | Test: {X_test.shape[0]:,} | Features: {X_train_bal.shape[1]}")
    return X_train_bal, X_test, X_train_sc, X_test_sc, y_train_bal, y_test, scaler, X.columns.tolist()


# ─────────────────────────────────────────────
# STEP 4: TRAIN MODELS
# ─────────────────────────────────────────────
def train_models(X_train_bal, X_test, X_train_sc, X_test_sc, y_train_bal, y_test):
    results = {}

    # Logistic Regression
    print("\nTraining Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_sc, y_train_bal)
    lr_preds = lr.predict(X_test_sc)
    lr_acc   = accuracy_score(y_test, lr_preds)
    lr_cv    = cross_val_score(lr, X_train_sc, y_train_bal, cv=5, scoring='accuracy')
    print(f"  Accuracy: {lr_acc*100:.2f}%  |  CV Mean: {lr_cv.mean()*100:.2f}%")

    results['lr'] = {
        'model': lr, 'preds': lr_preds,
        'accuracy': lr_acc, 'cv': lr_cv,
        'report': classification_report(y_test, lr_preds, output_dict=True),
        'cm': confusion_matrix(y_test, lr_preds)
    }

    # Random Forest
    print("\nTraining Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train_bal, y_train_bal)
    rf_preds = rf.predict(X_test)
    rf_acc   = accuracy_score(y_test, rf_preds)
    rf_cv    = cross_val_score(rf, X_train_bal, y_train_bal, cv=5, scoring='accuracy')
    print(f"  Accuracy: {rf_acc*100:.2f}%  |  CV Mean: {rf_cv.mean()*100:.2f}%")

    results['rf'] = {
        'model': rf, 'preds': rf_preds,
        'accuracy': rf_acc, 'cv': rf_cv,
        'report': classification_report(y_test, rf_preds, output_dict=True),
        'cm': confusion_matrix(y_test, rf_preds)
    }

    return results


# ─────────────────────────────────────────────
# STEP 5: GRIDSEARCHCV TUNING
# ─────────────────────────────────────────────
def tune_models(X_train_bal, X_test, X_train_sc, X_test_sc, y_train_bal, y_test):
    tuned = {}

    # LR Grid
    print("\nTuning Logistic Regression...")
    lr_params = {'C': [0.01, 0.1, 1, 10], 'solver': ['lbfgs', 'liblinear']}
    lr_grid = GridSearchCV(
        LogisticRegression(max_iter=1000, random_state=42),
        param_grid=lr_params, cv=5, scoring='accuracy', n_jobs=-1, verbose=0
    )
    lr_grid.fit(X_train_sc, y_train_bal)
    best_lr_preds = lr_grid.best_estimator_.predict(X_test_sc)
    best_lr_acc   = accuracy_score(y_test, best_lr_preds)
    print(f"  Best params: {lr_grid.best_params_}  |  Accuracy: {best_lr_acc*100:.2f}%")

    tuned['lr'] = {
        'model': lr_grid.best_estimator_,
        'best_params': lr_grid.best_params_,
        'best_cv_score': lr_grid.best_score_,
        'preds': best_lr_preds,
        'accuracy': best_lr_acc,
        'cm': confusion_matrix(y_test, best_lr_preds),
        'report': classification_report(y_test, best_lr_preds, output_dict=True)
    }

    # RF Grid
    print("\nTuning Random Forest...")
    rf_params = {
        'n_estimators': [100, 200],
        'max_depth': [8, 12, None],
        'min_samples_leaf': [1, 5]
    }
    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        param_grid=rf_params, cv=5, scoring='accuracy', n_jobs=-1, verbose=0
    )
    rf_grid.fit(X_train_bal, y_train_bal)
    best_rf_preds = rf_grid.best_estimator_.predict(X_test)
    best_rf_acc   = accuracy_score(y_test, best_rf_preds)
    print(f"  Best params: {rf_grid.best_params_}  |  Accuracy: {best_rf_acc*100:.2f}%")

    tuned['rf'] = {
        'model': rf_grid.best_estimator_,
        'best_params': rf_grid.best_params_,
        'best_cv_score': rf_grid.best_score_,
        'preds': best_rf_preds,
        'accuracy': best_rf_acc,
        'cm': confusion_matrix(y_test, best_rf_preds),
        'report': classification_report(y_test, best_rf_preds, output_dict=True)
    }

    return tuned


# ─────────────────────────────────────────────
# STEP 6: SAVE MODELS
# ─────────────────────────────────────────────
def save_all(results, tuned, scaler, feature_names, y_test, X_test):
    os.makedirs('saved_models', exist_ok=True)
    joblib.dump(results['lr']['model'],  'saved_models/lr_default.pkl')
    joblib.dump(results['rf']['model'],  'saved_models/rf_default.pkl')
    joblib.dump(tuned['lr']['model'],    'saved_models/lr_tuned.pkl')
    joblib.dump(tuned['rf']['model'],    'saved_models/rf_tuned.pkl')
    joblib.dump(scaler,                  'saved_models/scaler.pkl')
    joblib.dump(feature_names,           'saved_models/feature_names.pkl')
    joblib.dump(X_test,                  'saved_models/X_test.pkl')
    joblib.dump(y_test,                  'saved_models/y_test.pkl')
    print("\nAll models saved to saved_models/")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == '__main__':
    df_raw = load_data('READMISSIONDATASET.csv')
    df     = preprocess(df_raw)
    X_train_bal, X_test, X_train_sc, X_test_sc, y_train_bal, y_test, scaler, feature_names = split_scale(df)
    results = train_models(X_train_bal, X_test, X_train_sc, X_test_sc, y_train_bal, y_test)
    tuned   = tune_models(X_train_bal, X_test, X_train_sc, X_test_sc, y_train_bal, y_test)
    save_all(results, tuned, scaler, feature_names, y_test, X_test)
    print("\nDone! Run: streamlit run app.py")
