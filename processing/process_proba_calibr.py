import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.compose import make_column_selector
from sklearn.metrics import accuracy_score, classification_report

from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

# === Chemins ===
current_dir = os.getcwd()
base_dir = os.path.dirname(current_dir)
models_dir = os.path.join(base_dir, 'models')

# === Chargement des données ===
df = pd.read_csv(base_dir + "/data/card_transdata.csv")
print("La taille est :", df.shape)

df["fraud"].value_counts()

# === Séparation des features et de la cible ===
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# === Sélection des colonnes numériques et catégorielles ===
num_features = make_column_selector(dtype_include=np.number)
cat_features = make_column_selector(dtype_exclude=np.number)

# === Pipelines de prétraitement ===
numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# === Transformer général ===
preprocessor = ColumnTransformer([
    ('num', numeric_transformer, num_features),
    ('cat', categorical_transformer, cat_features)
])

# === Division des données ===
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# === Appliquer le prétraitement uniquement ===
X_train_preprocessed = preprocessor.fit_transform(X_train)
X_test_preprocessed = preprocessor.transform(X_test)

# === Modèle XGBoost (non calibré au début) ===
xgb_model = XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',
    random_state=42
)

# === Calibration du modèle ===
calibrated_model = CalibratedClassifierCV(estimator=xgb_model, method='sigmoid', cv=5)
calibrated_model.fit(X_train_preprocessed, y_train)

# === Pipeline final avec prétraitement + modèle calibré ===
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', calibrated_model)
])

# === Évaluation ===
y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)[:, 1]

print(f"\n Précision : {accuracy_score(y_test, y_pred):.2f}")
print("\nRapport de classification :\n", classification_report(y_test, y_pred))
print(f"\nProbabilités de fraude (5 premières) : {y_prob[:5]}")

# === Validation croisée ===
scores = cross_val_score(pipeline, X_train, y_train, cv=5)
print(f"\n Précision moyenne en validation croisée : {scores.mean():.2f}")

# === Sauvegarde ===
joblib.dump(pipeline, os.path.join(models_dir, 'xgboost_calibrated_model_gid25.pkl'))
print("\n Modèle calibré sauvegardé.")
