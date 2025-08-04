import os
import joblib
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline , make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score,learning_curve
from sklearn.compose import ColumnTransformer
from sklearn.compose import make_column_selector

from sklearn.metrics import accuracy_score 
from sklearn.metrics import classification_report
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from sklearn.metrics import confusion_matrix, classification_report

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from sklearn.calibration import CalibratedClassifierCV          #Calibrage de pbté

current_dir = os.getcwd()
base_dir = os.path.dirname(current_dir)


df = pd.read_csv(base_dir + "/data/card_transdata.csv")
print("La taille est:",df.shape)
df.head(10)

df["fraud"].value_counts()

# Séparation des features et de la cible
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Identifier les colonnes quantitatives et qualitatives
num_features = make_column_selector(dtype_include=np.number)
cat_features = make_column_selector(dtype_exclude=np.number)

# Exemple de variables numériques et catégorielles
#numeric_features = ['distance_from_home', 'distance_from_last_transaction', 'ratio_to_median_purchase_price']
#categorical_features = ['repeat_retailer', 'used_chip', 'used_pin_number', 'online_order']

# Prétraitement pour les variables numériques (imputation + standardisation)
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())])

# Prétraitement pour les variables catégorielles (imputation + encodage)
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))])

# Application des transformations
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, num_features),
        ('cat', categorical_transformer, cat_features)])

# Création de la pipeline complète (prétraitement + modèle)
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', XGBClassifier(objective='binary:logistic', eval_metric='logloss'))])  # Spécification explicite pour la classification

# Division des données
#X = df.drop('fraud', axis=1)
#y = df['fraud']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Entraînement et évaluation du modèle
pipeline.fit(X_train, y_train)

# Prédiction sur les données de test
y_pred = pipeline.predict(X_test)

# Évaluation des performances
accuracy = accuracy_score(y_test, y_pred)
print(f'La précision du modèle XGBClassifier est : {accuracy:.2f}')

scores = cross_val_score(pipeline, X_train, y_train, cv=5)
#print(f'Cross-validation scores: {scores.mean()}')
print(f'La précision moyenne en validation croisée est : {scores.mean():.2f}')


# Rapport de classification complet
print(classification_report(y_test, y_pred))

# Rapport de probabilité
y_prob = pipeline.predict_proba(X_test)[:, 1]  # Probabilité pour la classe 1 (fraude)

print(f"Probabilité de fraude : {y_prob[:5]}")  # Affiche les 5 premières probabilités


# Chemin du répertoire 'models' (assurez-vous que ce dossier existe déjà)
models_dir = os.path.join(base_dir, 'models')


# Sauvegarder le modèle avec joblib
joblib.dump(pipeline, os.path.join(models_dir, 'xgboost_classif_model_gid25.pkl'))  
#pickle.dump(pipeline,open('xgboost_classif_model_gid25.pkl','wb'))
