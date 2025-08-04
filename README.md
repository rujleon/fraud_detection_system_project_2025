# Fraud Detection Project

This project is focused on building a machine learning model to detect fraudulent banking transactions.  
The dataset includes 1,000,000 transactions with features such as distance from home, chip usage, and online order status.


## Project Objectives

- Identify fraudulent transactions using supervised machine learning techniques.
- Handle data imbalance using SMOTE.
- Evaluate performance using confusion matrix and classification metrics.
- Deploy the final model using Streamlit for real-time prediction.


## Dataset Overview

- Size: 1,000,000 rows, 8 features
- Target variable: `fraud` (0 = legitimate, 1 = fraud)
- Key features:
  - `distance_from_home`
  - `distance_from_last_transaction`
  - `ratio_to_median_purchase_price`
  - `repeat_retailer`
  - `used_chip`
  - `used_pin_number`
  - `online_order`

(Due to data privacy, only a sample dataset is included in the repository.)


## Technologies Used

- Python
- Pandas, NumPy
- Scikit-learn
- XGBoost
- Fpdf
- Streamlit (for deployment)
- Matplotlib / Seaborn (visualizations)


## How to Run the Project

1. Clone the repository


git clone https://github.com/your-username/fraud-detection-project.git
cd fraud-detection-project


2. Set up the environnement

with pip:
pip install -r requirements.txt

3. Run the app
streamlit run src/app.py


Model Performance
Precision: 94.7%

Recall: 91.2%

False Positives: 191

False Negatives: 174

Confusion matrix and ROC curve are available in the notebook and app.


# ------------------------------------------------------------------

La taille est : (1000000, 8)

 Précision : 1.00

Rapport de classification :
               precision    recall  f1-score   support

         0.0       1.00      1.00      1.00    182557
         1.0       0.99      0.99      0.99     17443

    accuracy                           1.00    200000
   macro avg       1.00      0.99      0.99    200000
weighted avg       1.00      1.00      1.00    200000


Probabilités de fraude (5 premières) : [0.00045774 0.00045788 0.0004577  0.00045877 0.0004577 ]

 Précision moyenne en validation croisée : 1.00

 Modèle calibré sauvegardé.
(.venv) ➜  processing 
 *  History restored 

➜  processing 