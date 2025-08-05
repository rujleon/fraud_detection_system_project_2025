import os
import sys
import joblib
import pandas as pd
from fpdf import FPDF
import streamlit as st
from datetime import datetime

# Chemins de base
current_path = os.getcwd()

base_dir = os.path.dirname(current_path)

# Chargement des données
@st.cache_data
def load_data():
    data_path = os.path.join(base_dir,'fraudulent_bank_transaction_detection/data/card_transdata.csv')
    if not os.path.exists(data_path):
        st.error(f"Fichier de données introuvable à : {data_path}")
        return pd.DataFrame() # Retourne un DataFrame vide en cas d'erreur
    return pd.read_csv(data_path)

# Chargement du modèle
@st.cache_resource
def load_model():
    models_path = os.path.join(base_dir, 'fraudulent_bank_transaction_detection/models/xgboost_calibrated_model_gid25.pkl')
    if not os.path.exists(models_path):
        st.error(f"Fichier du modèle introuvable à : {models_path}")
        return None # Retourne None en cas d'erreur
    return joblib.load(models_path)

# Fonction pour déterminer l'action à partir de la proba
def determine_action(proba_fraude):
    if proba_fraude >= 0.8:
        return "Blocage Automatique"
    elif proba_fraude >= 0.5:
        return "Alerte pour Vérification Manuelle"
    elif proba_fraude >= 0.3:
        return "Notification au Client"
    else:
        return "Transaction Approuvée"

# Fonction de génération du PDF (améliorée)
def generate_pdf(df):
    pdf = FPDF()
    pdf.add_page()

    # --- En-tête personnalisé ---
    pdf.set_font("Arial", "B", 12)
    
    # Nom entreprise (à gauche)
    pdf.cell(100, 10, "SmartSecure Bank", ln=0, align="L")
    
    
    # La date actuelle
    pdf.cell(w=0, h=10, txt=datetime.today().strftime("Date : %d/%m/%Y %H:%M:%S"), ln=True,align="R")

    # Titre centré
    pdf.set_font("Arial", "B", 14)
    pdf.cell(0, 10, "Rapport de Détection de Fraude Bancaire", ln=1, align="C")

    # Sous-titre ou note
    pdf.set_font("Arial", "", 10)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 8, "Document confidentiel à usage interne uniquement", ln=1, align="C")
    pdf.set_text_color(0, 0, 0) # Réinitialiser la couleur du texte

    pdf.ln(10)  # Espacement avant tableau

    # --- Tableau des résultats ---
    # Définir des largeurs de colonne fixes pour un meilleur contrôle visuel
    # Ces largeurs sont ajustées pour correspondre à l'image et assurer la visibilité des textes longs.
    col_widths = {
        'd_home': 15,   # pour la colonne 'distance_from_home'
        'd_ltx': 15,    # pour la colonne 'distance_from_last_transaction'
        'rat_price': 15,# pour la colonne 'ratio_to_median_purchase_price'
        'repeat': 15,   # pour la colonne 'repeat' qui peut être 1/0
        'chip': 15,     # pour la colonne 'chip' qui peut être 1/0
        'pin': 15,      # pour la colonne 'pin' qui peut être 1/0
        'online': 15,   # pour la colonne 'online' qui peut être 1/0
        'predict': 25,  # pour la colonne "Non Frauduleuse" ou "Frauduleuse"
        'pbt_f': 15,    # pour la colonne Probabilité de fraude
        'pbt_nf': 15,   # pour la colonne Probabilité de non-fraude
        'action': 30    # Pour la colonne 'action' qui peut avoir du texte long
    }

    # Hauteur de cellule pour le tableau
    cell_height = 20 

    # En-têtes du tableau
    pdf.set_font("Arial", 'B', 10)
    for col_name in df.columns:
        # Utiliser directement la largeur définie
        pdf.cell(col_widths.get(col_name, 5), cell_height, str(col_name), border=1, align='C')
    pdf.ln()

    # Données du tableau
    pdf.set_font("Arial", 'I', 8)
    for _, row in df.iterrows():
        for col_name, item in row.items():
            # Formater les nombres à virgule flottante si nécessaire
            if isinstance(item, (float, pd.Float64Dtype)):
                text = str(round(item, 4))
            else:
                text = str(item)
            
            # Utiliser la largeur définie pour la colonne
            pdf.cell(col_widths.get(col_name, 5), cell_height, text, border=1, align='C')
        pdf.ln()

    return pdf.output(dest="S").encode("latin-1")

# --- Application Streamlit ---
st.set_page_config(
    page_title="Détection de Fraude Bancaire",
    page_icon="💸",
    layout="centered"
)

st.title("💸 Détection de Fraude Bancaire")
st.markdown("---")

# Formulaire utilisateur
with st.form("fraud_form"):
    st.header("Informations sur la Transaction")
    col1, col2, col3 = st.columns(3)

    with col1:
        distance_from_home = st.number_input("Distance depuis le domicile (km)", value=0.0, min_value=0.0)
        repeat_retailer = st.selectbox("Client régulier du commerçant ?", ["Oui", "Non"])

    with col2:
        distance_from_last_transaction = st.number_input("Distance depuis la dernière transaction (km)", value=0.0, min_value=0.0)
        used_chip = st.selectbox("Paiement par puce (Chip) ?", ["Oui", "Non"])

    with col3:
        ratio_to_median_purchase_price = st.number_input("Ratio au prix d'achat médian", value=0.0, min_value=0.0)
        used_pin_number = st.selectbox("Utilisation du code PIN ?", ["Oui", "Non"])

    online_order = st.selectbox("Commande en ligne ?", ["Oui", "Non"])

    st.markdown("---")
    submit_button = st.form_submit_button("Analyser la Transaction")

# Convertir les réponses "Oui"/"Non" en 1/0
def convert_to_binary(value):
    return 1 if value == "Oui" else 0

# Exécution après soumission du formulaire
if submit_button:
    # Validation basique des entrées
    if distance_from_home <= 0 or distance_from_last_transaction <= 0 or ratio_to_median_purchase_price <= 0:
        st.warning("⚠️ Veuillez entrer des valeurs numériques positives pour les distances et le ratio. ")
    else:
        st.success("✅ Informations soumises. Analyse en cours...")

        # Préparation des données d'entrée
        input_data = pd.DataFrame({
            'distance_from_home': [distance_from_home],
            'distance_from_last_transaction': [distance_from_last_transaction],
            'ratio_to_median_purchase_price': [ratio_to_median_purchase_price],
            'repeat_retailer': [convert_to_binary(repeat_retailer)],
            'used_chip': [convert_to_binary(used_chip)],
            'used_pin_number': [convert_to_binary(used_pin_number)],
            'online_order': [convert_to_binary(online_order)]
        })

        # Chargement et prédiction du modèle
        model = load_model()
        if model is not None:
            prediction = model.predict(input_data)[0]
            proba = model.predict_proba(input_data)[0]
            
            label = "Frauduleuse" if prediction == 1 else "Non Frauduleuse"
            prob_fraude = round(proba[1], 4)
            prob_non_fraude = round(proba[0], 4)
            action = determine_action(prob_fraude)

            st.subheader("📊 Résultat de l'Analyse")

            # Affichage du résultat avec des indicateurs visuels
            if prediction == 1:
                st.error(f"**Statut :** 🛑 {label}")
                st.markdown(f"**Probabilité de Fraude :** `{prob_fraude * 100:.2f}%`")
            else:
                st.success(f"**Statut :** ✅ {label}")
                st.markdown(f"**Probabilité de Fraude :** `{prob_fraude * 100:.2f}%`")
            
            st.markdown(f"**Action Recommandée :** **{action}**")

            # Résultat complet dans un DataFrame pour le PDF et l'affichage
            result_df = input_data.copy()
            result_df['prediction'] = [label]
            result_df['probabilité_fraude'] = [prob_fraude]
            result_df['probabilité_non_fraude'] = [prob_non_fraude]
            result_df['action'] = [action]

            st.markdown("---")
            st.subheader("Détails de la Transaction et de la Prédiction")
            st.dataframe(result_df.style.highlight_max(axis=1, subset=['probabilité_fraude'], color='red')
            .highlight_min(axis=1, subset=['probabilité_non_fraude'], color='lightgreen'))

            # Préparer le DataFrame pour le PDF avec les noms de colonnes requis
            pdf_df = result_df.copy()
            # Renommer les colonnes pour correspondre à l'image
            pdf_df.columns = [
                "d_home", "d_ltx", "rat_price",
                "repeat", "chip", "pin", "online",
                "predict", "pbt_f", "pbt_nf", "action"
            ]
            
            # Formatter les colonnes 'repeat', 'chip', 'pin', 'online' pour le PDF si elles sont 1/0
            # et si on veut "Oui"/"Non" dans le PDF (actuellement elles sont numériques dans le PDF)
            # Si vous voulez garder 0/1 dans le PDF, pas besoin de cette boucle
            for col in ["repeat", "chip", "pin", "online"]:
                pdf_df[col] = pdf_df[col].apply(lambda x: "1" if x == 1 else "0")

            pdf_bytes = generate_pdf(pdf_df)
            st.download_button(
                "📄 Télécharger le Rapport PDF", 
                data=pdf_bytes, 
                file_name=f"rapport_fraude_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf", 
                mime="application/pdf"
            )
        else:
            st.error("Le modèle de détection de fraude n'a pas pu être chargé. Veuillez vérifier le chemin d'accès.")

st.markdown("---")
st.sidebar.title("Informations sur le Dataset")
# Sidebar : afficher dataset original
df = load_data()
if not df.empty:
    if st.sidebar.checkbox("Afficher un extrait du Dataset"):
        st.subheader("Extrait du jeu de données original")
        st.write(df.sample(n=5, random_state=42))
        st.write(df.sample(n=5, random_state=0))
        st.write("Dimensions du dataset:", df.shape)        