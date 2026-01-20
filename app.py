import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import time

# =====================================================
# ⚙️ Configuration & constantes
# =====================================================
ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "12345"

EXPECTED_COLUMNS = [
    "ProcessName", "Source", "Task", "Keyword", "UserName",
    "Computer", "Opcode", "Level", "LogName"
]

POSSIBLE_TIME_COLUMNS = [
    "TimeCreated", "Timestamp", "@timestamp", "EventTime", "CreationTime",
    "TimeGenerated", "Date", "time", "LogDate"
]

POSSIBLE_ID_COLUMNS = ["EventID", "Event Id", "Id", "Event_ID", "EventCode"]

EVENT_ID_TYPES = {
    4624: ["Connexion réussie"], 4625: ["Échec de connexion"], 4648: ["Connexion avec informations d'identification explicites"],
    4768: ["Demande de TGT Kerberos"], 4769: ["Demande de TGS Kerberos"], 4771: ["Échec Kerberos pre-auth"],
    4776: ["Authentification NTLM"], 4720: ["Création de compte"], 4722: ["Activation de compte"],
    4723: ["Changement de mot de passe"], 4724: ["Réinitialisation du mot de passe"], 4725: ["Désactivation de compte"],
    4726: ["Suppression de compte"], 4740: ["Compte verrouillé"], 4672: ["Privilèges spéciaux attribués"],
    4728: ["Ajout à un groupe global"], 4732: ["Ajout à un groupe local"], 4735: ["Modification d'un groupe"],
    4738: ["Attributs de compte modifiés"], 4741: ["Création d'un groupe local"], 4756: ["Ajout à un groupe universel"],
    1102: ["Journal d'audit effacé"], 7045: ["Nouveau service installé"],
}

LOGIN_EVENT_IDS = {4624, 4768, 4769, 4776, 4648}

# =====================================================
# 🧩 Utilitaires de lecture de fichiers
# =====================================================
def _reset_file_pointer(uploaded_file):
    try:
        uploaded_file.seek(0)
    except Exception:
        pass

def read_any_file(uploaded_file) -> pd.DataFrame | None:
    if getattr(uploaded_file, "size", None) == 0:
        st.error("❌ Le fichier est vide.")
        return None

    name = uploaded_file.name.lower()

    # CSV
    if name.endswith(".csv"):
        encodings = ["utf-8", "latin1", "cp1252"]
        for enc in encodings:
            _reset_file_pointer(uploaded_file)
            try:
                df = pd.read_csv(uploaded_file, encoding=enc)
                if df.shape[1] > 0:
                    return df
            except Exception:
                continue
        st.error("❌ Impossible de lire le CSV.")
        return None

    # Excel
    if name.endswith((".xlsx", ".xls")):
        _reset_file_pointer(uploaded_file)
        try:
            return pd.read_excel(uploaded_file)
        except Exception as e:
            st.error(f"❌ Erreur Excel : {e}")
            return None

    # JSON
    if name.endswith(".json"):
        _reset_file_pointer(uploaded_file)
        try:
            return pd.read_json(uploaded_file, lines=False)
        except Exception:
            _reset_file_pointer(uploaded_file)
            try:
                return pd.read_json(uploaded_file, lines=True)
            except Exception as e:
                st.error(f"❌ Erreur JSON : {e}")
                return None

    # TXT / LOG
    if name.endswith((".txt", ".log")):
        encodings = ["utf-8", "latin1", "cp1252"]
        for enc in encodings:
            for sep in ["\t", ",", ";", "|"]:
                _reset_file_pointer(uploaded_file)
                try:
                    df = pd.read_csv(uploaded_file, encoding=enc, sep=sep)
                    if df.shape[1] > 0:
                        return df
                except Exception:
                    continue
        st.error("❌ Impossible de lire le fichier TXT/LOG.")
        return None

    st.error("⚠️ Format non pris en charge.")
    return None

# =====================================================
# 🧭 Préparation des données
# =====================================================
def find_first_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None

def ensure_expected_columns(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    for c in missing:
        df[c] = "Unknown"
    return df

def parse_timestamp_column(df: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    col = find_first_column(df, POSSIBLE_TIME_COLUMNS)
    if col:
        df[col] = pd.to_datetime(df[col], errors='coerce')
    return df, col

def extract_event_id(row, id_col: str | None) -> int | None:
    if id_col is None:
        return None
    val = row.get(id_col, None)
    if pd.isna(val):
        return None
    try:
        return int(val)
    except Exception:
        try:
            return int(str(val).strip())
        except Exception:
            return None

def infer_types_for_row(row: pd.Series, id_col: str | None, time_col: str | None,
                        work_start: time, work_end: time) -> list[str]:
    types: list[str] = []
    eid = extract_event_id(row, id_col)
    if eid in EVENT_ID_TYPES:
        types.extend(EVENT_ID_TYPES[eid])
    if eid in LOGIN_EVENT_IDS and time_col is not None:
        ts = row.get(time_col)
        if pd.notna(ts):
            try:
                h = pd.to_datetime(ts).time()
                if not (work_start <= h < work_end):
                    types.append("Connexion hors horaires de travail")
            except Exception:
                pass
    if eid == 4625:
        types.append("Échec de connexion")
    if not types:
        types = ["Anomalie détectée (modèle) — type non catégorisé"]
    return list(dict.fromkeys(types))

# =====================================================
# 🤖 Modèle & prédiction
# =====================================================
def load_model():
    model_path = os.path.join("models", "best_model_pipeline.pkl")
    if os.path.exists(model_path):
        try:
            return joblib.load(model_path)
        except Exception as e:
            st.error(f"❌ Erreur modèle : {e}")
            return None
    st.error("❌ Modèle introuvable")
    return None

def safe_predict(model, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
    X = df
    try:
        preds = model.predict(X)
    except Exception:
        try:
            cols_inter = [c for c in EXPECTED_COLUMNS if c in df.columns]
            preds = model.predict(df[cols_inter] if cols_inter else df)
        except Exception as e:
            st.error(f"❌ Erreur prédiction : {e}")
            return np.array([]), None
    pred_bin = np.where(preds == -1, 1, 0) if set(np.unique(preds)) == {-1, 1} else np.where(preds == 1, 1, 0)
    return pred_bin, None

# =====================================================
# 📊 Tableau & graphiques
# =====================================================
def build_anomalies_table(df: pd.DataFrame, pred_bin: np.ndarray,
                          id_col: str | None, time_col: str | None,
                          work_start: time, work_end: time) -> pd.DataFrame:
    anomalies_idx = np.where(pred_bin == 1)[0]
    if len(anomalies_idx) == 0:
        return pd.DataFrame()
    subset = df.iloc[anomalies_idx].copy().reset_index()
    types_list, eid_list, time_list, users, hosts = [], [], [], [], []
    for _, row in subset.iterrows():
        types = infer_types_for_row(row, id_col, time_col, work_start, work_end)
        types_list.append("; ".join(types))
        eid_list.append(extract_event_id(row, id_col))
        time_list.append(row.get(time_col) if time_col else None)
        users.append(row.get("UserName"))
        hosts.append(row.get("Computer"))
    table = pd.DataFrame({
        "#": range(1, len(subset)+1),
        "Index": subset["index"],
        "EventID": eid_list,
        "UserName": users,
        "Computer": hosts,
        "Horodatage": time_list,
        "Type d'anomalie": types_list
    })
    return table

def plot_type_distribution(anomaly_table: pd.DataFrame):
    if anomaly_table.empty:
        st.info("Aucune anomalie à visualiser.")
        return
    counts = anomaly_table["Type d'anomalie"].value_counts()
    fig, ax = plt.subplots()
    sns.barplot(x=counts.values, y=counts.index, ax=ax)
    ax.set_xlabel("Nombre d'anomalies")
    ax.set_ylabel("Type d'anomalie")
    st.pyplot(fig)

def plot_top_entities(anomaly_table: pd.DataFrame, col: str, title: str):
    if anomaly_table.empty or col not in anomaly_table:
        return
    top = anomaly_table[col].fillna("Inconnu").value_counts().head(10)
    fig, ax = plt.subplots()
    sns.barplot(x=top.values, y=top.index, ax=ax)
    ax.set_xlabel("Nombre d'anomalies")
    ax.set_ylabel(col)
    ax.set_title(title)
    st.pyplot(fig)

# =====================================================
# 🖥️ UI Streamlit
# =====================================================
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "current_df" not in st.session_state:
    st.session_state.current_df = None
if "predictions" not in st.session_state:
    st.session_state.predictions = None
if "anomaly_table" not in st.session_state:
    st.session_state.anomaly_table = None

def login_screen():
    st.title("🔐 Connexion Administrateur")
    username = st.text_input("Nom d'utilisateur")
    password = st.text_input("Mot de passe", type="password")
    if st.button("Se connecter"):
        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            st.session_state.authenticated = True
            st.success("Connexion réussie ✅")
        else:
            st.error("Nom d'utilisateur ou mot de passe incorrect ❌")

def main_app():
    st.title("🔍 Détection des anomalies — Active Directory (types)")
    st.sidebar.header("Paramètres")
    work_start_h = st.sidebar.number_input("Début horaires (heure)", 0,23,8)
    work_end_h = st.sidebar.number_input("Fin horaires (heure)", 1,24,18)
    work_start = time(hour=work_start_h)
    work_end = time(hour=work_end_h if work_end_h < 24 else 23, minute=59, second=59)
    model = load_model()
    if model is None:
        return

    tab1, tab2, tab3 = st.tabs(["📂 Importer", "📈 Résultats", "📥 Export"])
    with tab1:
        st.subheader("📂 Uploader un fichier (CSV, Excel, JSON, TXT, LOG)")
        uploaded_file = st.file_uploader("Choisir un fichier", type=None)
        if uploaded_file:
            df = read_any_file(uploaded_file)
            if df is not None:
                df, time_col = parse_timestamp_column(df)
                df = ensure_expected_columns(df)
                st.success("✅ Fichier chargé et préparé !")
                st.dataframe(df.head())
                pred_bin, _ = safe_predict(model, df)
                st.session_state.current_df = df
                st.session_state.predictions = pred_bin
                id_col = find_first_column(df, POSSIBLE_ID_COLUMNS)
                table = build_anomalies_table(df, pred_bin, id_col, time_col, work_start, work_end)
                st.session_state.anomaly_table = table
                st.success(f"🔎 {int(pred_bin.sum())} anomalies détectées.")
                if not table.empty:
                    st.dataframe(table)

    with tab2:
        st.subheader("📈 Visualisations des anomalies")
        table = st.session_state.anomaly_table
        if table is None:
            st.info("Importez un fichier et lancez la détection dans l'onglet 'Importer'.")
        elif table.empty:
            st.success("Aucune anomalie détectée ✅")
        else:
            plot_type_distribution(table)
            plot_top_entities(table, "UserName", "Top utilisateurs avec anomalies")
            plot_top_entities(table, "Computer", "Top machines avec anomalies")

    with tab3:
        st.subheader("📥 Export des résultats")
        table = st.session_state.anomaly_table
        if table is None or table.empty:
            st.info("Aucun résultat à exporter pour l'instant.")
        else:
            csv_bytes = table.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Télécharger le tableau des anomalies (CSV)",
                data=csv_bytes,
                file_name="anomalies_types.csv",
                mime="text/csv",
            )

# =====================================================
# 🚀 Lancement UI
# =====================================================
if not st.session_state.authenticated:
    login_screen()
else:
    main_app()
