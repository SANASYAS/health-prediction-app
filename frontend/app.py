import sys
import os

sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            ".."
        )
    )
)

import streamlit as st
import pandas as pd
from datetime import date, datetime
import plotly.express as px

from backend.crud import (
    add_patient,
    get_all_patients,
    get_patient_ids,
    get_patient_by_id,
    update_patient,
    delete_patient
)

from backend.validation import validate_patient_data
from backend.prediction import predict_health_risk
from backend.huggingface_api import generate_health_remark


# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Health Prediction App",
    page_icon="🏥",
    layout="wide"
)

# =========================================================
# CUSTOM CSS
# =========================================================
st.markdown("""
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

.block-container {
    padding-top: 1.2rem;
    padding-bottom: 2rem;
    max-width: 100%;
}

html, body, [class*="css"] {
    font-family: "Inter", sans-serif;
    background-color: #f8fafc;
}

.main-title {
    font-size: 2.2rem;
    font-weight: 800;
    color: #ffffff !important;
    margin-bottom: 0.2rem;
}

.main-subtitle {
    color: #dbeafe;
    font-size: 1rem;
    margin-bottom: 0;
}

.hero-card {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 45%, #2563eb 100%);
    border-radius: 22px;
    padding: 28px 30px;
    color: white;
    box-shadow: 0 12px 30px rgba(15, 23, 42, 0.18);
    margin-bottom: 1.4rem;
}

.kpi-card {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 18px;
    padding: 18px 20px;
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
    transition: all 0.25s ease;
    margin-bottom: 10px;
}

.kpi-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 12px 24px rgba(15, 23, 42, 0.10);
}

.kpi-label {
    font-size: 0.95rem;
    color: #64748b;
    font-weight: 600;
    margin-bottom: 6px;
}

.kpi-value {
    font-size: 2rem;
    font-weight: 800;
    color: #0f172a;
    line-height: 1.1;
}

.kpi-chip {
    display: inline-block;
    margin-top: 10px;
    padding: 6px 10px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 700;
}

.chip-blue { background: #dbeafe; color: #1d4ed8; }
.chip-green { background: #dcfce7; color: #15803d; }
.chip-red { background: #fee2e2; color: #dc2626; }
.chip-yellow { background: #fef3c7; color: #b45309; }
.chip-purple { background: #ede9fe; color: #7c3aed; }

.section-card {
    background: white;
    border: 1px solid #e5e7eb;
    border-radius: 20px;
    padding: 18px;
    box-shadow: 0 8px 18px rgba(15, 23, 42, 0.05);
    margin-bottom: 18px;
}

.section-title {
    font-size: 1.1rem;
    font-weight: 800;
    color: #0f172a;
    margin-bottom: 14px;
}

.detail-panel {
    background-color: #f8fafc;
    border-left: 4px solid #2563eb;
    padding: 12px 14px;
    border-radius: 8px;
    margin-top: 5px;
}

.detail-panel h4 {
    margin: 0 0 4px 0 !important;
    color: #0f172a !important;
    font-size: 1.15rem !important;
    font-weight: 700 !important;
}

.detail-panel p {
    margin: 0 !important;
    color: #334155 !important;
    font-size: 0.92rem !important;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    background: #f8fafc;
    padding: 8px;
    border-radius: 14px;
    border: 1px solid #e2e8f0;
}

.stTabs [data-baseweb="tab"] {
    height: 52px;
    border-radius: 12px;
    padding-left: 18px;
    padding-right: 18px;
    color: #334155;
    font-weight: 700;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #2563eb, #1d4ed8);
    color: white !important;
}

div[data-testid="stDataFrame"] {
    border-radius: 16px;
    overflow: hidden;
}

.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button {
    width: 100%;
    border-radius: 12px;
    height: 46px;
    border: none;
    font-weight: 700;
    background: linear-gradient(135deg, #2563eb, #1d4ed8);
    color: white;
}

.stButton > button:hover,
.stDownloadButton > button:hover,
.stFormSubmitButton > button:hover {
    background: linear-gradient(135deg, #1d4ed8, #1e40af);
    color: white;
}

div[data-testid="stMetric"] {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    padding: 18px;
    border-radius: 18px;
    box-shadow: 0 8px 18px rgba(15, 23, 42, 0.05);
}

div[data-testid="stMetricLabel"] {
    color: #64748b;
    font-weight: 700;
}

div[data-testid="stMetricValue"] {
    color: #0f172a;
    font-size: 2rem;
    font-weight: 800;
}

.form-card {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 20px;
    padding: 20px;
    box-shadow: 0 8px 18px rgba(15, 23, 42, 0.05);
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# HELPERS
# =========================================================
MIN_DOB = date(1900, 1, 1)
MAX_DOB = date.today()


def load_patients():
    try:
        return get_all_patients()
    except Exception as e:
        st.error(f"Unable to load patient records: {e}")
        return []


def build_patient_dataframe(patients):
    return pd.DataFrame(
        patients,
        columns=[
            "ID",
            "Full Name",
            "DOB",
            "Email",
            "Glucose",
            "Haemoglobin",
            "Cholesterol",
            "Prediction",
            "Remarks"
        ]
    )


def metric_card(title, value, chip_text, chip_class):
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{title}</div>
            <div class="kpi-value">{value}</div>
            <span class="kpi-chip {chip_class}">{chip_text}</span>
        </div>
        """,
        unsafe_allow_html=True
    )



# =========================================================
# TOP BANNER
# =========================================================
st.markdown(
    """
    <div class="hero-card">
        <div class="main-title">🏥 Health Prediction Application</div>
        <div class="main-subtitle">AI-powered healthcare prediction, patient management, and analytics dashboard.</div>
    </div>
    """,
    unsafe_allow_html=True
)


global_patients_pool = load_patients()

# =========================================================
# TABS
# =========================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏠 Dashboard",
    "➕ Add Patient",
    "👥 View Patients",
    "✏️ Update Patient",
    "🗑️ Delete Patient"
])

# =========================================================
# DASHBOARD
# =========================================================
with tab1:
    total_patients = len(global_patients_pool)

    healthy_count = 0
    diabetes_count = 0
    anaemia_count = 0
    cholesterol_count = 0

    for patient in global_patients_pool:
        prediction = str(patient[7])

        if prediction == "Healthy":
            healthy_count += 1
        if "Diabetes Risk" in prediction:
            diabetes_count += 1
        if "Anaemia Risk" in prediction:
            anaemia_count += 1
        if "High Cholesterol Risk" in prediction:
            cholesterol_count += 1


    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:
        metric_card("👥 Total Patients", total_patients, "Live records", "chip-blue")
    with c2:
        metric_card("💚 Healthy", healthy_count, "Stable", "chip-green")
    with c3:
        metric_card("🩸 Diabetes Risk", diabetes_count, "Needs review", "chip-red")
    with c4:
        metric_card("🧪 Anaemia Risk", anaemia_count, "Monitor", "chip-yellow")
    with c5:
        metric_card("❤️ Cholesterol Risk", cholesterol_count, "Attention", "chip-purple")

    chart_df = pd.DataFrame({
        "Risk Type": ["Healthy", "Diabetes", "Anaemia", "Cholesterol"],
        "Count": [healthy_count, diabetes_count, anaemia_count, cholesterol_count]
    })

    col1, col2 = st.columns([1.7, 1])

    with col1:
        st.markdown('<div class="section-card"><div class="section-title">Health Risk Distribution</div>', unsafe_allow_html=True)

        fig = px.bar(
            chart_df,
            x="Risk Type",
            y="Count",
            color="Risk Type",
            text="Count",
            color_discrete_map={
                "Healthy": "#16a34a",
                "Diabetes": "#dc2626",
                "Anaemia": "#d97706",
                "Cholesterol": "#7c3aed"
            }
        )

        max_count = chart_df["Count"].max()
        upper_range = max(max_count * 1.30, 1)

        fig.update_traces(
            textposition="outside",
            textfont=dict(color="black", size=14),
            cliponaxis=False,
            marker_line_width=0
        )

        fig.update_layout(
            height=420,
            margin=dict(l=20, r=20, t=40, b=20),
            plot_bgcolor="white",
            paper_bgcolor="white",
            showlegend=False,
            xaxis_title="",
            yaxis_title="Patient Count",
            font=dict(color="black"),
            xaxis=dict(
                tickfont=dict(color="black"),
                automargin=True
            ),
            yaxis=dict(
                tickfont=dict(color="black"),
                automargin=True,
                range=[0, upper_range]
            )
        )

        st.plotly_chart(
            fig,
            width="stretch",
            config={"displayModeBar": False},
            theme=None
        )

        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="section-card"><div class="section-title">Patient Overview</div>', unsafe_allow_html=True)

        fig2 = px.pie(
            chart_df,
            names="Risk Type",
            values="Count",
            hole=0.55,
            color="Risk Type",
            color_discrete_map={
                "Healthy": "#16a34a",
                "Diabetes": "#dc2626",
                "Anaemia": "#d97706",
                "Cholesterol": "#7c3aed"
            }
        )

        fig2.update_traces(
            textinfo="label+percent",
            textposition="outside",
            textfont=dict(color="black", size=13),
            marker=dict(line=dict(color="white", width=2))
        )

        fig2.update_layout(
            height=420,
            margin=dict(l=40, r=40, t=30, b=30),
            paper_bgcolor="white",
            legend_title_text="",
            font=dict(color="black"),
            uniformtext_minsize=11,
            uniformtext_mode="hide"
        )

        st.plotly_chart(
            fig2,
            width="stretch",
            config={"displayModeBar": False},
            theme=None
        )

        st.markdown('</div>', unsafe_allow_html=True)


# =========================================================
# ADD PATIENT 
# =========================================================
with tab2:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Add Patient")
    st.caption("Enter patient details to generate a prediction and AI health remark.")

    with st.form("patient_form"):
        col1, col2 = st.columns(2)

        with col1:
            full_name = st.text_input("Full Name", placeholder="Enter full name")
            dob = st.date_input(
                "Date of Birth",
                value=date(2000, 1, 1),
                min_value=MIN_DOB,
                max_value=MAX_DOB
            )
            email = st.text_input("Email Address", placeholder="example@gmail.com")

        with col2:
            glucose = st.number_input("Glucose", min_value=0.0, step=1.0)
            haemoglobin = st.number_input("Haemoglobin", min_value=0.0, step=0.1)
            cholesterol = st.number_input("Cholesterol", min_value=0.0, step=1.0)

        submitted = st.form_submit_button("Generate Prediction")

    
    if "add_success_flag" in st.session_state:
        st.success("Patient added successfully.")
        st.info(f"Prediction: {st.session_state['add_prediction']}")
        st.write(f"Health Remark: {st.session_state['add_remark']}")
        
        
        del st.session_state["add_success_flag"]
        del st.session_state["add_prediction"]
        del st.session_state["add_remark"]

    if submitted:
        if not full_name.strip():
            st.error("Full Name is required.")
        elif dob > date.today():
            st.error("Date of Birth cannot be in the future.")
        else:
            existing_emails = [str(p[3]).strip().lower() for p in global_patients_pool]

            if email.strip().lower() in existing_emails:
                st.error(f"The email address '{email}' is already registered to another patient record.")
            else:
                valid, message = validate_patient_data(
                    email,
                    str(dob),
                    glucose,
                    haemoglobin,
                    cholesterol
                )

                if not valid:
                    st.error(message)
                else:
                    prediction = predict_health_risk(glucose, haemoglobin, cholesterol)
                    remark = generate_health_remark(prediction, glucose, haemoglobin, cholesterol)

                    add_patient(
                        full_name,
                        str(dob),
                        email,
                        glucose,
                        haemoglobin,
                        cholesterol,
                        prediction,
                        remark
                    )

                    
                    st.session_state["add_success_flag"] = True
                    st.session_state["add_prediction"] = prediction
                    st.session_state["add_remark"] = remark
                    
                    st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)


# =========================================================
# VIEW PATIENTS
# =========================================================
with tab3:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Patient Records")
    st.caption("Look up any patient below to check their records and read their full AI health summary.")

    if global_patients_pool:
        df = build_patient_dataframe(global_patients_pool)
        
        search_query = st.text_input(
            "🔍 Search Patient", 
            placeholder="Type Name or Email to filter records instantly..."
        )
        
        if search_query:
            df = df[
                df["Full Name"].str.contains(search_query, case=False, na=False) | 
                df["Email"].str.contains(search_query, case=False, na=False)
            ]

        if not df.empty:
            table_col, viewer_col = st.columns([1.6, 1.2])

            with table_col:
                render_df = df[["ID", "Full Name", "DOB", "Email", "Glucose", "Haemoglobin", "Cholesterol", "Prediction"]]
                st.dataframe(
                    render_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "ID": st.column_config.Column(width=50),
                        "Full Name": st.column_config.Column(width=140),
                        "DOB": st.column_config.Column(width=110),
                        "Email": st.column_config.Column(width=180),
                        "Glucose": st.column_config.Column(width=80),
                        "Haemoglobin": st.column_config.Column(width=100),
                        "Cholesterol": st.column_config.Column(width=100),
                        "Prediction": st.column_config.Column("Prediction", width=260)
                    }
                )

            with viewer_col:
                st.markdown("### 📋 Full AI Remarks")
                
                patient_options = [f"{row['Full Name']} ({row['Email']})" for _, row in df.iterrows()]
                selected_option = st.selectbox("Select patient to view full notes:", patient_options)
                
                selected_email = selected_option.split("(")[-1].replace(")", "").strip()
                matched_row = df[df["Email"] == selected_email].iloc[0]
                
                st.markdown(
                    f"""
                    <div class="detail-panel">
                        <h4>{matched_row['Full Name']} (ID: {matched_row['ID']})</h4>
                        <p style="color: #475569 !important; font-weight: 600; margin-bottom: 6px !important;">
                            Condition: {matched_row['Prediction']}
                        </p>
                        <hr style="margin: 6px 0; border:0; border-top: 1px solid #e2e8f0;">
                        <p style="font-size: 0.92rem !important; line-height: 1.4; color: #0f172a !important; white-space: normal;">
                            <b style="color: #64748b;">Complete Health Remarks:</b><br>{matched_row['Remarks']}
                        </p>
                    </div>
                    """, 
                    unsafe_allow_html=True
                )
        else:
            st.info("No matching records found for your search term.")
    else:
        st.warning("No records found.")

    st.markdown('</div>', unsafe_allow_html=True)


# =========================================================
# UPDATE PATIENT
# =========================================================
with tab4:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Update Patient")
    st.caption("Select Patient ID to make changes.")

    ids = get_patient_ids()

    if not ids:
        st.warning("No records available.")
    else:
        patient_id = st.selectbox("Select Patient ID", ids, key="update_patient_id")
        patient = get_patient_by_id(patient_id)

        if patient:
            try:
                existing_dob = datetime.strptime(patient[2], "%Y-%m-%d").date()
                if existing_dob < MIN_DOB:
                    existing_dob = MIN_DOB
                elif existing_dob > MAX_DOB:
                    existing_dob = MAX_DOB
            except:
                existing_dob = date(2000, 1, 1)

            st.session_state[f"name_{patient_id}"] = str(patient[1])
            st.session_state[f"dob_{patient_id}"] = existing_dob
            st.session_state[f"email_{patient_id}"] = str(patient[3])
            st.session_state[f"glucose_{patient_id}"] = float(patient[4])
            st.session_state[f"haemoglobin_{patient_id}"] = float(patient[5])
            st.session_state[f"cholesterol_{patient_id}"] = float(patient[6])

            with st.form(key=f"update_form_wrapper_{patient_id}"):
                col1, col2 = st.columns(2)

                with col1:
                    full_name_input = st.text_input("Full Name", value=st.session_state[f"name_{patient_id}"])
                    dob_input = st.date_input(
                        "Date of Birth",
                        value=st.session_state[f"dob_{patient_id}"],
                        min_value=MIN_DOB,
                        max_value=MAX_DOB
                    )
                    email_input = st.text_input("Email Address", value=st.session_state[f"email_{patient_id}"])

                with col2:
                    glucose_input = st.number_input("Glucose", value=st.session_state[f"glucose_{patient_id}"], min_value=0.0, step=1.0)
                    haemoglobin_input = st.number_input("Haemoglobin", value=st.session_state[f"haemoglobin_{patient_id}"], min_value=0.0, step=0.1)
                    cholesterol_input = st.number_input("Cholesterol", value=st.session_state[f"cholesterol_{patient_id}"], min_value=0.0, step=1.0)

                submitted_update = st.form_submit_button("Update Patient Details")

            if "update_success_msg" in st.session_state:
                st.success(st.session_state["update_success_msg"])
                del st.session_state["update_success_msg"]

            if submitted_update:
                if not full_name_input.strip():
                    st.error("Full Name is required.")
                elif dob_input > date.today():
                    st.error("Date of Birth cannot be in the future.")
                else:
                    valid, message = validate_patient_data(
                        email_input,
                        str(dob_input),
                        glucose_input,
                        haemoglobin_input,
                        cholesterol_input
                    )

                    if not valid:
                        st.error(message)
                    else:
                        prediction = predict_health_risk(
                            glucose_input,
                            haemoglobin_input,
                            cholesterol_input
                        )

                        remark = generate_health_remark(
                            prediction,
                            glucose_input,
                            haemoglobin_input,
                            cholesterol_input
                        )

                        update_patient(
                            patient_id,
                            full_name_input,
                            str(dob_input),
                            email_input,
                            glucose_input,
                            haemoglobin_input,
                            cholesterol_input,
                            prediction,
                            remark
                        )

                        st.session_state["update_success_msg"] = f"Patient details updated successfully. New Prediction: {prediction}"
                        st.rerun()
        else:
            st.error("Selected patient could not be loaded.")

    st.markdown('</div>', unsafe_allow_html=True)


# =========================================================
# DELETE PATIENT
# =========================================================
with tab5:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Delete Patient")
    st.caption("Delete a patient record from the database.")

    ids = get_patient_ids()

    if not ids:
        st.warning("No records available.")
    else:
        patient_id = st.selectbox("Select Patient ID", ids, key="delete_patient_id")
        patient = get_patient_by_id(patient_id)

        if patient:
            st.warning(f"You are about to delete patient: {patient[1]} (ID: {patient[0]}).")

            if st.button("Delete Patient", key="delete_btn"):
                delete_patient(patient_id)
                st.success("Patient deleted successfully.")
                st.rerun()
        else:
            st.error("Selected patient could not be loaded.")

    st.markdown('</div>', unsafe_allow_html=True)