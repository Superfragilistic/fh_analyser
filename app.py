import streamlit as st
import os
import json
import pandas as pd
import glob
# Import the processing pipeline classes
from run_pipeline import VFRAFFinancialAnalyser

st.set_page_config(page_title="VFRAF Vendor Financial Analyser", layout="wide")

st.title("💼 VFRAF - Vendor Financial Risk Assessment Framework Web App")
st.markdown("""
This web application allows analysts to upload a consolidated 3-year Financial Statement PDF
of a target company, automatically parse and extract key metrics, score them against VFRAF rules,
and generate a downloadable Excel workbook.
""")

# Sidebar: Config and Rules
st.sidebar.header("⚙️ Configuration")
if os.path.exists("vfraf_rules.yaml"):
    st.sidebar.success("✅ `vfraf_rules.yaml` loaded successfully!")
    with open("vfraf_rules.yaml", "r") as f:
        rules_content = f.read()
    with st.sidebar.expander("View Scoring Matrix & Threshold Rules"):
        st.code(rules_content, language="yaml")
else:
    st.sidebar.error("❌ `vfraf_rules.yaml` not found. Please make sure the rules file exists in the directory.")

# Inputs
st.subheader("📥 Upload Consolidated Financial Statement PDF")
col1, col2 = st.columns(2)
with col1:
    vendor_name = st.text_input("Company / Vendor Name", value="Target Company")
with col2:
    is_audited = st.checkbox("Is statement audited?", value=True)

uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

if uploaded_file is not None:
    # Save uploaded file locally
    temp_pdf_path = f"temp_{uploaded_file.name}"
    with open(temp_pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.info("🔄 Processing document... Running OCR and Hybrid NLP classification models...")

    try:
        # Run assessment
        analyser = VFRAFFinancialAnalyser(rules_path="vfraf_rules.yaml")
        result = analyser.evaluate_vendor(
            vendor_name=vendor_name,
            pdf_path=temp_pdf_path,
            is_audited=is_audited,
            employee_count=85
        )

        st.success("🎉 Assessment Completed Successfully!")

        # Key Metrics Overview
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Score", result["total_score"])
        m2.metric("Overall Risk", result["overall_risk"])
        m3.metric("Recommendation", result["finance_recommendation"])

        # Detailed Breakdown Tabs
        tab1, tab2, tab3 = st.tabs(["📊 Pillar Scores", "🔍 Audit Trail & Rationale", "📋 Critical Indicators & Flags"])

        with tab1:
            st.write("### Pillar Scores (Out of 30 Total Points)")
            df_pillars = pd.DataFrame(list(result["pillar_scores"].items()), columns=["Pillar", "Score"])
            st.dataframe(df_pillars, use_container_width=True)

        with tab2:
            st.write("### Individual Metric Rationale")
            df_trail = pd.DataFrame.from_dict(
                result["measure_rationale"], orient="index", columns=["Extracted Value / Basis"]
            )
            st.dataframe(df_trail, use_container_width=True)

        with tab3:
            st.write("### Critical Escalation Triggers & Narrative Risk Flags")
            if result["critical_escalation_triggers"]:
                for trigger in result["critical_escalation_triggers"]:
                    st.error(trigger)
            else:
                st.success("No critical escalation triggers detected!")

            if result["narrative_risk_flags"]:
                for flag in result["narrative_risk_flags"]:
                    st.warning(flag)

        # Prepare Excel Export
        output_excel_name = f"VFRAF_{vendor_name.replace(' ', '_')}_Assessment.xlsx"

        df_summary = pd.DataFrame([
            {"Vendor Name": result["vendor_name"], "Assessment": k, "Score": v} for k, v in result["pillar_scores"].items()
        ])
        df_summary.loc[len(df_summary)] = [result["vendor_name"], "Total", result["total_score"]]
        df_summary["Risk"] = result["overall_risk"]
        df_summary["Finance Recommendation"] = result["finance_recommendation"]

        df_trail_extended = pd.concat([
            df_trail,
            pd.DataFrame([{"Extracted Value / Basis": "--- METRIC SUMMARY (YAML) ---"},
                          {"Extracted Value / Basis": result["yaml_rules"]}]
                        ).set_index(pd.Index(["YAML_HEADER", "YAML_CONTENT"]))
        ])

        with pd.ExcelWriter(output_excel_name, engine="openpyxl") as writer:
            df_summary.to_excel(writer, sheet_name="Vendor Assessment", index=False)
            pd.DataFrame.from_dict(result["nlp_model_benchmark"], orient="index").to_excel(
                writer, sheet_name="NLP Accuracy Benchmark"
            )
            df_trail_extended.to_excel(writer, sheet_name="Audit Trail")

        # Download Button
        with open(output_excel_name, "rb") as file:
            st.download_button(
                label="📥 Download VRAF Excel Assessment Details",
                data=file,
                file_name=output_excel_name,
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

    except Exception as e:
        st.error(f"Error processing PDF: {str(e)}")
    finally:
        # Clean up temporary upload
        if os.path.exists(temp_pdf_path):
            os.remove(temp_pdf_path)

# ONLY start background service and localtunnel when running inside local Google Colab environment
# We detect this by checking if we are NOT running on a standard Streamlit Cloud instance
is_streamlit_cloud = os.environ.get("STREAMLIT_SERVER_PORT") is not None or os.path.exists("/mount/src")

if not is_streamlit_cloud:
    import subprocess
    import time
    if not os.path.exists("localtunnel_started.txt"):
        with open("localtunnel_started.txt", "w") as f:
            f.write("running")
        print("Starting local Streamlit and LocalTunnel tunnel...")
        subprocess.Popen(["streamlit", "run", "app.py", "--server.port", "8501"])
        time.sleep(3)
        subprocess.Popen(["npx", "localtunnel", "--port", "8501"])
