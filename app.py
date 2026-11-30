import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from train_model import load_dataset, train_and_evaluate, FEATURE_COLUMNS, TARGET

st.set_page_config(page_title="Predictive Maintenance AI", page_icon="⚙️", layout="wide")

st.markdown("""
<style>
.main {background-color:#f5f7fb;}
.block-container {padding-top:1.6rem; max-width:1450px;}
.hero {padding:26px 30px; border-radius:18px; color:white;
background:linear-gradient(115deg,#101d3b,#176b87);}
.hero h1 {font-size:2.2rem; margin:0;}
.hero p {font-size:1rem; opacity:.9; margin-bottom:0;}
.metric-card {background:white; padding:18px; border-radius:14px;
border:1px solid #e8edf4; box-shadow:0 2px 8px rgba(20,40,80,.04);}
div[data-testid="stMetric"] {background:white;padding:14px;border-radius:12px;
border:1px solid #e8edf4;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def get_data():
    return load_dataset()

@st.cache_resource
def get_models():
    df = get_data()
    return train_and_evaluate(df)

try:
    data = get_data()
    results, best_name, best_model, X_test, y_test = get_models()
except Exception as e:
    st.error(f"Could not load or train the dataset: {e}")
    st.info("Check your internet connection or place ai4i2020.csv inside the project's data folder.")
    st.stop()

st.markdown("""
<div class="hero">
<h1>⚙️ Predictive Maintenance Intelligence</h1>
<p>Machine learning powered equipment failure risk analysis · AI4I 2020 dataset</p>
</div>
""", unsafe_allow_html=True)

page = st.sidebar.radio("NAVIGATION", ["Overview", "Model Comparison", "Predict Failure", "About Project"])
st.sidebar.markdown("---")
st.sidebar.caption("Educational prototype · UCI AI4I 2020")

if page == "Overview":
    st.subheader("System overview")
    total = len(data)
    failures = int(data[TARGET].sum())
    normal = total-failures
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total records", f"{total:,}")
    c2.metric("Recorded failures", f"{failures:,}")
    c3.metric("Normal records", f"{normal:,}")
    c4.metric("Failure rate", f"{failures/total*100:.2f}%")
    left,right = st.columns(2)
    with left:
        fig = px.pie(names=["No failure","Failure"], values=[normal,failures],
                     hole=.58, title="Machine failure distribution",
                     color_discrete_sequence=["#1d9a8a","#e76f51"])
        st.plotly_chart(fig,use_container_width=True)
    with right:
        fig = px.histogram(data, x="Rotational speed [rpm]", color="Machine failure",
                           barmode="overlay", opacity=.72,
                           title="Rotational speed distribution",
                           color_discrete_sequence=["#2878b5","#e76f51"])
        st.plotly_chart(fig,use_container_width=True)
    st.subheader("Sensor data preview")
    st.dataframe(data[FEATURE_COLUMNS+[TARGET]].head(12), use_container_width=True)
    st.caption("The dataset is synthetic and intended for research and education, not as a substitute for validated industrial safety systems.")

elif page == "Model Comparison":
    st.subheader("Classification model evaluation")
    st.write("Models are evaluated on the same stratified hold-out test set. Oversampling is applied only to training folds through the training pipeline.")
    table = pd.DataFrame(results).set_index("Model")
    st.dataframe(table.style.format("{:.3f}"),use_container_width=True)
    metric = st.selectbox("Choose metric for comparison",["Recall","F1-score","Precision","ROC-AUC","Accuracy"])
    fig = px.bar(table.reset_index(),x="Model",y=metric, color="Model",
                 title=f"Model comparison — {metric}",text_auto=".3f")
    fig.update_layout(showlegend=False,yaxis_range=[0,1])
    st.plotly_chart(fig,use_container_width=True)
    st.success(f"Selected model based on test F1-score: {best_name}")
    from sklearn.metrics import confusion_matrix
    pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test,pred,labels=[0,1])
    fig = px.imshow(cm,text_auto=True,x=["Predicted normal","Predicted failure"],
                    y=["Actual normal","Actual failure"],color_continuous_scale="Blues",
                    title=f"Confusion matrix — {best_name}")
    st.plotly_chart(fig,use_container_width=True)
    st.caption("Recall for the failure class is particularly important because missed failures can have operational consequences.")

elif page == "Predict Failure":
    st.subheader("Equipment failure risk assessment")
    st.write("Enter sensor readings to estimate the probability of machine failure.")
    with st.form("prediction_form"):
        a,b = st.columns(2)
        with a:
            machine_type = st.selectbox("Product quality type",["L","M","H"],index=1)
            air = st.number_input("Air temperature (K)",min_value=290.0,max_value=310.0,value=300.0,step=.1)
            process = st.number_input("Process temperature (K)",min_value=300.0,max_value=320.0,value=310.0,step=.1)
        with b:
            speed = st.number_input("Rotational speed (rpm)",min_value=1000,max_value=3000,value=1500,step=10)
            torque = st.number_input("Torque (Nm)",min_value=0.0,max_value=100.0,value=40.0,step=.5)
            wear = st.number_input("Tool wear (minutes)",min_value=0,max_value=300,value=100,step=1)
        submitted = st.form_submit_button("Analyse equipment",type="primary",use_container_width=True)
    if submitted:
        sample = pd.DataFrame([{
            "Type":machine_type,
            "Air temperature [K]":air,
            "Process temperature [K]":process,
            "Rotational speed [rpm]":speed,
            "Torque [Nm]":torque,
            "Tool wear [min]":wear
        }])[FEATURE_COLUMNS]
        probability = float(best_model.predict_proba(sample)[0,1])
        prediction = int(probability >= .5)
        st.markdown("---")
        x,y = st.columns([1,2])
        with x:
            st.metric("Estimated failure probability",f"{probability*100:.1f}%")
            if prediction:
                st.error("Higher predicted failure risk")
            else:
                st.success("Lower predicted failure risk")
        with y:
            gauge = go.Figure(go.Indicator(mode="gauge+number",value=probability*100,
                number={"suffix":"%"},
                gauge={"axis":{"range":[0,100]},
                       "steps":[{"range":[0,30],"color":"#d9f2e6"},
                                {"range":[30,60],"color":"#fff0c2"},
                                {"range":[60,100],"color":"#f8d7da"}],
                       "bar":{"color":"#176b87"}}))
            gauge.update_layout(height=240,margin=dict(l=20,r=20,t=25,b=10))
            st.plotly_chart(gauge,use_container_width=True)
        st.info("This is a model estimate based on the supplied synthetic training data. It is not a certified diagnosis of machine condition. Use qualified engineering inspection before taking maintenance action.")

else:
    st.subheader("About this project")
    st.markdown("""
**Problem:** Unexpected equipment failure can interrupt production and increase maintenance costs. This prototype estimates machine-failure risk from operating sensor readings.

**Dataset:** AI4I 2020 Predictive Maintenance Dataset from the UCI Machine Learning Repository. It contains 10,000 synthetic observations and sensor measurements, with an overall machine-failure target.

**Input features:** product type, air temperature, process temperature, rotational speed, torque and tool wear.

**Models:** Logistic Regression, Random Forest and Gradient Boosting.

**Imbalance handling:** Random oversampling is performed inside each model's training pipeline, after the train/test split. The test set retains the original class distribution.

**Leakage prevention:** identifier columns and individual failure-mode target columns are excluded from model inputs.

**Limitations:** the data is synthetic; results may not generalise to real machinery, sensor installations or operating environments. Thresholds and model performance require validation with domain experts and real-world data.
""")
    st.markdown("**Dataset citation:** Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset. UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C")
