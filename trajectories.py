# trajectories.py  -- entry point (kept under this name so the deployed app's main-file setting still works).
# It only sets the sidebar order; every page lives in its own file.
import streamlit as st

pg = st.navigation([
    st.Page("About.py", title="About", default=True),
    st.Page("pages/1_Trajectories.py", title="Taxonomic Abundance Trajectories"),
    st.Page("pages/2_Upload_Data.py", title="Upload Data"),
    st.Page("pages/3_Alpha_Diversity.py", title="Alpha diversity"),
    st.Page("pages/4_Beta_Diversity.py", title="Beta diversity"),
    st.Page("pages/5_Differential_Abundance.py", title="Differential Abundance"),
    st.Page("pages/6_Source_Tracking.py", title="Source Tracking"),
    st.Page("pages/7_Cooccurrence_Network.py", title="Co-occurrence Network"),
    st.Page("pages/8_Taxa_Heatmap.py", title="Taxa Heatmap"),
    st.Page("pages/9_Predict_PMI_ADH.py", title="Predict PMI / ADH"),
])
pg.run()
