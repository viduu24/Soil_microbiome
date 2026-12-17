# About.py  (entry point of the soil dashboard)
import streamlit as st

DEVELOPER = "Vidushi Bhar"
DEVELOPER_ROLE = "Data Science Research Assistant, M.S. Data Science, Michigan State University"
PI = "Dr. M. Eric Benbow"
PI_ROLE = "Principal Investigator, Benbow Lab, Michigan State University"

st.set_page_config(page_title="About / README", layout="wide")
st.title("About this dashboard")
st.caption("Soil Microbiome Decomposition Dashboard")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Developer")
    st.markdown(f"**{DEVELOPER}**  \n{DEVELOPER_ROLE}")
with c2:
    st.subheader("Principal investigator")
    st.markdown(f"**{PI}**  \n{PI_ROLE}")

st.header("What is this website?")
st.markdown(
    "An interactive tool for exploring how the **bacteria in soil change as a carcass decomposes**. "
    "Decomposition releases nutrients and fluids into the soil, and the soil bacteria respond in a fairly predictable "
    "order. That order could act as a **microbial clock** to help estimate how long a body has been in place "
    "(the post-mortem interval, PMI). You do not need to write code: choose options in the sidebar and the plots "
    "and tests update."
)

st.header("What the website has")
st.markdown("""
| Page | What it shows |
|---|---|
| **Taxonomic Abundance Trajectories** (home) | How each bacterial group rises and falls over ADH or days since death, one panel per season, with a Side vs Under comparison |
| **Alpha diversity** | How diverse each sample is, by season, position or any parameter, month by month, or by sampling date, with Kruskal-Wallis tests |
| **Beta diversity** | How different samples are from each other (PCoA plot), with PERMANOVA tests by season, position and carcass |
| **Differential Abundance (ANCOM)** | Which bacteria differ between seasons or positions, using a method built for percentage data |
| **Source Tracking** | How much of a sample's community comes from the same carcass at the previous time point |
| **Taxa Heatmap** | Every sample and bacterial group in one picture, ordered by season, position and ADH |
| **Predict PMI / ADH** | Machine-learning models that test whether bacteria alone can predict decomposition time, validated on whole carcasses held out. Results can be saved and reloaded |
| **Upload Data** | Run the same dashboard on your own dataset |
""")

st.header("Key terms")
st.markdown("""
- **ADH**: accumulated degree hours, time weighted by temperature; the standard measure of how far decomposition has advanced.
- **Position (Side / Under)**: soil beside the carcass versus soil beneath it.
- **Rarefaction**: randomly subsampling every sample to the same number of DNA reads so deeply sequenced samples do not look falsely diverse.
- **Alpha diversity**: how diverse one sample is. **Beta diversity**: how different two samples are.
- **PERMANOVA**: a test of whether groups (for example seasons) truly separate or the pattern could be chance.
- **ASV**: a distinct DNA sequence, roughly one type of bacterium.
""")

st.header("Reading results sensibly")
st.markdown("""
- A small p-value means *unlikely to be chance*, not *important*. Look at the effect size too.
- Samples from the same carcass are related, so tests that ignore this can look more convincing than they should.
- Percentages add up to 100%, so when one bacterium rises others must fall. Treat results as leads, not proof.
- With few carcasses per season, treat season-by-season results as exploratory.
- The prediction page tests whether a signal exists. It is not a casework estimate.
""")

st.header("Methods")
st.markdown(
    "Analysis design follows published work on decomposition microbiomes: rarefaction, ANCOM, FEAST-style source "
    "tracking, and carcass-held-out validation for prediction. Bray-Curtis and Jaccard distances are used because no "
    "phylogenetic tree is available. The ANCOM and source-tracking code are re-implementations written for this project."
)
st.caption(f"Developed by {DEVELOPER} for the {PI_ROLE.split(', ')[1]} under {PI}.")