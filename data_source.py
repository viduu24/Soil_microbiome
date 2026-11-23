# src/data_source.py
"""
Shared data-loading layer used by every dashboard page. Each page needs
combined_long / family_wide / phylum_wide / alpha_diversity, and
previously read them directly from local processed/*.parquet files
(written by running wrangle.py against hardcoded file paths).

To let OTHER researchers use this dashboard on their own data (uploaded
directly in the browser via the "Upload Data" page, rather than editing
wrangle.py and running it from the command line), this module checks
Streamlit session_state FIRST for uploaded/processed data, and only
falls back to the local parquet files if nothing was uploaded this
session. This means:

  - The original workflow (edit wrangle.py, run it locally, launch the
    dashboard) keeps working completely unchanged.
  - A researcher who instead uses the "Upload Data" page gets the exact
    same downstream pages/analyses, with no code editing required.

Session state keys used (set by pages/0_Upload_Data.py):
  uploaded_combined_long, uploaded_family_wide, uploaded_phylum_wide,
  uploaded_alpha_diversity, uploaded_core_microbiome
"""

import streamlit as st
import pandas as pd
from pathlib import Path

_SESSION_KEYS = {
    "combined_long": "uploaded_combined_long",
    "family_wide": "uploaded_family_wide",
    "phylum_wide": "uploaded_phylum_wide",
    "alpha_diversity": "uploaded_alpha_diversity",
    "core_microbiome": "uploaded_core_microbiome",
    "asv_counts": "uploaded_asv_counts",
}


def using_uploaded_data() -> bool:
    """True if a dataset was uploaded and processed via the Upload Data page this session."""
    return st.session_state.get(_SESSION_KEYS["combined_long"]) is not None


def data_available(processed_dir: Path) -> bool:
    """True if EITHER an uploaded dataset exists this session, OR the local combined_long.parquet exists."""
    return using_uploaded_data() or (processed_dir / "combined_long.parquet").exists()


def get_combined_long(processed_dir: Path) -> pd.DataFrame:
    key = _SESSION_KEYS["combined_long"]
    if st.session_state.get(key) is not None:
        return st.session_state[key]
    return pd.read_parquet(processed_dir / "combined_long.parquet")


def get_wide(processed_dir: Path, rank: str) -> pd.DataFrame:
    key = _SESSION_KEYS["family_wide"] if rank == "Family" else _SESSION_KEYS["phylum_wide"]
    if st.session_state.get(key) is not None:
        return st.session_state[key]
    fname = "family_wide.parquet" if rank == "Family" else "phylum_wide.parquet"
    return pd.read_parquet(processed_dir / fname)


def asv_available(processed_dir: Path) -> bool:
    """True if ASV-level counts exist (uploaded this session, or written by wrangle.py)."""
    return (st.session_state.get(_SESSION_KEYS["asv_counts"]) is not None
            or (processed_dir / "asv_counts.parquet").exists())


def get_asv_counts(processed_dir: Path) -> pd.DataFrame:
    """Rarefied samples x ASVs count table (index sample.id). Metadata NOT attached --
    join it from get_alpha_diversity() or combined_long when needed."""
    key = _SESSION_KEYS["asv_counts"]
    if st.session_state.get(key) is not None:
        return st.session_state[key]
    return pd.read_parquet(processed_dir / "asv_counts.parquet")


def get_alpha_diversity(processed_dir: Path) -> pd.DataFrame:
    key = _SESSION_KEYS["alpha_diversity"]
    if st.session_state.get(key) is not None:
        return st.session_state[key]
    return pd.read_parquet(processed_dir / "alpha_diversity.parquet")


def get_core_microbiome(processed_dir: Path) -> pd.DataFrame:
    key = _SESSION_KEYS["core_microbiome"]
    if st.session_state.get(key) is not None:
        return st.session_state[key]
    return pd.read_parquet(processed_dir / "core_microbiome.parquet")


def store_uploaded_results(
    combined_long: pd.DataFrame,
    family_wide: pd.DataFrame,
    phylum_wide: pd.DataFrame,
    alpha_diversity: pd.DataFrame,
    core_microbiome: pd.DataFrame = None,
    asv_counts: pd.DataFrame = None,
) -> None:
    """Called by the Upload Data page once its pipeline run finishes, to make
    the results visible to every other page via the getters above."""
    st.session_state[_SESSION_KEYS["combined_long"]] = combined_long
    st.session_state[_SESSION_KEYS["family_wide"]] = family_wide
    st.session_state[_SESSION_KEYS["phylum_wide"]] = phylum_wide
    st.session_state[_SESSION_KEYS["alpha_diversity"]] = alpha_diversity
    if core_microbiome is not None:
        st.session_state[_SESSION_KEYS["core_microbiome"]] = core_microbiome
    if asv_counts is not None:
        st.session_state[_SESSION_KEYS["asv_counts"]] = asv_counts


def clear_uploaded_results() -> None:
    """Lets the Upload Data page offer a 'switch back to local data' reset."""
    for key in _SESSION_KEYS.values():
        st.session_state.pop(key, None)


# ---------------------------------------------------------------------------
# ASV-level wide table (same layout as family_wide / phylum_wide)
# ---------------------------------------------------------------------------

def get_asv_wide(processed_dir: Path) -> pd.DataFrame:
    """ASV counts in the same wide layout as get_wide(): metadata columns +
    raw count columns + '<ASV>_relabund' columns, one row per sample. Metadata
    is taken from combined_long so it matches every other page."""
    counts = get_asv_counts(processed_dir)
    long = get_combined_long(processed_dir)
    meta_cols = [c for c in long.columns if c not in ("taxon", "rel_abund", "rank")]
    meta = long[meta_cols].drop_duplicates("sample.id").set_index("sample.id")
    ids = counts.index.intersection(meta.index)
    counts = counts.loc[ids]
    counts = counts.loc[:, counts.sum(axis=0) > 0]
    rel = counts.div(counts.sum(axis=1), axis=0)
    rel.columns = [f"{c}_relabund" for c in rel.columns]
    return pd.concat([meta.loc[ids], counts, rel], axis=1).rename_axis("sample.id").reset_index()


def available_ranks(processed_dir: Path, include_asv: bool = False) -> list:
    ranks = ["Family", "Phylum"]
    if include_asv and asv_available(processed_dir):
        ranks.append("ASV")
    return ranks


# ---------------------------------------------------------------------------
# Shared "Include decomposition Stage" switch
# ---------------------------------------------------------------------------
# Stage is OFF by default on every page (analyses are season-wise, with ADH /
# days since death as the time axis). One sidebar checkbox per page, all
# synced through one session value, so switching it on once keeps it on as
# you move between pages.

_STAGE_STATE = "_include_stage"


def include_stage_toggle(page_key: str, available: bool = True) -> bool:
    if not available:
        return False
    widget_key = f"_stage_cb_{page_key}"
    if widget_key not in st.session_state:
        st.session_state[widget_key] = st.session_state.get(_STAGE_STATE, False)

    def _sync():
        st.session_state[_STAGE_STATE] = st.session_state[widget_key]

    st.sidebar.checkbox(
        "Include decomposition Stage", key=widget_key, on_change=_sync,
        help="Off by default: analyses are season-wise, with ADH / days since death as the "
             "time axis. Turn on to bring Stage back as a grouping / target / filter option. "
             "The setting carries over to the other pages.",
    )
    return bool(st.session_state[widget_key])


def stage_subset_options() -> list:
    return ["All stages", "Exclude Fresh", "Fresh only"]


def stage_subset_mask(stage: pd.Series, choice: str) -> pd.Series:
    """Boolean mask for the All / Exclude Fresh / Fresh only sample-set choice."""
    is_fresh = stage.astype(str).str.strip().str.lower().str.startswith("fresh")
    if choice == "Fresh only":
        return is_fresh
    if choice == "Exclude Fresh":
        return ~is_fresh
    return pd.Series(True, index=stage.index)
