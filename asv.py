# src/asv.py
"""
ASV-level loading + diversity, so the Diversity page can compute alpha and
beta diversity on the ORIGINAL amplicon sequence variants instead of only on
the Family/Phylum-collapsed tables.

Why ASV level matters: collapsing to Family hides every distinct variant
inside a family (e.g. 15 different Moraxellaceae ASVs become one column),
so Family-level richness/Shannon systematically UNDER-estimate diversity and
can blur real community differences. Kaszubinski et al. 2020/2022 report
diversity at the ASV level.

Expected input formats (QIIME 2 exports, as in this project):

  ASV table  -- rows = samples, columns = ASV hash IDs, values = read counts.
                First column = sample ID (e.g. C10-1-S). Tab- or comma-
                separated (auto-detected). A QIIME "feature-table.tsv" that is
                transposed (ASVs as rows, with a "#OTU ID" header) is also
                detected and flipped automatically.
  Taxonomy   -- rows = ASV hash IDs, columns = Kingdom, Phylum, Class, Order,
                Family, Genus, Species (NA for unassigned ranks). A QIIME
                "taxonomy.tsv" (Feature ID / Taxon / Confidence, with the
                "d__Bacteria; p__..." string) is also parsed automatically.

All data stays on the local machine -- nothing here uploads anything.
"""

import re
import numpy as np
import pandas as pd

import diversity as div

RANKS = ["Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _first_line(path_or_file) -> str:
    if hasattr(path_or_file, "seek"):
        path_or_file.seek(0)
        line = path_or_file.readline()
        path_or_file.seek(0)
        return line.decode("utf-8", "ignore") if isinstance(line, bytes) else line
    with open(path_or_file, encoding="utf-8", errors="ignore") as fh:
        return fh.readline()


def _read_any(path_or_file, index_col=0) -> pd.DataFrame:
    """Tab or comma separated; skips QIIME's '# Constructed from biom file' banner."""
    first = _first_line(path_or_file)
    skip = 1 if first.startswith("# Constructed") else 0
    if hasattr(path_or_file, "seek"):
        path_or_file.seek(0)
    header = first if not skip else ""
    sep = "\t" if ("\t" in header or skip or not header) else ","
    return pd.read_csv(path_or_file, sep=sep, skiprows=skip, index_col=index_col)


def load_asv_table(path_or_file) -> pd.DataFrame:
    """Returns samples x ASVs integer counts, indexed by sample.id."""
    df = _read_any(path_or_file)
    df.index = df.index.astype(str).str.strip()
    df.columns = df.columns.astype(str).str.strip()

    # Orientation check: ASV hashes are 32-char hex (MD5). If they're in the
    # index rather than the columns, the table is ASVs x samples -> transpose.
    def _hashy(labels):
        labs = pd.Index(labels).astype(str)
        return labs.str.fullmatch(r"[0-9a-f]{32}").mean() if len(labs) else 0
    if _hashy(df.index) > _hashy(df.columns):
        df = df.T
    df.index.name = "sample.id"
    return df.apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)


def load_asv_taxonomy(path_or_file) -> pd.DataFrame:
    """Returns ASV x [Kingdom..Species] with NaN for unassigned ranks."""
    tax = _read_any(path_or_file)
    tax.index = tax.index.astype(str).str.strip()

    if "Taxon" in tax.columns and not set(RANKS) & set(tax.columns):
        # QIIME 2 taxonomy.tsv: "d__Bacteria; p__Proteobacteria; ..."
        split = tax["Taxon"].astype(str).str.split(";", expand=True)
        split = split.apply(lambda col: col.str.strip().str.replace(r"^[a-z]__", "", regex=True))
        split = split.iloc[:, :len(RANKS)]
        split.columns = RANKS[: split.shape[1]]
        tax = split

    tax = tax[[c for c in RANKS if c in tax.columns]].copy()
    # QIIME-style prefixes (d__Bacteria, p__Proteobacteria, f__Family ...) are
    # stripped from every rank column so "d__Bacteria" is recognised as Bacteria.
    tax = tax.apply(lambda col: col.astype("string").str.strip().str.replace(r"^[a-z]__", "", regex=True))
    tax = tax.astype(object).where(tax.notna(), np.nan)
    tax = tax.replace({"NA": np.nan, "": np.nan, "nan": np.nan})
    tax.index.name = "ASV"
    return tax


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------

def filter_asvs(counts: pd.DataFrame, taxonomy: pd.DataFrame,
                drop_unassigned: bool = True, drop_organelles: bool = True,
                min_total_reads: int = 1) -> tuple[pd.DataFrame, dict]:
    """
    Standard 16S cleanup before diversity:
      - Unassigned at Kingdom (or Kingdom not Bacteria/Archaea) -> dropped
      - Mitochondria (Family) / Chloroplast (Order or Class) -> dropped
        (host/plant organelle 16S, not soil bacteria)
      - ASVs with fewer than `min_total_reads` total reads -> dropped
    ASVs missing from the taxonomy file are kept only if drop_unassigned is
    False. Returns (filtered_counts, report_dict) so the page can show
    exactly what was removed.
    """
    report = {"asvs_in": counts.shape[1]}
    tax = taxonomy.reindex(counts.columns)
    keep = pd.Series(True, index=counts.columns)

    if drop_unassigned:
        kingdom = tax["Kingdom"].astype(str).str.strip().str.lower() if "Kingdom" in tax else pd.Series("", index=keep.index)
        bad = ~kingdom.isin(["bacteria", "archaea"])
        report["unassigned_or_non_prokaryote"] = int((bad & keep).sum())
        keep &= ~bad

    if drop_organelles:
        fam = tax.get("Family", pd.Series(np.nan, index=keep.index)).astype(str).str.lower()
        order = tax.get("Order", pd.Series(np.nan, index=keep.index)).astype(str).str.lower()
        cls = tax.get("Class", pd.Series(np.nan, index=keep.index)).astype(str).str.lower()
        organelle = fam.str.contains("mitochondria") | order.str.contains("chloroplast") | cls.str.contains("chloroplast")
        report["mitochondria_chloroplast"] = int((organelle & keep).sum())
        keep &= ~organelle

    totals = counts.sum(axis=0)
    low = totals < min_total_reads
    report["below_min_reads"] = int((low & keep).sum())
    keep &= ~low

    out = counts.loc[:, keep[keep].index]
    report["asvs_out"] = out.shape[1]
    return out, report


# ---------------------------------------------------------------------------
# Pipeline entry point (called from wrangle.py)
# ---------------------------------------------------------------------------

def process_asv(asv_table, asv_taxonomy, meta: pd.DataFrame, depth: int = 7000,
                seed: int = 0) -> dict:
    """
    ASV table + taxonomy + (already Soil-filtered) metadata ->
      asv_counts      samples x ASVs rarefied counts (index sample.id)
      asv_alpha       observed_richness / chao1 / shannon per sample, rank="ASV",
                      merged with metadata (same layout as alpha_diversity.parquet)
      asv_curve       rarefaction curve (to sanity-check `depth`)
      report          filtering + rarefaction summary
    """
    counts = load_asv_table(asv_table)
    tax = load_asv_taxonomy(asv_taxonomy)
    counts, report = filter_asvs(counts, tax)

    in_meta = counts.index.intersection(meta["sample.id"].astype(str))
    report["samples_in_table"] = counts.shape[0]
    report["samples_matched_metadata"] = len(in_meta)
    if len(in_meta) == 0:
        raise ValueError("No ASV-table sample IDs matched metadata sample.id -- check ID formatting "
                         f"(table example: {list(counts.index[:3])}, metadata example: "
                         f"{meta['sample.id'].head(3).tolist()}).")
    counts = counts.loc[in_meta]
    counts = counts.loc[:, counts.sum(axis=0) > 0]

    curve = div.rarefaction_curve(counts, steps=10, seed=seed)
    n_before = counts.shape[0]
    rarefied = div.rarefy_counts(counts, depth=depth, seed=seed)
    rarefied = rarefied.loc[:, rarefied.sum(axis=0) > 0]
    report["rarefaction_depth"] = depth
    report["samples_dropped_below_depth"] = n_before - rarefied.shape[0]
    report["samples_final"] = rarefied.shape[0]
    report["asvs_after_rarefaction"] = rarefied.shape[1]

    alpha = div.alpha_diversity(rarefied)
    alpha["rank"] = "ASV"
    alpha = alpha.reset_index().merge(meta, on="sample.id", how="left")

    return {"asv_counts": rarefied, "asv_alpha": alpha, "asv_curve": curve,
            "taxonomy": tax, "report": report}
