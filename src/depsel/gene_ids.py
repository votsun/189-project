"""Match external gene symbols (e.g. DeepDEP's 2018 lists) to DepMap columns.

DepMap columns are named ``"SYMBOL (EntrezID)"``. External resources often
use older symbols, so matching goes, in order of preference:

1. ``exact``: the reference symbol equals the DepMap symbol.
2. ``hgnc_current``: the reference symbol is HGNC's current symbol for the
   column's Entrez ID (the DepMap symbol is the outdated one).
3. ``hgnc_previous``: the reference symbol is an HGNC *previous* symbol of the
   column's Entrez ID.

A symbol that is HGNC's current symbol for a different gene is never matched
through steps 2-3. Aliases are not used because they are frequently shared
between genes. Each
DepMap column is matched to at most one reference symbol and vice versa; a
reference symbol with more than one candidate at its best level stays
unmatched.
"""

from __future__ import annotations

import re

import pandas as pd

_COLUMN = re.compile(r"^(?P<symbol>.+) \((?P<entrez>\d+)\)$")
METHODS = ("exact", "hgnc_current", "hgnc_previous")


def parse_columns(columns) -> pd.DataFrame:
    """Split ``"SYMBOL (Entrez)"`` column names into symbol and Entrez ID."""
    rows = []
    for c in columns:
        m = _COLUMN.match(str(c))
        if not m:
            raise ValueError(f"unexpected DepMap gene column: {c!r}")
        rows.append({"column": c, "symbol": m["symbol"], "entrez": m["entrez"]})
    return pd.DataFrame(rows)


def load_hgnc(path) -> pd.DataFrame:
    """HGNC complete set, reduced to approved genes with an Entrez ID."""
    h = pd.read_csv(path, sep="\t", dtype=str, low_memory=False,
                    usecols=["symbol", "status", "prev_symbol", "entrez_id"])
    h = h[(h["status"] == "Approved") & h["entrez_id"].notna()]
    return h.rename(columns={"entrez_id": "entrez"})


def map_symbols(reference_symbols, depmap_columns, hgnc: pd.DataFrame) -> pd.DataFrame:
    """Map each reference symbol to at most one DepMap column.

    Returns one row per reference symbol (input order) with columns
    ``reference_symbol, column, method``; unmatched rows have NaN column and
    method.
    """
    refs = pd.Index(pd.unique(pd.Series(list(reference_symbols), dtype=str)))
    cols = parse_columns(depmap_columns)
    h = hgnc.drop_duplicates("entrez").set_index("entrez")

    candidates = []  # (reference_symbol, column, rank)
    for _, c in cols.iterrows():
        candidates.append((c["symbol"], c["column"], 0))
        if c["entrez"] in h.index:
            row = h.loc[c["entrez"]]
            if row["symbol"] != c["symbol"]:
                candidates.append((row["symbol"], c["column"], 1))
            if isinstance(row["prev_symbol"], str):
                for prev in row["prev_symbol"].split("|"):
                    prev = prev.strip()
                    if prev and prev != c["symbol"]:
                        candidates.append((prev, c["column"], 2))
    cand = pd.DataFrame(candidates, columns=["reference_symbol", "column", "rank"])
    cand = cand[cand["reference_symbol"].isin(refs)].drop_duplicates()
    # A symbol that is the *current* HGNC symbol of some other gene names that
    # gene, not ours, so it cannot be matched through HGNC history.
    current = hgnc.drop_duplicates("symbol").set_index("symbol")["entrez"]
    col_entrez = cols.set_index("column")["entrez"]
    owner = cand["reference_symbol"].map(current)
    conflict = (cand["rank"] > 0) & owner.notna() & (owner != cand["column"].map(col_entrez))
    cand = cand[~conflict]

    matched: dict[str, tuple[str, str]] = {}
    used_columns: set[str] = set()
    for rank in range(len(METHODS)):
        level = cand[(cand["rank"] == rank)
                     & ~cand["reference_symbol"].isin(list(matched))
                     & ~cand["column"].isin(list(used_columns))]
        # Unambiguous in both directions at this level.
        n_cols = level.groupby("reference_symbol")["column"].transform("nunique")
        n_refs = level.groupby("column")["reference_symbol"].transform("nunique")
        for _, r in level[(n_cols == 1) & (n_refs == 1)].iterrows():
            matched[r["reference_symbol"]] = (r["column"], METHODS[rank])
            used_columns.add(r["column"])

    out = pd.DataFrame({"reference_symbol": refs})
    out["column"] = out["reference_symbol"].map(lambda s: matched.get(s, (None, None))[0])
    out["method"] = out["reference_symbol"].map(lambda s: matched.get(s, (None, None))[1])
    return out
