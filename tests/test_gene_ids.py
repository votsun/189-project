import pandas as pd

from depsel.gene_ids import map_symbols, parse_columns


def hgnc():
    return pd.DataFrame(
        {
            "symbol": ["SPDL1", "ACP3", "GENEA", "GENEB", "NEWX"],
            "status": ["Approved"] * 5,
            "prev_symbol": ["CCDC99", "ACPP", None, "GENEA", "OLD1|OLD2"],
            "entrez": ["54908", "55", "1", "2", "3"],
        }
    )


COLUMNS = ["SPDL1 (54908)", "ACP3 (55)", "GENEB (2)", "OLDX (3)"]


def test_parse_columns():
    p = parse_columns(["KRAS (3845)"])
    assert p.loc[0, "symbol"] == "KRAS" and p.loc[0, "entrez"] == "3845"


def test_exact_current_and_previous_matching():
    m = map_symbols(["SPDL1", "ACPP", "NEWX", "OLD2", "MISSING"], COLUMNS, hgnc()).set_index("reference_symbol")
    assert m.loc["SPDL1", "method"] == "exact"
    assert m.loc["ACPP", "column"] == "ACP3 (55)" and m.loc["ACPP", "method"] == "hgnc_previous"
    assert m.loc["NEWX", "column"] == "OLDX (3)" and m.loc["NEWX", "method"] == "hgnc_current"
    # OLDX (3) is already taken by NEWX at a better level, so OLD2 stays unmatched.
    assert pd.isna(m.loc["OLD2", "column"])
    assert pd.isna(m.loc["MISSING", "column"])


def test_current_symbol_of_other_gene_is_not_remapped():
    # GENEA is GENEB's previous symbol, but GENEA is itself an approved current
    # symbol (entrez 1, not in DepMap), so it must not map to GENEB.
    m = map_symbols(["GENEA"], COLUMNS, hgnc()).set_index("reference_symbol")
    assert pd.isna(m.loc["GENEA", "column"])


def test_one_to_one():
    m = map_symbols(["SPDL1", "CCDC99"], COLUMNS, hgnc())
    assert m["column"].dropna().is_unique
