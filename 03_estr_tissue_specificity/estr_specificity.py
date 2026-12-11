"""Count tissue-specific eSTRs per GTEx tissue and STR motif size, driven by a params JSON.

Input: the per-tissue master tables from Fotsing et al. 2019 (Supplementary Data, hg19).
Unit: an STR-gene pair. For each tissue T, a pair is a *hit* in T when

  1. it is a significant eSTR in T (linreg.significant), and, if require_finemapped,
     also fine-mapped in T (CAVIAR score > caviar_threshold);
  2. it is fine-mapped in at most max_other_tissues_finemapped tissues other than T;
  3. it is significant in at most max_other_tissues_significant tissues other than T.

null limits mean "no limit". A pair that was not tested in a tissue counts as neither
significant nor fine-mapped there.

Params JSON:

    {
      "require_finemapped": true,
      "caviar_threshold": 0.3,
      "max_other_tissues_finemapped": 0,
      "max_other_tissues_significant": null,
      "input_dir": ".../data/eSTRs/master",     # optional
      "out_dir": ".../data/eSTRs/runs"          # optional
    }

Outputs in <out_dir>/<run_id>/, where run_id is a readable slug of the criterion params:
  counts.tsv               one row per tissue x motif_size (1..6 and "all"), plus tissue "ALL"
                           rows counting unique pairs across tissues
  pair_tissue_counts.tsv.gz  per-pair n_tissues_tested / n_significant / n_finemapped
  params.resolved.json     the params with defaults filled in, plus run_id

Usage:
    python estr_specificity.py run_params/<params>.json
"""

import argparse
import glob
import json
import os

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULTS = {
    "require_finemapped": True,
    "caviar_threshold": 0.3,
    "max_other_tissues_finemapped": None,
    "max_other_tissues_significant": None,
    "input_dir": os.path.join(REPO, "data", "eSTRs", "master"),
    "out_dir": os.path.join(REPO, "data", "eSTRs", "runs"),
}
PAIR_KEY = ["chrom", "str.start", "gene"]
ALL = "all"
ALL_TISSUES = "ALL"


# ----------------------------------------------------------------------------
# Params
# ----------------------------------------------------------------------------

def resolve_params(params):
    unknown = set(params) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown params: {sorted(unknown)}; allowed: {sorted(DEFAULTS)}")
    resolved = {**DEFAULTS, **params}
    for key in ["max_other_tissues_finemapped", "max_other_tissues_significant"]:
        value = resolved[key]
        if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 0):
            raise ValueError(f"{key} must be null or a non-negative integer, got {value!r}")
    if not isinstance(resolved["require_finemapped"], bool):
        raise ValueError("require_finemapped must be true or false")
    return resolved


def load_params(path):
    with open(path) as f:
        return resolve_params(json.load(f))


def make_run_id(params):
    """Readable slug of the criterion params, e.g. fm1_cav0.3_ofm0_osigany."""
    def limit(n):
        return "any" if n is None else str(n)
    return (f"fm{int(params['require_finemapped'])}"
            f"_cav{params['caviar_threshold']:g}"
            f"_ofm{limit(params['max_other_tissues_finemapped'])}"
            f"_osig{limit(params['max_other_tissues_significant'])}")


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def load_long(input_dir, caviar_threshold):
    """One row per tissue x STR-gene pair with tested / significant / fine-mapped flags."""
    cols = PAIR_KEY + ["str.motif.forward", "linreg.pval", "linreg.significant", "caviar.str.score"]
    parts = []
    paths = sorted(glob.glob(os.path.join(input_dir, "*_master.tab")))
    if not paths:
        raise FileNotFoundError(f"No *_master.tab files in {input_dir}")
    for path in paths:
        df = pd.read_csv(path, sep="\t", usecols=cols)
        parts.append(pd.DataFrame({
            "chrom": df["chrom"],
            "str.start": df["str.start"],
            "gene": df["gene"],
            "tissue": os.path.basename(path).replace("_master.tab", ""),
            "motif_size": df["str.motif.forward"].str.len(),
            "tested": df["linreg.pval"].notna(),
            "sig": df["linreg.significant"].astype(bool),
        }).assign(fm=lambda d: d["sig"] & (df["caviar.str.score"] > caviar_threshold)))
    return pd.concat(parts, ignore_index=True)


def annotate_pairs(long):
    """Add per-pair tissue counts and the 'in other tissues' counts for each row."""
    per_pair = long.groupby(PAIR_KEY).agg(
        n_tissues_tested=("tested", "sum"),
        n_significant=("sig", "sum"),
        n_finemapped=("fm", "sum"),
    ).reset_index()
    long = long.merge(per_pair, on=PAIR_KEY, how="left", validate="many_to_one")
    long["other_sig"] = long["n_significant"] - long["sig"]
    long["other_fm"] = long["n_finemapped"] - long["fm"]
    return long, per_pair


def apply_criterion(long, params):
    hit = long["fm"] if params["require_finemapped"] else long["sig"]
    if params["max_other_tissues_finemapped"] is not None:
        hit = hit & (long["other_fm"] <= params["max_other_tissues_finemapped"])
    if params["max_other_tissues_significant"] is not None:
        hit = hit & (long["other_sig"] <= params["max_other_tissues_significant"])
    return long.assign(hit=hit)


# ----------------------------------------------------------------------------
# Summaries
# ----------------------------------------------------------------------------

def _n_loci(d):
    return d[["chrom", "str.start"]].drop_duplicates().shape[0]


def _summarize_rows(d):
    """Baseline and hit counts for one group of rows (one tissue, or pairs collapsed across tissues)."""
    return {
        "pairs_tested": int(d["tested"].sum()),
        "eSTRs": int(d["sig"].sum()),
        "eSTRs_unique_loci": _n_loci(d[d["sig"]]),
        "finemapped": int(d["fm"].sum()),
        "hits": int(d["hit"].sum()),
        "hits_unique_loci": _n_loci(d[d["hit"]]),
    }


def summarize(long):
    """Per tissue x motif size counts, plus an 'all' motif row and tissue 'ALL' (unique pairs) rows."""
    # collapse to one row per pair: "any tissue" flags, for the cross-tissue ALL rows
    across = long.groupby(PAIR_KEY).agg(
        motif_size=("motif_size", "first"), tested=("tested", "any"),
        sig=("sig", "any"), fm=("fm", "any"), hit=("hit", "any"),
    ).reset_index()

    rows = []
    for tissue, frame in list(long.groupby("tissue")) + [(ALL_TISSUES, across)]:
        for size, d in frame.groupby("motif_size"):
            rows.append({"tissue": tissue, "motif_size": str(size), **_summarize_rows(d)})
        rows.append({"tissue": tissue, "motif_size": ALL, **_summarize_rows(frame)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------

def run(params):
    run_id = make_run_id(params)
    out = os.path.join(params["out_dir"], run_id)
    os.makedirs(out, exist_ok=True)

    long = load_long(params["input_dir"], params["caviar_threshold"])
    long, per_pair = annotate_pairs(long)
    long = apply_criterion(long, params)
    counts = summarize(long)

    counts.to_csv(os.path.join(out, "counts.tsv"), sep="\t", index=False)
    motif = long.groupby(PAIR_KEY)["motif_size"].first().reset_index()
    per_pair.merge(motif, on=PAIR_KEY).to_csv(
        os.path.join(out, "pair_tissue_counts.tsv.gz"), sep="\t", index=False)
    with open(os.path.join(out, "params.resolved.json"), "w") as f:
        json.dump({**params, "run_id": run_id}, f, indent=4)
    return run_id, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("params", help="Path to a params JSON")
    args = parser.parse_args()

    params = load_params(args.params)
    run_id, counts = run(params)
    print(f"run_id: {run_id}")
    print(counts[counts["motif_size"] == ALL].to_string(index=False))


if __name__ == "__main__":
    main()
