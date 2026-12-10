"""Download functional genomics files from ENCODE, driven by a request JSON.

A request JSON looks like:

    {
      "name": "heart_atac_peaks",
      "experiment_filters": {...},   # passed verbatim to ENCODE /search/?type=Experiment
      "file_filters": {...},         # matched against each experiment's files
      "exclude_audits": ["ERROR"],   # experiments with these audit levels are skipped
      "out_dir": "/abs/path"
    }

Files land in <out_dir>/<organ_slim>/<term_name>/<ENCSR>/<ENCFF>.<ext> and every
experiment returned by the search is recorded in <out_dir>/<name>.manifest.tsv.

Usage:
    python fetch_encode.py <request.json> [--dry-run]
"""

import argparse
import hashlib
import json
import logging
import os
import re

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ENCODE_BASE = "https://www.encodeproject.org"
ORGAN_FILTER_KEY = "biosample_ontology.organ_slims"
EXPECTED_ASSEMBLY = "GRCh38"
DEFAULT_EXCLUDE_AUDITS = ["ERROR"]
REPORTED_AUDIT_LEVELS = ["ERROR", "NOT_COMPLIANT", "WARNING"]

MANIFEST_COLUMNS = [
    "status", "reason", "experiment", "file", "organ", "term_name", "term_id",
    "organ_slims", "biosample_summary", "donors", "ages", "sexes", "lab", "award",
    "assay", "output_type", "file_format", "file_format_type", "assembly",
    "biological_replicates", "preferred_default", "file_size", "md5sum",
    "audit_error", "audit_not_compliant", "audit_warning", "url", "local_path",
]

logger = logging.getLogger("fetch_encode")


# ----------------------------------------------------------------------------
# Request loading
# ----------------------------------------------------------------------------

def load_request(path):
    with open(path) as f:
        request = json.load(f)
    missing = [k for k in ["name", "experiment_filters", "file_filters", "out_dir"] if k not in request]
    if missing:
        raise ValueError(f"Request {path} is missing required keys: {missing}")
    request.setdefault("exclude_audits", DEFAULT_EXCLUDE_AUDITS)
    return request


# ----------------------------------------------------------------------------
# ENCODE search
# ----------------------------------------------------------------------------

def make_session():
    session = requests.Session()
    retry = Retry(total=5, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers.update({"Accept": "application/json"})
    return session


def build_search_params(experiment_filters):
    """Turn experiment_filters into ENCODE query params; list values become repeated (OR) params."""
    params = [("type", "Experiment")]
    for key, value in experiment_filters.items():
        values = value if isinstance(value, list) else [value]
        params.extend((key, str(v)) for v in values)
    params += [("frame", "embedded"), ("limit", "all"), ("format", "json")]
    return params


def search_experiments(experiment_filters, session=None):
    session = session or make_session()
    resp = session.get(f"{ENCODE_BASE}/search/", params=build_search_params(experiment_filters), timeout=300)
    # ENCODE answers an empty search with a 404 that still carries a JSON body
    if resp.status_code == 404:
        return []
    resp.raise_for_status()
    return resp.json()["@graph"]


# ----------------------------------------------------------------------------
# Selection logic (pure: operates on ENCODE JSON objects)
# ----------------------------------------------------------------------------

def get_nested(obj, dotted_key):
    for key in dotted_key.split("."):
        if not isinstance(obj, dict):
            return None
        obj = obj.get(key)
    return obj


def value_matches(actual, wanted):
    """List-valued fields (e.g. biological_replicates) must equal `wanted`; otherwise a list `wanted` means OR."""
    if isinstance(actual, list):
        wanted = wanted if isinstance(wanted, list) else [wanted]
        return sorted(actual) == sorted(wanted)
    if isinstance(wanted, list):
        return actual in wanted
    return actual == wanted


def file_matches(file_obj, file_filters):
    return all(value_matches(get_nested(file_obj, k), v) for k, v in file_filters.items())


def select_files(experiment, file_filters):
    return [f for f in experiment.get("files", []) if file_matches(f, file_filters)]


def failing_audits(experiment, exclude_audits):
    """Return 'LEVEL: category' strings for every audit at an excluded level."""
    audits = experiment.get("audit", {})
    return [f"{level}: {a['category']}" for level in exclude_audits for a in audits.get(level, [])]


def sanitize_term_name(term_name):
    return re.sub(r"[^\w.-]+", "_", term_name.strip().lower()).strip("_")


def requested_organ(experiment, requested_slims):
    """The single requested organ slim this experiment belongs to (None if the request has no organ filter)."""
    if not requested_slims:
        return None
    slims = experiment["biosample_ontology"].get("organ_slims", [])
    matched = [s for s in requested_slims if s in slims]
    if len(matched) != 1:
        raise ValueError(
            f"{experiment['accession']} matches {len(matched)} requested organs {matched} "
            f"(experiment organ_slims: {slims}); cannot pick a single output directory"
        )
    return matched[0]


def experiment_dir(out_dir, organ, experiment):
    term = sanitize_term_name(experiment["biosample_ontology"]["term_name"])
    parts = [out_dir] + ([sanitize_term_name(organ)] if organ else []) + [term, experiment["accession"]]
    return os.path.join(*parts)


def _unique_join(values):
    return ";".join(dict.fromkeys(str(v) for v in values if v not in (None, "")))


def experiment_metadata(experiment, organ):
    biosamples = [get_nested(r, "library.biosample") or {} for r in experiment.get("replicates", [])]
    audits = experiment.get("audit", {})
    audit_cols = {
        f"audit_{level.lower()}": _unique_join(a["category"] for a in audits.get(level, []))
        for level in REPORTED_AUDIT_LEVELS
    }
    ontology = experiment["biosample_ontology"]
    return {
        "experiment": experiment["accession"],
        "organ": organ,
        "term_name": ontology["term_name"],
        "term_id": ontology.get("term_id"),
        "organ_slims": ";".join(ontology.get("organ_slims", [])),
        "biosample_summary": experiment.get("biosample_summary"),
        "donors": _unique_join(get_nested(b, "donor.accession") for b in biosamples),
        "ages": _unique_join(b.get("age_display") for b in biosamples),
        "sexes": _unique_join(b.get("sex") for b in biosamples),
        "lab": get_nested(experiment, "lab.title"),
        "award": get_nested(experiment, "award.rfa"),
        "assay": experiment.get("assay_term_name"),
        **audit_cols,
    }


def file_metadata(file_obj, exp_dir):
    return {
        "file": file_obj["accession"],
        "output_type": file_obj.get("output_type"),
        "file_format": file_obj.get("file_format"),
        "file_format_type": file_obj.get("file_format_type"),
        "assembly": file_obj.get("assembly"),
        "biological_replicates": ";".join(str(r) for r in file_obj.get("biological_replicates", [])),
        "preferred_default": file_obj.get("preferred_default"),
        "file_size": file_obj.get("file_size"),
        "md5sum": file_obj.get("md5sum"),
        "url": f"{ENCODE_BASE}{file_obj['href']}",
        "local_path": os.path.join(exp_dir, os.path.basename(file_obj["href"])),
    }


def plan_request(request, experiments):
    """Decide what happens to every experiment; returns manifest rows with status 'to_download' for files to fetch."""
    requested_slims = request["experiment_filters"].get(ORGAN_FILTER_KEY)
    if isinstance(requested_slims, str):
        requested_slims = [requested_slims]

    rows = []
    for exp in experiments:
        organ = requested_organ(exp, requested_slims)
        meta = experiment_metadata(exp, organ)

        failed = failing_audits(exp, request["exclude_audits"])
        if failed:
            rows.append({**meta, "status": "excluded_audit", "reason": "; ".join(failed)})
            continue

        files = select_files(exp, request["file_filters"])
        if not files:
            rows.append({**meta, "status": "no_matching_file", "reason": "no file matched file_filters"})
            continue
        if len(files) > 1:
            logger.warning("%s: %d files matched file_filters; downloading all: %s",
                           exp["accession"], len(files), [f["accession"] for f in files])

        exp_dir = experiment_dir(request["out_dir"], organ, exp)
        for f in files:
            if f.get("assembly") != EXPECTED_ASSEMBLY:
                logger.warning("%s/%s has assembly %s, not %s",
                               exp["accession"], f["accession"], f.get("assembly"), EXPECTED_ASSEMBLY)
            rows.append({**meta, **file_metadata(f, exp_dir), "status": "to_download", "reason": ""})

    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


# ----------------------------------------------------------------------------
# Downloading
# ----------------------------------------------------------------------------

def md5sum(path, chunk_size=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url, dest, expected_md5, session=None):
    """Download url to dest unless dest already exists with the expected md5. Returns 'present' or 'downloaded'."""
    if os.path.exists(dest) and md5sum(dest) == expected_md5:
        return "present"

    session = session or make_session()
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    with session.get(url, stream=True, timeout=300) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                f.write(chunk)

    got = md5sum(tmp)
    if got != expected_md5:
        os.remove(tmp)
        raise IOError(f"md5 mismatch for {url}: expected {expected_md5}, got {got}")
    os.replace(tmp, dest)
    return "downloaded"


def manifest_path(request):
    return os.path.join(request["out_dir"], f"{request['name']}.manifest.tsv")


def run_request(request, dry_run=False, session=None):
    session = session or make_session()
    experiments = search_experiments(request["experiment_filters"], session=session)
    logger.info("%s: ENCODE returned %d experiments", request["name"], len(experiments))

    manifest = plan_request(request, experiments)
    if dry_run:
        return manifest

    to_download = manifest.index[manifest["status"] == "to_download"]
    for n, i in enumerate(to_download, 1):
        row = manifest.loc[i]
        result = download_file(row["url"], row["local_path"], row["md5sum"], session=session)
        logger.info("[%d/%d] %s %s -> %s", n, len(to_download), result, row["file"], row["local_path"])
        manifest.loc[i, "status"] = "downloaded"

    os.makedirs(request["out_dir"], exist_ok=True)
    manifest.to_csv(manifest_path(request), sep="\t", index=False)
    logger.info("Wrote manifest %s", manifest_path(request))
    return manifest


def summarize(manifest):
    lines = [manifest["status"].value_counts().to_string()]
    files = manifest[manifest["file"].notna()]
    if len(files):
        lines.append(files.groupby(["organ", "term_name"], dropna=False).size().to_string())
    skipped = manifest[~manifest["status"].isin(["to_download", "downloaded"])]
    if len(skipped):
        lines.append(skipped[["experiment", "term_name", "status", "reason"]].to_string(index=False))
    return "\n\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("request", help="Path to a download request JSON")
    parser.add_argument("--dry-run", action="store_true", help="Search and print the plan; download and write nothing")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    request = load_request(args.request)
    manifest = run_request(request, dry_run=args.dry_run)
    print(summarize(manifest))


if __name__ == "__main__":
    main()
