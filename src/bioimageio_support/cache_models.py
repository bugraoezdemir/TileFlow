"""
cache_models.py
===============
Download BioImage.IO models into ~/.zoo_models/<nickname>/
replicating exactly the server's /api/cache-model logic.

Usage:
    .\.venv\Scripts\python.exe cache_models.py
"""

import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests
import yaml

ZOO_CACHE_DIR = Path.home() / ".zoo_models"

BIOIMAGE_IO_RDF_BASE = (
    "https://raw.githubusercontent.com/bioimage-io/"
    "collection-bioimage-io/gh-pages/rdfs"
)
WEIGHT_FORMAT_PRIORITY = ("pytorch_state_dict", "torchscript", "onnx")
REQUEST_RETRIES = 4
RETRY_BACKOFF_SECONDS = 2

MODELS_TO_CACHE = [
    ("pioneering-rhino",
     "https://uk1s3.embassy.ebi.ac.uk/public-datasets/bioimage.io/pioneering-rhino/1/files/rdf.yaml"),
    ("laid-back-lobster",
     "https://uk1s3.embassy.ebi.ac.uk/public-datasets/bioimage.io/laid-back-lobster/1/files/rdf.yaml"),
    ("joyful-deer",
     "https://uk1s3.embassy.ebi.ac.uk/public-datasets/bioimage.io/joyful-deer/1/files/rdf.yaml"),
]


def _clean_yaml(text: str) -> str:
    """Strip BOM and remove YAML anchors/aliases that confuse PyYAML."""
    text = text.lstrip("\ufeff")
    text = re.sub(r" &\S+", "", text)   # strip anchors
    text = re.sub(r"\*\S+", '""', text)  # replace aliases with empty string
    return text


def _normalize_relative_source(source: str) -> str:
    return source.split("?", 1)[0].lstrip("./").replace("\\", "/")


def _collect_runtime_sources(weights_section: dict) -> list[tuple[dict, str, str, str]]:
    runtime_sources = []
    if not isinstance(weights_section, dict):
        return runtime_sources

    for fmt_name, fmt_info in weights_section.items():
        if not isinstance(fmt_info, dict):
            continue

        weight_source = fmt_info.get("source", "")
        if isinstance(weight_source, str) and weight_source:
            runtime_sources.append((fmt_info, "source", weight_source, fmt_name))

        architecture = fmt_info.get("architecture")
        if isinstance(architecture, dict):
            architecture_source = architecture.get("source", "")
            if isinstance(architecture_source, str) and architecture_source:
                runtime_sources.append((architecture, "source", architecture_source, f"{fmt_name}:architecture"))

    return runtime_sources


def _select_preferred_weights(weights_section: dict) -> dict:
    if not isinstance(weights_section, dict):
        return {}

    for weight_format in WEIGHT_FORMAT_PRIORITY:
        weight_spec = weights_section.get(weight_format)
        if isinstance(weight_spec, dict):
            return {weight_format: weight_spec}

    return {}


def _download_asset(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_error = None
    for attempt in range(1, REQUEST_RETRIES + 1):
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                downloaded = 0
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total:
                            pct = int(100 * downloaded / total)
                            print(f"\r      {pct:3d}%  {downloaded/1e6:.1f}/{total/1e6:.1f} MB", end="", flush=True)
            if total:
                print()
            return
        except Exception as exc:
            last_error = exc
            if dest.exists():
                dest.unlink()
            if attempt == REQUEST_RETRIES:
                break
            print(f"\n      retrying download ({attempt}/{REQUEST_RETRIES}) after error: {exc}")
            import time
            time.sleep(RETRY_BACKOFF_SECONDS * attempt)

    raise RuntimeError(f"Failed to download {url}: {last_error}")


def _fetch_text(url: str, timeout: int = 20) -> str:
    last_error = None
    for attempt in range(1, REQUEST_RETRIES + 1):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            if not response.content.strip():
                raise RuntimeError("empty response")
            return response.content.decode("utf-8", errors="replace")
        except Exception as exc:
            last_error = exc
            if attempt == REQUEST_RETRIES:
                break
            print(f"    retrying rdf fetch ({attempt}/{REQUEST_RETRIES}) for {url}: {exc}")
            import time
            time.sleep(RETRY_BACKOFF_SECONDS * attempt)

    raise RuntimeError(f"Failed to fetch {url}: {last_error}")


def cache_model(model_id: str, rdf_source: str) -> None:
    model_dir = ZOO_CACHE_DIR / model_id
    model_dir.mkdir(parents=True, exist_ok=True)
    if (model_dir / "rdf.yaml").exists():
        print("  Existing cache found — verifying and repairing missing runtime files.")
    print(f"  Fetching rdf.yaml …")

    rdf_urls = [
        rdf_source,
        f"{BIOIMAGE_IO_RDF_BASE}/{model_id}/rdf.yaml",
        f"https://uk1s3.embassy.ebi.ac.uk/public-datasets/bioimage.io/{model_id}/rdf.yaml",
    ]
    rdf_content = None
    for url in rdf_urls:
        if not url:
            continue
        try:
            rdf_content = _fetch_text(url, timeout=30)
            print(f"    Got rdf.yaml from {url}")
            break
        except Exception as e:
            print(f"    {url}: {e}")

    if not rdf_content:
        shutil.rmtree(model_dir, ignore_errors=True)
        raise RuntimeError(f"Could not fetch rdf.yaml for '{model_id}'")

    rdf_dict = yaml.safe_load(_clean_yaml(rdf_content))
    model_name = rdf_dict.get("name", model_id)
    print(f"  Name: {model_name}")

    # Base URL for resolving relative weight sources
    rdf_base_url = rdf_source.rsplit("/", 1)[0] + "/"

    # Collect runtime-critical files: weights plus any referenced architecture code.
    weights_section = _select_preferred_weights(rdf_dict.get("weights", {}))
    if not weights_section:
        shutil.rmtree(model_dir, ignore_errors=True)
        raise RuntimeError(f"No supported weight formats found for '{model_id}'")
    rdf_dict["weights"] = weights_section
    sources = _collect_runtime_sources(weights_section)

    print(f"  Runtime files to download: {len(sources)}")
    failed_downloads = []
    for source_owner, source_key, src, source_label in sources:
        if src.startswith("http"):
            rel_path = src.rsplit("/", 1)[-1].split("?")[0] or source_label.replace(":", "_")
            url = src
        else:
            rel_path = _normalize_relative_source(src)
            url = rdf_base_url + rel_path

        dest = model_dir / rel_path
        if dest.exists():
            print(f"    {rel_path} already present, skipping download.")
            source_owner[source_key] = rel_path
            continue
        print(f"    Downloading [{source_label}] {rel_path} …")
        try:
            _download_asset(url, dest)
            source_owner[source_key] = rel_path
        except Exception as e:
            print(f"\n    WARNING: failed to download {rel_path}: {e}")
            if dest.exists():
                dest.unlink()
            failed_downloads.append((rel_path, url, str(e)))

    if failed_downloads:
        shutil.rmtree(model_dir, ignore_errors=True)
        failed_summary = "; ".join(f"{rel_path} <- {url}" for rel_path, url, _ in failed_downloads)
        raise RuntimeError(
            "Required model files could not be downloaded: "
            f"{failed_summary}"
        )

    # Save patched rdf.yaml (weight sources now relative)
    (model_dir / "rdf.yaml").write_text(
        yaml.dump(rdf_dict, allow_unicode=True, default_flow_style=False),
        encoding="utf-8",
    )

    size_mb = round(
        sum(p.stat().st_size for p in model_dir.rglob("*") if p.is_file()) / 1e6, 1
    )
    meta = {
        "id": model_id,
        "name": model_name,
        "cached_at": datetime.now(timezone.utc).isoformat(),
        "size_mb": size_mb,
    }
    (model_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    print(f"  Done — {size_mb} MB cached to {model_dir}")


def main():
    ZOO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    errors = []
    for model_id, rdf_source in MODELS_TO_CACHE:
        print(f"\n{'='*60}")
        print(f"Caching: {model_id}")
        print(f"{'='*60}")
        try:
            cache_model(model_id, rdf_source)
        except Exception as e:
            print(f"  ERROR: {e}")
            errors.append((model_id, str(e)))

    print(f"\n\nDone. Cached {len(MODELS_TO_CACHE) - len(errors)}/{len(MODELS_TO_CACHE)} models.")
    if errors:
        for m, e in errors:
            print(f"  FAILED: {m}: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
