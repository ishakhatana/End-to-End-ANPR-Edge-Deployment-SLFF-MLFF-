"""Download the open datasets used by this project.

Usage::

    python -m anpr.data.download --data-root datasets            # everything
    python -m anpr.data.download --sources witvix_trucks --uvh-images 500

No account or token is needed: the Witvix sample is a public Kaggle dataset
(downloaded through Kaggle's public dataset-download endpoint), DataCluster
and UVH-26 are public Hugging Face repos. If ``HF_TOKEN`` is set it is used.

UVH-26 is ~26k 1080p images; we download only a reproducible subset of the
validation split (``--uvh-images``, chosen by a stable hash of the file name),
which is plenty for EDA and keeps the container download small. The images
are never redistributed with this repository (see each licence).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import zipfile
from pathlib import Path

import requests

from anpr.data.splits import stable_hash

logger = logging.getLogger("anpr.download")

KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/{slug}"
WITVIX_SLUG = "witvixsystem/indian-truck-license-plates-sample"
DATACLUSTER_REPO = "Dataclusterlabspvtltd/indian-number-plates-dataset"
UVH_REPO = "iisc-aim/UVH-26"
UVH_REVISION = "v1.0"
UVH_SPLIT_DIR = "UVH-26-Val"
UVH_JSON = "UVH-26-MV-Val.json"


def _done_marker(dest: Path) -> Path:
    return dest / ".download_complete"


def download_witvix(dest: Path, force: bool = False) -> None:
    """Fetch the Witvix Kaggle zip and extract it into ``dest``."""
    if _done_marker(dest).exists() and not force:
        logger.info("witvix already present at %s", dest)
        return
    dest.mkdir(parents=True, exist_ok=True)
    zip_path = dest / "witvix.zip"
    url = KAGGLE_URL.format(slug=WITVIX_SLUG)
    logger.info("downloading %s", url)
    with requests.get(url, stream=True, timeout=120, allow_redirects=True) as resp:
        resp.raise_for_status()
        with zip_path.open("wb") as fh:
            shutil.copyfileobj(resp.raw, fh, length=1 << 20)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
    zip_path.unlink()
    _done_marker(dest).touch()


def download_datacluster(dest: Path, force: bool = False) -> None:
    """Snapshot the DataCluster HF dataset repo into ``dest``."""
    from huggingface_hub import snapshot_download

    if _done_marker(dest).exists() and not force:
        logger.info("datacluster already present at %s", dest)
        return
    snapshot_download(
        repo_id=DATACLUSTER_REPO,
        repo_type="dataset",
        local_dir=dest,
        token=os.environ.get("HF_TOKEN"),
    )
    _done_marker(dest).touch()


def select_subset(file_names: list[str], n: int) -> list[str]:
    """Reproducibly pick ``n`` file names (lowest stable hash first)."""
    return sorted(file_names, key=stable_hash)[:n]


def download_uvh26(dest: Path, n_images: int, force: bool = False) -> None:
    """Download the UVH-26 val annotations plus a stable subset of images."""
    from huggingface_hub import HfApi, hf_hub_download

    token = os.environ.get("HF_TOKEN")
    split_dir = dest / UVH_SPLIT_DIR
    images_dir = split_dir / "images"
    marker = _done_marker(dest)
    if marker.exists() and marker.read_text() == str(n_images) and not force:
        logger.info("uvh26 subset (%d) already present", n_images)
        return
    json_local = hf_hub_download(
        UVH_REPO,
        f"{UVH_SPLIT_DIR}/{UVH_JSON}",
        repo_type="dataset",
        revision=UVH_REVISION,
        token=token,
        local_dir=dest,
    )
    coco = json.loads(Path(json_local).read_text(encoding="utf-8"))
    wanted = select_subset([im["file_name"] for im in coco["images"]], n_images)

    # Map basename -> path inside the repo (file_name may omit sub-folders).
    api = HfApi(token=token)
    repo_paths: dict[str, str] = {}
    for entry in api.list_repo_tree(
        UVH_REPO,
        path_in_repo=f"{UVH_SPLIT_DIR}/images",
        repo_type="dataset",
        revision=UVH_REVISION,
        recursive=True,
    ):
        p = getattr(entry, "path", "")
        if p.lower().endswith((".png", ".jpg", ".jpeg")):
            rel = p.split(f"{UVH_SPLIT_DIR}/images/", 1)[-1]
            repo_paths.setdefault(rel, p)
            repo_paths.setdefault(Path(rel).name, p)

    images_dir.mkdir(parents=True, exist_ok=True)
    missing = 0
    for i, name in enumerate(wanted, 1):
        target = images_dir / name
        if target.is_file():
            continue
        repo_path = repo_paths.get(name) or repo_paths.get(Path(name).name)
        if repo_path is None:
            missing += 1
            continue
        cached = hf_hub_download(UVH_REPO, repo_path, repo_type="dataset", revision=UVH_REVISION, token=token)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, target)
        if i % 50 == 0:
            logger.info("uvh26: %d/%d images", i, len(wanted))
    if missing:
        logger.warning("uvh26: %d selected images not found in repo tree", missing)
    marker.write_text(str(n_images))


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["witvix_trucks", "datacluster_plates", "uvh26"],
        choices=["witvix_trucks", "datacluster_plates", "uvh26"],
    )
    parser.add_argument("--uvh-images", type=int, default=600)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    jobs = {
        "witvix_trucks": lambda d: download_witvix(d, args.force),
        "datacluster_plates": lambda d: download_datacluster(d, args.force),
        "uvh26": lambda d: download_uvh26(d, args.uvh_images, args.force),
    }
    failed = []
    for key in args.sources:
        try:
            jobs[key](args.data_root / key)
        except Exception as exc:  # noqa: BLE001 - report and continue with other sources
            logger.error("failed to download %s: %s", key, exc)
            failed.append(key)
    if failed:
        logger.error("sources that failed: %s", ", ".join(failed))
    return 1 if len(failed) == len(args.sources) else 0


if __name__ == "__main__":
    sys.exit(main())
