"""Download the open datasets used by this project.

Usage::

    python -m anpr.data.download --data-root datasets            # everything
    python -m anpr.data.download --sources uvh26 --uvh-train-images 1000

No account or token is needed: Witvix and Sai Sirisha et al. are public Kaggle
datasets (fetched through Kaggle's public dataset-download endpoint), DataCluster
and UVH-26 are public Hugging Face repos. If ``HF_TOKEN`` is set it is used.

UVH-26 is ~26k 1080p images; we download only reproducible subsets of the
official train and val splits (``--uvh-train-images`` / ``--uvh-val-images``,
chosen by a stable hash of the file name - a smaller subset is always a prefix
of a larger one), which is plenty for EDA and keeps the download small. The images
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from anpr.data.splits import stable_hash

logger = logging.getLogger("anpr.download")

KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/{slug}"
WITVIX_SLUG = "witvixsystem/indian-truck-license-plates-sample"
SAISIRISHAN_SLUG = "saisirishan/indian-vehicle-dataset"
KEDARSAI_SLUG = "kedarsai/indian-license-plates-with-labels"
DEEPAKAT_SLUG = "deepakat002/indian-vehicle-number-plate-yolo-annotation"
DATACLUSTER_REPO = "Dataclusterlabspvtltd/indian-number-plates-dataset"
UVH_REPO = "iisc-aim/UVH-26"
UVH_REVISION = "v1.0"
UVH_REMOTE_IMAGES = "data"  # images live in <split>/data/<shard>/<file_name> on the Hub


CORE_SOURCES = ["witvix_trucks", "saisirishan_plates", "datacluster_plates", "uvh26"]
EXTRA_SOURCES = ["kedarsai_plates", "deepakat002_highway"]  # CC0, plate detection only
ALL_SOURCES = CORE_SOURCES + EXTRA_SOURCES


def _done_marker(dest: Path) -> Path:
    return dest / ".download_complete"


def download_kaggle(slug: str, dest: Path, force: bool = False) -> None:
    """Fetch a public Kaggle dataset zip (no API token needed) into ``dest``."""
    if _done_marker(dest).exists() and not force:
        logger.info("%s already present at %s", slug, dest)
        return
    dest.mkdir(parents=True, exist_ok=True)
    zip_path = dest / "download.zip"
    url = KAGGLE_URL.format(slug=slug)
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


def _uvh_split(
    dest: Path, split_dir: str, json_name: str, n_images: int, token: str | None, workers: int = 8
) -> None:
    """Download one UVH-26 split's MV annotations plus a stable image subset."""
    from huggingface_hub import HfApi, hf_hub_download

    json_local = hf_hub_download(
        UVH_REPO,
        f"{split_dir}/{json_name}",
        repo_type="dataset",
        revision=UVH_REVISION,
        token=token,
        local_dir=dest,
    )
    coco = json.loads(Path(json_local).read_text(encoding="utf-8"))
    wanted = select_subset([im["file_name"] for im in coco["images"]], n_images)

    # Map file name -> path inside the repo (images are sharded in data/<NNN>/).
    repo_paths: dict[str, str] = {}
    for entry in HfApi(token=token).list_repo_tree(
        UVH_REPO,
        path_in_repo=f"{split_dir}/{UVH_REMOTE_IMAGES}",
        repo_type="dataset",
        revision=UVH_REVISION,
        recursive=True,
    ):
        path = getattr(entry, "path", "")
        if path.lower().endswith((".png", ".jpg", ".jpeg")):
            repo_paths.setdefault(Path(path).name, path)

    images_dir = dest / split_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    staging = dest / ".staging"
    todo = [n for n in wanted if not (images_dir / n).is_file()]
    missing = [n for n in todo if Path(n).name not in repo_paths]

    def fetch(name: str) -> None:
        local = hf_hub_download(
            UVH_REPO,
            repo_paths[Path(name).name],
            repo_type="dataset",
            revision=UVH_REVISION,
            token=token,
            local_dir=staging,
        )
        target = images_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(local, target)

    jobs = [n for n in todo if n not in missing]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(fetch, jobs), 1):
            if i % 100 == 0:
                logger.info("uvh26 %s: %d/%d images", split_dir, i, len(jobs))
    shutil.rmtree(staging, ignore_errors=True)
    if missing:
        logger.warning("uvh26 %s: %d selected images not found on the Hub", split_dir, len(missing))


def download_uvh26(dest: Path, n_train: int, n_val: int, force: bool = False) -> None:
    """Download reproducible train/val subsets of UVH-26 (MV consensus labels)."""
    marker = _done_marker(dest)
    tag = f"{n_train}/{n_val}"
    if marker.exists() and marker.read_text() == tag and not force:
        logger.info("uvh26 subset (%s) already present", tag)
        return
    token = os.environ.get("HF_TOKEN")
    for split_dir, json_name, n in (
        ("UVH-26-Train", "UVH-26-MV-Train.json", n_train),
        ("UVH-26-Val", "UVH-26-MV-Val.json", n_val),
    ):
        if n > 0:
            _uvh_split(dest, split_dir, json_name, n, token)
    marker.write_text(tag)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument(
        "--sources",
        nargs="+",
        default=CORE_SOURCES,
        choices=ALL_SOURCES,
        help="default: the four core sources; add kedarsai_plates deepakat002_highway "
        "for the detector-only extras",
    )
    parser.add_argument("--uvh-train-images", type=int, default=600)
    parser.add_argument("--uvh-val-images", type=int, default=300)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    jobs = {
        "witvix_trucks": lambda d: download_kaggle(WITVIX_SLUG, d, args.force),
        "saisirishan_plates": lambda d: download_kaggle(SAISIRISHAN_SLUG, d, args.force),
        "datacluster_plates": lambda d: download_datacluster(d, args.force),
        "kedarsai_plates": lambda d: download_kaggle(KEDARSAI_SLUG, d, args.force),
        "deepakat002_highway": lambda d: download_kaggle(DEEPAKAT_SLUG, d, args.force),
        "uvh26": lambda d: download_uvh26(d, args.uvh_train_images, args.uvh_val_images, args.force),
    }
    failed = []
    for key in args.sources:
        try:
            jobs[key](args.data_root / key)
        except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-exception-caught
            # any failure (network, archive, parser) is reported and the other sources still download
            logger.error("failed to download %s: %s", key, exc)
            failed.append(key)
    if failed:
        logger.error("sources that failed: %s", ", ".join(failed))
    return 1 if len(failed) == len(args.sources) else 0


if __name__ == "__main__":
    sys.exit(main())
