"""End-to-end EDA pipeline.

Usage::

    python -m anpr.eda.run --data-root datasets --out reports/eda

Outputs (all under ``--out``):

* ``index.html``          self-contained interactive-free dashboard
* ``eda_report.md``       the same content as Markdown
* ``summary.json``        machine-readable headline numbers
* ``figures/*.png``       every plot and sample gallery
* ``tables/*.csv``        image / plate / vehicle / anomaly / duplicate tables
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from anpr.data.layout import DEFAULT_AR_THRESHOLD
from anpr.data.registry import DATASETS, load_all
from anpr.eda import gallery, plots
from anpr.eda.anomalies import PLATE_MIN_HEIGHT_PX, PLATE_SMALL_HEIGHT_PX, find_anomalies
from anpr.eda.report import render_html, render_markdown
from anpr.eda.stats import (
    calibrate_layout_threshold,
    character_frequencies,
    overview,
    percentiles,
    positional_class_matrix,
)
from anpr.eda.tables import EdaTables, build_tables

logger = logging.getLogger("anpr.eda")


def _pct(num: float, den: float) -> str:
    return f"{100 * num / den:.1f}%" if den else "n/a"


def build_findings(t: EdaTables, anomalies: pd.DataFrame, dups: pd.DataFrame, calib) -> list[str]:
    """Turn the numbers into plain-language findings (data-driven, not hard-coded)."""
    f: list[str] = []
    p, v, im = t.plates, t.vehicles, t.images
    if not p.empty:
        two = (p.layout == "two_line").sum()
        f.append(
            f"{len(p)} plates, {two} ({_pct(two, len(p))}) two-line. Two-line share by source: "
            + ", ".join(f"{s}={_pct((g.layout == 'two_line').sum(), len(g))}" for s, g in p.groupby("source"))
            + "."
        )
        if calib:
            c = calib.confusion
            f.append(
                f"Layout from aspect ratio: best threshold {calib.threshold:.2f} on {calib.n_labelled} "
                f"annotated plates gives balanced accuracy {calib.balanced_accuracy:.1%} "
                f"({c['fn_two']} two-line plates look single-line, "
                f"{c['fn_single']} single-line look two-line). "
                + (
                    "Geometry alone is not a reliable layout label -> the OCR must handle both layouts "
                    "itself rather than being routed by a box-shape rule."
                    if calib.balanced_accuracy < 0.95
                    else "Geometry is a usable layout prior, but the OCR should still not depend on it."
                )
            )
        tiny = (p.box_h < PLATE_MIN_HEIGHT_PX).sum()
        small = ((p.box_h >= PLATE_MIN_HEIGHT_PX) & (p.box_h < PLATE_SMALL_HEIGHT_PX)).sum()
        med = p.groupby("layout").box_h.median().round(0).to_dict()
        f.append(
            f"Resolution bottleneck: {tiny} plates ({_pct(tiny, len(p))}) are "
            f"< {PLATE_MIN_HEIGHT_PX}px tall and "
            f"{small} more are < {PLATE_SMALL_HEIGHT_PX}px. Median plate height by layout: {med}. "
            "Two-line plates halve the per-character height, so they hit the bottleneck first."
        )
        texted = p[p.has_text]
        invalid = (~texted.valid_format).sum()
        f.append(
            f"Transcriptions: {len(texted)}/{len(p)} plates have text; "
            f"{invalid} ({_pct(invalid, len(texted))}) "
            "fail the Indian registration grammar or state-code check - these are either annotation noise "
            "or genuinely non-standard plates (army, temporary, old formats) and are listed in anomalies.csv."
        )
        if "light" in p and (p.light == "night").any():
            night = p[p.light == "night"].crop_sharpness.median()
            day = p[p.light == "day"].crop_sharpness.median()
            f.append(
                f"Night plates: median crop sharpness {night:.0f} vs {day:.0f} by day "
                "(Laplacian variance at 32px height) - night is a distinct sub-domain "
                "(IR glare, motion blur)."
            )
    if not v.empty:
        cls = v.category.value_counts()
        f.append(
            "Vehicle class imbalance (canonical): "
            + ", ".join(f"{k}={n} ({_pct(n, len(v))})" for k, n in cls.items())
            + f". Max/min ratio {cls.max() / max(cls.min(), 1):.0f}x."
        )
        small = (v.sqrt_area < 32).sum()
        f.append(
            f"{_pct(small, len(v))} of vehicle boxes are COCO-'small' (sqrt area < 32px) "
            "in 1080p CCTV frames; "
            f"median {v.groupby('uid').size().median():.0f} vehicles per frame. MLFF needs high input "
            "resolution or tiling for the plate stage - the plate on a small vehicle is a few pixels tall."
        )
    if not dups.empty:
        leak = int(dups.cross_split.sum())
        f.append(
            f"{len(dups)} near-duplicate image pairs found; {leak} cross the train/val boundary (leakage)."
        )
    else:
        f.append("No near-duplicate images found (dHash <= 4 bits) - no train/val leakage by duplication.")
    if not anomalies.empty:
        errs = (anomalies.severity == "error").sum()
        f.append(f"{len(anomalies)} anomaly rows ({errs} errors); see anomalies.csv for every instance.")
    unreadable = (~im.readable).sum() if not im.empty else 0
    if unreadable:
        f.append(f"{unreadable} images could not be decoded.")
    return f


def run(data_root: Path, out: Path, val_fraction: float = 0.2) -> dict:
    """Run the full EDA and return the summary dict."""
    figs_dir, tables_dir = out / "figures", out / "tables"
    figs_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    records = load_all(data_root, val_fraction=val_fraction)
    if not records:
        raise SystemExit(f"no data found under {data_root}; run `python -m anpr.data.download` first")

    # Pass 1 with the default threshold, calibrate on annotated layouts, then
    # re-resolve aspect-ratio-derived layouts with the calibrated threshold.
    t = build_tables(records, ar_threshold=DEFAULT_AR_THRESHOLD)
    calib = calibrate_layout_threshold(t.plates) if not t.plates.empty else None
    threshold = calib.threshold if calib else DEFAULT_AR_THRESHOLD
    if not t.plates.empty:
        ar_rows = t.plates.layout_source == "aspect_ratio"
        pred = t.plates.aspect_ratio.map(lambda a: "single_line" if a >= threshold else "two_line")
        t.plates.loc[ar_rows, "layout"] = pred[ar_rows]
        t.plates["layout_ar_pred"] = pred

    anomalies, dups = find_anomalies(t)

    for name, df in [
        ("images", t.images),
        ("plates", t.plates),
        ("vehicles", t.vehicles),
        ("anomalies", anomalies),
        ("near_duplicates", dups),
    ]:
        df.to_csv(tables_dir / f"{name}.csv", index=False)

    ov = overview(t.images, t.plates, t.vehicles)
    figures: dict[str, tuple[Path | None, str]] = {
        "splits": (plots.plot_split_overview(ov, figs_dir / "01_splits.png"), "Images per source and split"),
    }
    if not t.vehicles.empty:
        figures["vcls"] = (
            plots.plot_vehicle_classes(t.vehicles, figs_dir / "02_vehicle_classes.png"),
            "Vehicle class distribution",
        )
        figures["vsize"] = (
            plots.plot_vehicle_sizes(t.vehicles, figs_dir / "03_vehicle_sizes.png"),
            "Vehicle scale per class",
        )
        figures["density"] = (
            plots.plot_objects_per_image(t.images, figs_dir / "04_density.png"),
            "Vehicles per frame",
        )
    if not t.plates.empty:
        figures["layout"] = (
            plots.plot_layout_by_source(t.plates, figs_dir / "05_layout.png"),
            "1-line vs 2-line per source",
        )
        figures["ar"] = (
            plots.plot_aspect_ratio(t.plates, threshold, figs_dir / "06_aspect_ratio.png"),
            "Plate aspect ratio by layout",
        )
        figures["height"] = (
            plots.plot_plate_height(t.plates, figs_dir / "07_plate_height.png"),
            "Plate height (OCR resolution)",
        )
        if t.plates.has_text.any():
            figures["len"] = (
                plots.plot_char_length(t.plates, figs_dir / "08_char_length.png"),
                "Text length by layout",
            )
            freq = character_frequencies(t.plates.text.replace("", pd.NA))
            figures["chars"] = (
                plots.plot_char_frequency(freq, figs_dir / "09_char_freq.png"),
                "Character frequency",
            )
            figures["states"] = (plots.plot_state_codes(t.plates, figs_dir / "10_states.png"), "State codes")
        figures["pos"] = (
            plots.plot_plate_positions(t.plates, figs_dir / "11_plate_positions.png"),
            "Plate positions",
        )
        figures["psharp"] = (
            plots.plot_plate_sharpness(t.plates, figs_dir / "13_plate_sharpness.png"),
            "Plate sharpness by lighting",
        )
    figures["quality"] = (
        plots.plot_image_quality(t.images, figs_dir / "12_image_quality.png"),
        "Brightness vs sharpness",
    )
    figures["res"] = (plots.plot_resolutions(t.images, figs_dir / "14_resolutions.png"), "Image resolutions")
    if not anomalies.empty:
        figures["anom"] = (
            plots.plot_anomaly_counts(anomalies, figs_dir / "15_anomalies.png"),
            "Anomalies by kind",
        )

    # Challenging-sample galleries.
    p = t.plates
    if not p.empty:
        figures["g_small"] = (
            gallery.plate_gallery(
                p.nsmallest(12, "box_h"),
                t.images,
                "Smallest plates (resolution bottleneck)",
                figs_dir / "g1_smallest.png",
            ),
            "Smallest plates",
        )
        two = (
            p[p.layout == "two_line"].sample(min(12, (p.layout == "two_line").sum()), random_state=0)
            if (p.layout == "two_line").any()
            else p.head(0)
        )
        figures["g_two"] = (
            gallery.plate_gallery(two, t.images, "Two-line plates", figs_dir / "g2_two_line.png"),
            "Two-line samples",
        )
        figures["g_inv"] = (
            gallery.plate_gallery(
                p[p.has_text & ~p.valid_format],
                t.images,
                "Text failing the Indian plate grammar",
                figs_dir / "g3_invalid_text.png",
            ),
            "Invalid-format transcriptions",
        )
        figures["g_mis"] = (
            gallery.plate_gallery(
                p[(p.layout_source == "annotation") & (p.layout != p.layout_ar_pred)],
                t.images,
                "Layout label disagrees with box geometry",
                figs_dir / "g4_layout_mismatch.png",
            ),
            "Layout vs geometry mismatch",
        )
        night = p[p.light == "night"].nsmallest(12, "crop_sharpness")
        figures["g_night"] = (
            gallery.plate_gallery(night, t.images, "Blurriest night plates", figs_dir / "g5_night_blur.png"),
            "Night / blur",
        )
    if not t.vehicles.empty:
        dense = t.images[t.images.n_vehicles > 0].nlargest(1, "n_vehicles").uid.tolist()
        sparse = t.images[t.images.n_vehicles > 0].sample(2, random_state=1).uid.tolist()
        figures["g_scene"] = (
            gallery.scene_gallery(
                t.vehicles,
                t.images,
                "UVH-26 frames: densest + random",
                figs_dir / "g6_scenes.png",
                dense + sparse,
            ),
            "Vehicle scenes",
        )

    findings = build_findings(t, anomalies, dups, calib)
    headline = {
        "images": len(t.images),
        "plates": len(t.plates),
        "two-line plates": int((t.plates.layout == "two_line").sum()) if not t.plates.empty else 0,
        "vehicle boxes": len(t.vehicles),
        "anomaly rows": len(anomalies),
        "AR layout threshold": round(threshold, 2),
    }
    summary = {
        "headline": headline,
        "sources": {
            k: {"title": s.title, "role": s.role, "license": s.license, "url": s.url}
            for k, s in DATASETS.items()
        },
        "layout_calibration": calib.__dict__ if calib else None,
        "plate_height_px": (
            {lay: percentiles(g.box_h) for lay, g in t.plates.groupby("layout")} if not t.plates.empty else {}
        ),
        "plate_aspect_ratio": (
            {lay: percentiles(g.aspect_ratio) for lay, g in t.plates.groupby("layout")}
            if not t.plates.empty
            else {}
        ),
        "anomalies_by_kind": anomalies.groupby("kind").size().to_dict() if not anomalies.empty else {},
        "findings": findings,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    report_tables = {"Overview (source x split)": ov}
    if not anomalies.empty:
        report_tables["Anomaly counts"] = (
            anomalies.groupby(["source", "kind", "severity"]).size().reset_index(name="count")
        )
    if not t.plates.empty and t.plates.has_text.any():
        report_tables["Digit share per character position"] = positional_class_matrix(
            t.plates.text.replace("", pd.NA)
        ).round(3)
        report_tables["Most common character patterns"] = (
            t.plates[t.plates.has_text]
            .groupby(["layout", "pattern"])
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
        )
    render_html(summary, figures, report_tables, findings, out / "index.html")
    render_markdown(summary, figures, report_tables, findings, out / "eda_report.md")
    logger.info("EDA written to %s", out)
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description="Run the ANPR dataset EDA.")
    ap.add_argument("--data-root", type=Path, default=Path("datasets"))
    ap.add_argument("--out", type=Path, default=Path("reports/eda"))
    ap.add_argument("--val-fraction", type=float, default=0.2)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    summary = run(args.data_root, args.out, args.val_fraction)
    print(json.dumps(summary["headline"], indent=2))
    for i, line in enumerate(summary["findings"], 1):
        print(f"{i}. {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
