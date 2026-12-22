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

from anpr.data.audit import audit_precision, load_layout_audit
from anpr.data.layout import DEFAULT_AR_THRESHOLD
from anpr.data.registry import DATASETS, load_all
from anpr.eda import gallery, plots
from anpr.eda.anomalies import PLATE_MIN_HEIGHT_PX, PLATE_SMALL_HEIGHT_PX, find_anomalies
from anpr.eda.plate_vehicle import load as load_vehicle_links
from anpr.eda.report import render_html, render_markdown
from anpr.eda.stats import (
    LayoutCalibration,
    calibrate_layout_threshold,
    character_frequencies,
    estimated_char_height,
    overview,
    percentiles,
    positional_class_matrix,
)
from anpr.eda.tables import EdaTables, build_tables

logger = logging.getLogger("anpr.eda")

OFFICIAL_SPLIT_SOURCES = ("uvh26",)  # sources whose published split we keep untouched
MIN_CHAR_PX = 8  # below ~8px character height CRNN-style OCR accuracy collapses


def _pct(num: float, den: float) -> str:
    return f"{100 * num / den:.1f}%" if den else "n/a"


def build_findings(
    t: EdaTables,
    anomalies: pd.DataFrame,
    dups: pd.DataFrame,
    calib: LayoutCalibration | None,
    naive_leak: int = 0,
) -> list[str]:
    """Turn the numbers into plain-language findings (data-driven, not hard-coded)."""
    f: list[str] = []
    p, v, im = t.plates, t.vehicles, t.images
    if not p.empty:
        two = (p.layout == "two_line").sum()
        f.append(
            f"{len(p)} plates, {two} ({_pct(two, len(p))}) two-line. Two-line share by source: "
            + ", ".join(f"{s}={_pct((g.layout == 'two_line').sum(), len(g))}" for s, g in p.groupby("source"))
            + ". Layout provenance: "
            + ", ".join(f"{k}={n}" for k, n in p.layout_source.value_counts().items())
            + "."
        )
        if calib:
            c = calib.confusion
            lo, hi = calib.plateau
            f.append(
                f"Layout vs aspect ratio: on {calib.n_labelled} plates with an annotated layout, "
                f"AR < {calib.threshold:.2f} -> two-line reaches balanced accuracy "
                f"{calib.balanced_accuracy:.1%} (any threshold in [{lo:.2f}, {hi:.2f}] ties; "
                f"{c['fn_two']} two-line misread as single, {c['fn_single']} single misread as two). "
                "These are near-frontal photos; under MLFF perspective a plate's apparent AR shrinks "
                "by cos(yaw), so geometry is a prior for the EDA, not a routing rule for the OCR."
            )
        audit = audit_precision(load_layout_audit())
        if audit["two_line"]["n"]:
            a1, a2 = audit["single_line"], audit["two_line"]
            f.append(
                "Manual audit of the aspect-ratio rule on unlabelled sources (random sample, "
                f"data_audits/layout_audit.csv): 'single_line' precision {a1['correct']}/{a1['n']}, "
                f"'two_line' precision only {a2['correct']}/{a2['n']} ({a2['precision']:.0%}). "
                "Most false two-line calls are single-line plates squeezed by perspective or cropped "
                "boxes. Conclusion: two-line counts for those sources are upper bounds, audited labels "
                "override the rule, and the OCR must be layout-agnostic (no routing by box shape)."
            )
        repeats = p[p.has_text].groupby(["source", "text"]).uid.nunique()
        multi = repeats[repeats > 1]
        if len(multi):
            f.append(
                f"Vehicle identity repeats: {len(multi)} registration numbers appear in more than one image "
                f"({int(multi.sum())} images). Different photos of one vehicle are grouped together for the "
                "split, otherwise the OCR could memorise a plate seen in train and be scored on it in val."
            )
        if "vehicle_group" in p and (p.vehicle_group != "unlinked").any():
            vg = p.vehicle_group.value_counts()
            two = p[p.layout == "two_line"].vehicle_group.value_counts()
            f.append(
                "Plates by vehicle (COCO detector + source prior, audited): "
                + ", ".join(f"{k}={n} ({_pct(n, len(p))})" for k, n in vg.items())
                + ". Two-line plates come from: "
                + ", ".join(f"{k}={n}" for k, n in two.items())
                + ". Two-wheelers - the main source of two-line plates on Indian roads - are only "
                f"{_pct(vg.get('two_wheeler', 0), len(p))} of plates, and real auto-rickshaw plates are "
                "near-absent: the biggest coverage gap in the plate/OCR data."
            )
        tiny = (p.box_h < PLATE_MIN_HEIGHT_PX).sum()
        small = ((p.box_h >= PLATE_MIN_HEIGHT_PX) & (p.box_h < PLATE_SMALL_HEIGHT_PX)).sum()
        low_char = p.groupby("layout").apply(lambda g: _pct((g.est_char_h < MIN_CHAR_PX).sum(), len(g)))
        f.append(
            f"Resolution bottleneck: {tiny} plates ({_pct(tiny, len(p))}) are < {PLATE_MIN_HEIGHT_PX}px "
            f"tall and {small} more are < {PLATE_SMALL_HEIGHT_PX}px. Estimated character height "
            f"< {MIN_CHAR_PX}px (HSRP geometry): "
            + ", ".join(f"{k}={val}" for k, val in low_char.items())
            + ". A two-line plate gives each character ~1/3 of the plate height vs ~1/2 for single-line."
        )
        texted = p[p.has_text]
        invalid = (~texted.valid_format).sum()
        f.append(
            f"Transcriptions: {len(texted)}/{len(p)} plates have text "
            + ", ".join(f"{s}={_pct(g.has_text.sum(), len(g))}" for s, g in p.groupby("source"))
            + f"; {invalid} ({_pct(invalid, len(texted))}) fail the Indian grammar/state-code check."
        )
        bad = texted[~texted.valid_format]
        fixable = bad[bad.repair != ""]
        if len(bad):
            pairs = (
                fixable.repair_pairs.str.split(",").explode().value_counts().head(6)
                if len(fixable)
                else pd.Series(dtype=int)
            )
            f.append(
                f"Label noise is confusable-character noise: {len(fixable)} of {len(bad)} invalid "
                f"transcriptions ({_pct(len(fixable), len(bad))}) become valid plates with <= 2 "
                "grammar-guided swaps; most common swaps "
                + ", ".join(f"{k} x{n}" for k, n in pairs.items())
                + ". The annotators confuse exactly the pairs the OCR will (0/O/D/Q, 8/B), so these "
                "labels are queued for review rather than trusted, and the same grammar repair "
                "becomes the OCR post-processor."
            )
        if "light" in p and (p.light == "night").any():
            night = p[p.light == "night"].crop_sharpness.median()
            day = p[p.light == "day"].crop_sharpness.median()
            f.append(
                f"Night plates (witvix): median crop sharpness {night:.0f} vs {day:.0f} by day "
                "(Laplacian variance at 32px height) - night is a distinct sub-domain "
                "(IR glare, motion blur) and gets its own metric slice."
            )
    if not v.empty:
        cls = v.category.value_counts()
        f.append(
            "Vehicle class imbalance (canonical): "
            + ", ".join(f"{k}={n} ({_pct(n, len(v))})" for k, n in cls.items())
            + f". Max/min ratio {cls.max() / max(cls.min(), 1):.0f}x - heavy vehicles (toll-critical) "
            "are rare; sampling/weighting is needed."
        )
        ph = v.proj_plate_h.dropna()
        f.append(
            f"MLFF scale: median {v.groupby('uid').size().median():.0f} vehicles per 1080p frame; "
            f"vehicle box median sqrt(area) {v.sqrt_area.median():.0f}px. Projecting a physical plate "
            f"onto each vehicle box, {_pct((ph < PLATE_MIN_HEIGHT_PX).sum(), len(ph))} of plates would be "
            f"< {PLATE_MIN_HEIGHT_PX}px tall (median {ph.median():.0f}px) at full 1080p - plates must be "
            "read from full-resolution vehicle crops, never from a downscaled 640px frame."
        )
    if not dups.empty:
        official = dups.source_a.isin(OFFICIAL_SPLIT_SOURCES) & (dups.source_a == dups.source_b)
        leak = int((dups.cross_split & ~official).sum())
        official_leak = int((dups.cross_split & official).sum())
        f.append(
            f"{len(dups)} near-duplicate image pairs (dHash <= 4 bits; mostly re-uploaded web photos and "
            f"video frames). With duplicate- and plate-aware grouping {leak} pairs cross our train/val; "
            f"a naive per-image hash split would have leaked {naive_leak}. The official UVH-26 split "
            f"(kept as published) has {official_leak} cross-split near-duplicate(s) - static CCTV scenes."
        )
    else:
        f.append("No near-duplicate images found (dHash <= 4 bits).")
    if not anomalies.empty:
        errs = (anomalies.severity == "error").sum()
        f.append(f"{len(anomalies)} anomaly rows ({errs} errors); see anomalies.csv for every instance.")
    unreadable = (~im.readable).sum() if not im.empty else 0
    if unreadable:
        f.append(f"{unreadable} image(s) could not be decoded and are excluded from training.")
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
        t.plates["est_char_h"] = estimated_char_height(t.plates.box_h, t.plates.layout)

    links = load_vehicle_links()
    if not t.plates.empty:
        t.plates["vehicle_group"] = [
            links.get((u, int(i)), "unlinked") for u, i in zip(t.plates.uid, t.plates.plate_idx, strict=True)
        ]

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
        if links:
            figures["by_vehicle"] = (
                plots.plot_plates_by_vehicle(t.plates, figs_dir / "16_plates_by_vehicle.png"),
                "Plates per vehicle group",
            )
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

    naive_leak = 0
    if not dups.empty:
        naive = {r.uid: r.split for r in load_all(data_root, val_fraction=val_fraction, dedup_groups=False)}
        naive_leak = int(
            sum(naive.get(a) != naive.get(b) for a, b in zip(dups.uid_a, dups.uid_b, strict=True))
        )
    audit_rows = load_layout_audit()
    for lay in ("two_line", "single_line"):
        figures[f"g_audit_{lay}"] = (
            gallery.audit_gallery(
                audit_rows, t.plates, t.images, lay, figs_dir / f"g7_layout_audit_{lay}.png"
            ),
            f"Layout audit: inferred {lay}",
        )
    findings = build_findings(t, anomalies, dups, calib, naive_leak)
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
