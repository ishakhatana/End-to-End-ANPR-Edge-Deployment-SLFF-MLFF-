"""Render the EDA summary as Markdown and a self-contained HTML dashboard."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import pandas as pd

CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f6f6f6;color:#191919}
header{background:#fff;padding:20px 32px;border-bottom:1px solid #e6e6e6}
h1{margin:0;font-size:22px} h2{font-size:17px;margin:28px 0 10px}
main{max-width:1180px;margin:0 auto;padding:8px 32px 48px}
.tiles{display:flex;flex-wrap:wrap;gap:12px;margin-top:16px}
.tile{background:#fff;border:1px solid #e6e6e6;border-radius:8px;padding:12px 16px;min-width:140px}
.tile .v{font-size:24px;font-weight:600} .tile .k{font-size:12px;color:#666}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:16px}
figure{margin:0;background:#fff;border:1px solid #e6e6e6;border-radius:8px;padding:8px}
figure img{width:100%} figcaption{font-size:12px;color:#666;padding:4px}
table{border-collapse:collapse;background:#fff;font-size:12px;width:100%}
th,td{border:1px solid #e6e6e6;padding:4px 8px;text-align:left} th{background:#fafafa}
.note{font-size:13px;color:#444;background:#fff;border-left:3px solid #257de0;padding:8px 12px}
"""


def _img_tag(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<img alt="{html.escape(path.stem)}" src="data:image/png;base64,{data}"/>'


def _table(df: pd.DataFrame, max_rows: int = 40) -> str:
    return df.head(max_rows).to_html(index=False, border=0, escape=True)


def render_html(
    summary: dict,
    figures: dict[str, tuple[Path | None, str]],
    tables: dict[str, pd.DataFrame],
    findings: list[str],
    out: Path,
) -> Path:
    """Write a single-file HTML dashboard (figures embedded as base64)."""
    tiles = "".join(
        f'<div class="tile"><div class="v">{html.escape(str(v))}</div>'
        f'<div class="k">{html.escape(k)}</div></div>'
        for k, v in summary["headline"].items()
    )
    figs = "".join(
        f"<figure>{_img_tag(p)}<figcaption>{html.escape(cap)}</figcaption></figure>"
        for p, cap in figures.values()
        if p is not None and p.exists()
    )
    tbls = "".join(f"<h2>{html.escape(name)}</h2>{_table(df)}" for name, df in tables.items())
    notes = "".join(f'<p class="note">{html.escape(f)}</p>' for f in findings)
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>ANPR dataset EDA</title><style>{CSS}</style></head><body>
<header><h1>ANPR (SLFF / MLFF) - dataset EDA</h1>
<div class="tiles">{tiles}</div></header>
<main><h2>Key findings</h2>{notes}<h2>Figures</h2><div class="grid">{figs}</div>{tbls}
<h2>Raw summary</h2><pre>{html.escape(json.dumps(summary, indent=2, default=str))}</pre></main>
</body></html>"""
    out.write_text(doc, encoding="utf-8")
    return out


def render_markdown(
    summary: dict,
    figures: dict[str, tuple[Path | None, str]],
    tables: dict[str, pd.DataFrame],
    findings: list[str],
    out: Path,
) -> Path:
    """Write a Markdown report with relative figure links."""
    lines = ["# Dataset EDA report (auto-generated)", ""]
    lines += [f"- **{k}**: {v}" for k, v in summary["headline"].items()]
    lines += ["", "## Key findings", ""] + [f"{i}. {f}" for i, f in enumerate(findings, 1)]
    for name, df in tables.items():
        lines += ["", f"## {name}", "", df.head(40).to_markdown(index=False)]
    lines += ["", "## Figures", ""]
    for p, cap in figures.values():
        if p is not None and p.exists():
            lines += [f"### {cap}", "", f"![{cap}]({p.relative_to(out.parent).as_posix()})", ""]
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
