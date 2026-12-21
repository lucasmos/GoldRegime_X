# Cell 10 — cell10_nb_md_exporter [Code | exec=8]

```python
# ==============================================================================
# CELL 10: PER-CELL NOTEBOOK MARKDOWN AUDIT EXPORTER (Strategy_Tester3*.ipynb) — v4
#          Upgrades:
#            1. Exports EACH notebook cell into its OWN separate .md file with a
#               clear, short descriptive filename (no combining cells!).
#               e.g.: cell_02_m15_strategy_lab.md, cell_04_m15_walkforward_news.md, ...
#            2. Generates cell_00_manifest.md indexing every cell, its filename,
#               execution count, source size, and output size.
#            3. Loudly warns if any code cells have exec=None (forgetting Ctrl+S
#               before running Cell 10 saves empty outputs to disk!).
# ==============================================================================
import json
import pathlib
import re
from datetime import datetime

_nb_cands = sorted(pathlib.Path.cwd().glob("Strategy_Tester3*.ipynb"), key=lambda p: p.stat().st_mtime, reverse=True)
SRC_NB = _nb_cands[0] if _nb_cands else pathlib.Path("Strategy_Tester3.ipynb")
OUT_DIR = pathlib.Path("audit_exports_m15")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_SINGLE_OUTPUT_LINES = 400

# Clean up previous combined or per-cell exports
for pat in ("nb_part_*.md", "cell_*.md"):
    for old in OUT_DIR.glob(pat):
        old.unlink()

def _compact_lines(text: str, max_lines: int = MAX_SINGLE_OUTPUT_LINES) -> str:
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text
    head = lines[: max_lines // 2]
    tail = lines[-(max_lines // 2) :]
    return "\n".join(head + [f"... ({len(lines) - max_lines} middle lines omitted; full data in reports_part_*.md) ..."] + tail)

def _extract_outputs(cell: dict) -> str:
    chunks = []
    for out in cell.get("outputs", []):
        otype = out.get("output_type", "")
        if otype == "stream":
            txt = "".join(out.get("text", []))
            if txt.strip():
                chunks.append(_compact_lines(txt))
        elif otype in ("execute_result", "display_data"):
            data = out.get("data", {})
            txt = "".join(data.get("text/plain", []))
            if txt.strip() and not txt.strip().startswith("<Figure "):
                chunks.append(_compact_lines(txt))
            elif "image/png" in data:
                chunks.append("[Plot Figure Rendered]")
        elif otype == "error":
            tb = "\n".join(out.get("traceback", []))
            chunks.append(_compact_lines(tb))
    return "\n\n".join(chunks).strip()

def _short_cell_slug(idx: int, ctype: str, src: str) -> str:
    """Derive a concise, human-friendly slug for each notebook cell."""
    up = src[:600].upper()
    if ctype == "markdown":
        first = next((l.lstrip("# ").strip() for l in src.splitlines() if l.strip()), "notes")
        if "STRATEGY_TESTER3" in up: return "intro_overview"
        if "CELL 2" in up: return "cell2_header"
        slug = re.sub(r"[^a-z0-9]+", "_", first.lower()).strip("_")[:28]
        return slug or f"markdown_{idx:02d}"
    if "CELL 1:" in up or "STRATEGY LAB" in up: return "cell1_m15_strategy_lab"
    if "CELL 2:" in up or "NEWS FILTER" in up or "WALK-FORWARD" in up: return "cell2_m15_walkforward_news"
    if "CELL 3A:" in up or "ORTHOGONAL PERSISTENCE" in up: return "cell3a_m15_hmm_persistence"
    if "CELL 3B:" in up or "ECONOMETRIC VOLATILITY" in up: return "cell3b_m15_econ_vol"
    if "CELL 3:" in up or "PROP-FIRM STRESS-TEST" in up: return "cell3_m15_prop_simulator"
    if "CELL 4:" in up or "MONTE CARLO" in up: return "cell4_m15_monte_carlo"
    if "CELL 5:" in up or "MQL5 EA GENERATOR" in up: return "cell5_m15_ea_generator"
    if "CELL 10:" in up or "NOTEBOOK MARKDOWN" in up: return "cell10_nb_md_exporter"
    if "CELL 11:" in up or "REPORTS MARKDOWN" in up: return "cell11_reports_md_exporter"
    return f"code_{idx:02d}"

nb_obj = json.loads(SRC_NB.read_text(encoding="utf-8"))
cells = nb_obj.get("cells", [])
mtime_str = datetime.fromtimestamp(SRC_NB.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
fence = "`" * 3

manifest_rows = [
    f"# {SRC_NB.name} — Per-Cell Notebook Audit Manifest",
    f"- **Source File:** `{SRC_NB.name}` (last saved: `{mtime_str}` | total cells: **{len(cells)}**)",
    "",
    "| Cell # | File | Type | Exec | Source Chars | Output Chars |",
    "| ---: | :--- | :--- | ---: | ---: | ---: |",
]

written = []
unsaved_code_cells = 0

for idx, cell in enumerate(cells, start=1):
    ctype = cell.get("cell_type", "code")
    src = "".join(cell.get("source", []))
    ec = cell.get("execution_count")
    out_txt = _extract_outputs(cell) if ctype == "code" else ""
    if ctype == "code" and ec is None and idx < len(cells) - 1:
        unsaved_code_cells += 1

    slug = _short_cell_slug(idx, ctype, src)
    fname = f"cell_{idx:02d}_{slug}.md"

    if ctype == "markdown":
        md = f"# Cell {idx:02d} — {slug} [Markdown]\n\n{src}\n"
    else:
        md = f"# Cell {idx:02d} — {slug} [Code | exec={ec}]\n\n{fence}python\n{src}\n{fence}\n"
        if out_txt:
            md += f"\n## Cell {idx:02d} Output\n\n{fence}text\n{out_txt}\n{fence}\n"
        else:
            md += "\n## Cell {idx:02d} Output\n\n*(No saved output on disk — press Ctrl+S in Jupyter before running Cell 10.)*\n".format(idx=idx)

    out_path = OUT_DIR / fname
    out_path.write_text(md, encoding="utf-8")
    sz = out_path.stat().st_size
    written.append((fname, sz))
    manifest_rows.append(f"| {idx} | `{fname}` | {ctype} | {ec if ec is not None else '-'} | {len(src):,} | {len(out_txt):,} |")

manifest_path = OUT_DIR / "cell_00_manifest.md"
manifest_path.write_text("\n".join(manifest_rows) + "\n", encoding="utf-8")

print(f"[AUDIT EXPORT] Exported ALL {len(cells)} cells individually -> {len(written) + 1} file(s) in {OUT_DIR}:")
print(f"  - cell_00_manifest.md ({manifest_path.stat().st_size/1024:.1f} KB)")
for fn, sz in written:
    print(f"  - {fn} ({sz/1024:.1f} KB)")
if unsaved_code_cells > 0:
    print(f"\n[WARNING] {unsaved_code_cells} code cell(s) had exec=None on disk! Press Ctrl+S in Jupyter BEFORE running Cell 10 so outputs are saved!")
```

## Cell 10 Output

```text
[AUDIT EXPORT] Exported ALL 11 cells individually -> 12 file(s) in audit_exports_m15:
  - cell_00_manifest.md (1.0 KB)
  - cell_01_intro_overview.md (1.0 KB)
  - cell_02_cell1_m15_strategy_lab.md (99.0 KB)
  - cell_03_cell2_header.md (0.6 KB)
  - cell_04_cell2_m15_walkforward_news.md (73.7 KB)
  - cell_05_cell3a_m15_hmm_persistence.md (44.0 KB)
  - cell_06_cell3b_m15_econ_vol.md (117.9 KB)
  - cell_07_cell3_m15_prop_simulator.md (134.8 KB)
  - cell_08_cell4_m15_monte_carlo.md (67.2 KB)
  - cell_09_cell5_m15_ea_generator.md (54.7 KB)
  - cell_10_cell10_nb_md_exporter.md (6.9 KB)
  - cell_11_cell11_reports_md_exporter.md (6.2 KB)
```
