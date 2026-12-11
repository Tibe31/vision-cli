# Capturing the demo assets

The README references a hero GIF and a couple of screenshots that make the
project immediately understandable (and much more appealing on GitHub). They are
**author-produced** on a machine with the real data/GPU. This guide lists exactly
what to capture, the commands to produce it, the filenames to save, and how to
switch it on.

All assets live under `docs/`. Once they exist, **uncomment the hero/screenshots
block** near the top of the [README](../README.md) and fill the *Results* table.

## Tools (Windows)
- **GIF**: [ScreenToGif](https://www.screentogif.com/) (free) — record a region,
  trim, export as GIF.
- **Screenshots**: Snipping Tool (`Win`+`Shift`+`S`).

Keep the GIF short (~10–15 s) and reasonably small (≈ ≤ 5 MB) so it loads fast.

## 1. Hero GIF → `docs/demo.gif`
Record one tight, legible flow. Good options (pick one):
- **Inference UI**: `vision.bat ui <commessa> <modello>` → upload an image → the
  boxes/mask/heat-map appear alongside the total prediction time for the image.
- **CLI end-to-end**: run `train`, then `test --run <run-id>`, and show the
  three timing averages. Use several images to include samples after warm-up.
- **Instant playground** (no project/data needed):
  ```bat
  vision.bat demo --task detection --backend yolo --variant yolo11n --images C:\some\photos
  ```
  then show a couple of annotated outputs.

## 2. Screenshots
Easiest first — a single screenshot of the CLI menu is the most representative
asset (it shows the whole feature set at a glance) and needs no model or data:
- `docs/cli_menu.png` — **start here.** Run `vision.bat`, then `Win`+`Shift`+`S`
  around the numbered menu.
- `docs/ui_detection.png` *(optional)* — the Streamlit UI showing an image with
  boxes/labels (from `vision.bat ui ...`); a segmentation or anomaly example
  works well too.
- `docs/compare.png` *(optional)* — the `compare` trade-off table (terminal or
  the written `artifacts/<c>/<m>/compare/<comparison-id>/comparison.md`).

## 3. Results table (README)
Run `compare` on a **public** dataset (e.g. a small COCO subset) so the numbers
are reproducible, then paste them into the *Results* table in the README:
```bat
vision.bat compare <commessa> <modello> --backends yolo11n,rfdetr_nano --epochs 50
```
The numbers are written to `artifacts/<commessa>/<modello>/compare/<comparison-id>/comparison.md`.

## 4. Turn it on
1. Drop the files into `docs/` with the names above.
2. Uncomment the hero + `### Screenshots` block at the top of `README.md`.
3. Replace the placeholder rows in the README *Results* table with the real ones.
