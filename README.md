# Drawing Converter

A small web app for CAD file conversions, built with Flask:

- **PDF → DXF** — extracts vector geometry (lines, curves, rectangles) and text
  from vector PDFs (CAD/Illustrator exports) and rebuilds them as an AutoCAD DXF.
- **PNG → PDF** — images become PDF pages at native size (multi-image → multi-page).
- **PNG → DXF** — traces dark shapes in an image into DXF polylines (OpenCV).
- **AI → DXF** — *coming soon*: Claude vision drafts a clean CAD concept drawing
  (orthographic views + dimensions) from a photo or sketch.

## Run locally

```sh
pip install -r requirements.txt
python app.py          # http://localhost:5000
```

On Windows, double-click `run.bat`.

## Deploy

Deploys to Vercel with zero config: Vercel detects the Flask `app` in
`app.py` and serves every route from it. Note the serverless request body limit (~4.5 MB)
caps upload size on the hosted version.

To enable the AI tab: set `AI_ENABLED = True` in `app.py` and provide
`ANTHROPIC_API_KEY` as an environment variable.
