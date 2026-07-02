"""PDF -> DXF conversion engine.

Extracts vector geometry (lines, bezier curves, rectangles, quads) and text
from a PDF using PyMuPDF, and rebuilds them as DXF entities with ezdxf.
Works with vector PDFs (CAD exports, drawings); scanned/raster PDFs contain
no vector data and will produce an empty drawing.
"""
import io
import math

import fitz  # PyMuPDF
import ezdxf
from ezdxf import colors as dxf_colors

PT_TO_MM = 25.4 / 72.0  # 1 PDF point = 1/72 inch
PAGE_GAP_MM = 50.0      # horizontal gap between pages in the DXF


def _parse_pages(spec, page_count):
    """'1,3-5' -> [0, 2, 3, 4]; empty/None -> all pages."""
    if not spec or not spec.strip():
        return list(range(page_count))
    result = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            start, end = int(a), int(b)
        else:
            start = end = int(part)
        for n in range(start, end + 1):
            if 1 <= n <= page_count and (n - 1) not in result:
                result.append(n - 1)
    if not result:
        raise ValueError("Page selection matches no pages in this PDF.")
    return result


def _true_color(rgb_floats):
    if not rgb_floats:
        return None
    r, g, b = (max(0, min(255, round(c * 255))) for c in rgb_floats)
    return dxf_colors.rgb2int((r, g, b))


def convert_pdf_to_dxf(pdf_bytes, scale=PT_TO_MM, include_text=True, pages_spec=None):
    """Convert PDF bytes to a DXF document. Returns (dxf_text, stats dict)."""
    pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
    if pdf.page_count == 0:
        raise ValueError("The PDF has no pages.")

    doc = ezdxf.new("R2000", setup=True)
    doc.header["$INSUNITS"] = 4  # millimetres
    doc.layers.add("GEOMETRY", color=7)
    doc.layers.add("TEXT", color=2)
    msp = doc.modelspace()

    stats = {"lines": 0, "curves": 0, "polylines": 0, "texts": 0, "pages": 0}
    x_offset = 0.0

    for pno in _parse_pages(pages_spec, pdf.page_count):
        page = pdf[pno]
        page_h = page.rect.height

        def tp(p, _h=page_h, _dx=x_offset):
            # PDF origin is top-left with y down; DXF y goes up.
            return (_dx + p.x * scale, (_h - p.y) * scale)

        for path in page.get_drawings():
            attribs = {"layer": "GEOMETRY"}
            tc = _true_color(path.get("color") or path.get("fill"))
            if tc is not None and tc != 0:  # keep pure black as layer default
                attribs["true_color"] = tc

            for item in path["items"]:
                op = item[0]
                if op == "l":
                    msp.add_line(tp(item[1]), tp(item[2]), dxfattribs=attribs)
                    stats["lines"] += 1
                elif op == "c":
                    # Cubic bezier: 4 control points -> exact clamped cubic spline.
                    cps = [tp(item[i]) for i in range(1, 5)]
                    try:
                        msp.add_open_spline(cps, degree=3, dxfattribs=attribs)
                    except Exception:
                        msp.add_lwpolyline([cps[0], cps[-1]], dxfattribs=attribs)
                    stats["curves"] += 1
                elif op == "re":
                    r = item[1]
                    pts = [tp(fitz.Point(r.x0, r.y0)), tp(fitz.Point(r.x1, r.y0)),
                           tp(fitz.Point(r.x1, r.y1)), tp(fitz.Point(r.x0, r.y1))]
                    msp.add_lwpolyline(pts, close=True, dxfattribs=attribs)
                    stats["polylines"] += 1
                elif op == "qu":
                    q = item[1]
                    pts = [tp(q.ul), tp(q.ur), tp(q.lr), tp(q.ll)]
                    msp.add_lwpolyline(pts, close=True, dxfattribs=attribs)
                    stats["polylines"] += 1

        if include_text:
            for block in page.get_text("dict")["blocks"]:
                if block.get("type") != 0:
                    continue
                for line in block["lines"]:
                    dir_x, dir_y = line.get("dir", (1, 0))
                    rotation = math.degrees(math.atan2(-dir_y, dir_x))
                    for span in line["spans"]:
                        text = span["text"].strip()
                        if not text:
                            continue
                        origin = fitz.Point(*span["origin"])
                        msp.add_text(text, dxfattribs={
                            "layer": "TEXT",
                            # cap height is roughly 70% of the font size
                            "height": max(span["size"] * scale * 0.7, 0.1),
                            "rotation": rotation,
                            "insert": tp(origin),
                        })
                        stats["texts"] += 1

        x_offset += page.rect.width * scale + PAGE_GAP_MM
        stats["pages"] += 1

    pdf.close()

    total = stats["lines"] + stats["curves"] + stats["polylines"] + stats["texts"]
    if total == 0:
        raise ValueError(
            "No vector geometry or text found. This PDF is probably a scanned "
            "image; only vector PDFs (CAD/drawing exports) can be converted.")

    buf = io.StringIO()
    doc.write(buf)
    return buf.getvalue(), stats


def convert_image_to_dxf(img_bytes, px_to_mm=25.4 / 96, simplify=1.5,
                         invert="auto", min_area=4.0):
    """Trace a raster image (PNG/JPG) into DXF polylines.

    Thresholds the image, finds the contours of the dark shapes/lines and
    writes them as closed LWPOLYLINEs. Works best with clean line drawings
    on a plain background; strokes are traced as their outlines.

    invert: 'auto' picks foreground by background brightness,
            'dark' = dark drawing on light background,
            'light' = light drawing on dark background.
    """
    import cv2
    import numpy as np

    arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Could not read the image file.")

    if img.ndim == 3 and img.shape[2] == 4:
        # composite transparency onto white before thresholding
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        rgb = img[:, :, :3].astype(np.float32)
        img = (rgb * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(img, (3, 3), 0)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if invert == "dark" or (invert == "auto" and bw.mean() > 127):
        bw = 255 - bw  # foreground (the drawing) must be white for findContours

    contours, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    doc = ezdxf.new("R2000", setup=True)
    doc.header["$INSUNITS"] = 4
    doc.layers.add("TRACE", color=7)
    msp = doc.modelspace()

    h = img.shape[0]
    count = 0
    for c in contours:
        if cv2.contourArea(c) < min_area and cv2.arcLength(c, True) < 8:
            continue  # noise specks
        approx = cv2.approxPolyDP(c, simplify, True)
        pts = [(float(p[0][0]) * px_to_mm, float(h - p[0][1]) * px_to_mm)
               for p in approx]
        if len(pts) < 2:
            continue
        msp.add_lwpolyline(pts, close=len(pts) > 2, dxfattribs={"layer": "TRACE"})
        count += 1

    if count == 0:
        raise ValueError(
            "No shapes could be traced. Try the invert option, or use an "
            "image with clearer contrast between drawing and background.")

    buf = io.StringIO()
    doc.write(buf)
    return buf.getvalue(), {"polylines": count,
                            "size_mm": (round(img.shape[1] * px_to_mm, 1),
                                        round(h * px_to_mm, 1))}
