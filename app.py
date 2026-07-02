"""PDF to DXF web app. Run:  python app.py  ->  http://localhost:5000"""
import io
import os

import fitz  # PyMuPDF
from flask import Flask, render_template, request, send_file, jsonify

from converter import convert_pdf_to_dxf, convert_image_to_dxf, PT_TO_MM

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB upload limit


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/convert", methods=["POST"])
def convert():
    file = request.files.get("pdf")
    if file is None or file.filename == "":
        return jsonify({"error": "No PDF file uploaded."}), 400

    units = request.form.get("units", "mm")
    scale = PT_TO_MM if units == "mm" else 1.0  # "pt" keeps PDF points 1:1
    try:
        custom = float(request.form.get("scale_factor") or 1.0)
    except ValueError:
        custom = 1.0
    scale *= custom

    include_text = request.form.get("include_text", "on") == "on"
    pages_spec = request.form.get("pages", "").strip()

    try:
        dxf_text, stats = convert_pdf_to_dxf(
            file.read(), scale=scale,
            include_text=include_text, pages_spec=pages_spec)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 422
    except Exception as exc:
        return jsonify({"error": f"Conversion failed: {exc}"}), 500

    base = os.path.splitext(os.path.basename(file.filename))[0] or "drawing"
    buf = io.BytesIO(dxf_text.encode("utf-8"))
    response = send_file(buf, mimetype="application/dxf",
                         as_attachment=True, download_name=f"{base}.dxf")
    response.headers["X-Stats"] = (
        f"pages={stats['pages']};lines={stats['lines']};curves={stats['curves']};"
        f"polylines={stats['polylines']};texts={stats['texts']}")
    return response


@app.route("/png-to-pdf", methods=["POST"])
def png_to_pdf():
    files = [f for f in request.files.getlist("images") if f and f.filename]
    if not files:
        return jsonify({"error": "No image files uploaded."}), 400

    pdf = fitz.open()
    for f in files:
        try:
            img = fitz.open(stream=f.read(), filetype=os.path.splitext(f.filename)[1].lstrip(".").lower() or "png")
            pdf.insert_pdf(fitz.open("pdf", img.convert_to_pdf()))
            img.close()
        except Exception as exc:
            return jsonify({"error": f"Could not read image '{f.filename}': {exc}"}), 422

    if len(files) == 1:
        base = os.path.splitext(os.path.basename(files[0].filename))[0] or "image"
    else:
        base = "images"
    buf = io.BytesIO(pdf.tobytes())
    pdf.close()
    return send_file(buf, mimetype="application/pdf",
                     as_attachment=True, download_name=f"{base}.pdf")


@app.route("/png-to-dxf", methods=["POST"])
def png_to_dxf():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify({"error": "No image file uploaded."}), 400

    try:
        dpi = float(request.form.get("dpi") or 96)
        simplify = float(request.form.get("simplify") or 1.5)
    except ValueError:
        return jsonify({"error": "DPI and detail must be numbers."}), 400
    invert = request.form.get("invert", "auto")

    try:
        dxf_text, stats = convert_image_to_dxf(
            file.read(), px_to_mm=25.4 / dpi, simplify=simplify, invert=invert)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 422
    except Exception as exc:
        return jsonify({"error": f"Tracing failed: {exc}"}), 500

    base = os.path.splitext(os.path.basename(file.filename))[0] or "trace"
    buf = io.BytesIO(dxf_text.encode("utf-8"))
    response = send_file(buf, mimetype="application/dxf",
                         as_attachment=True, download_name=f"{base}.dxf")
    w, h = stats["size_mm"]
    response.headers["X-Stats"] = f"polylines={stats['polylines']};size={w}x{h}mm"
    return response


AI_ENABLED = False  # flip to True to launch the AI -> DXF feature


@app.route("/ai-to-dxf", methods=["POST"])
def ai_to_dxf():
    if not AI_ENABLED:
        return jsonify({"error": "AI drafting is coming soon."}), 503
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify({"error": "No image file uploaded."}), 400

    ext = os.path.splitext(file.filename)[1].lower()
    media_types = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                   ".gif": "image/gif", ".webp": "image/webp"}
    if ext not in media_types:
        return jsonify({"error": "Use a PNG, JPG, GIF or WebP image."}), 400

    from ai_converter import convert_image_ai
    try:
        dxf_text, info = convert_image_ai(
            file.read(), media_types[ext],
            instructions=request.form.get("instructions", "").strip(),
            api_key=request.form.get("api_key", "").strip() or None)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 422
    except Exception as exc:
        return jsonify({"error": f"AI conversion failed: {exc}"}), 500

    base = os.path.splitext(os.path.basename(file.filename))[0] or "drawing"
    buf = io.BytesIO(dxf_text.encode("utf-8"))
    response = send_file(buf, mimetype="application/dxf",
                         as_attachment=True, download_name=f"{base}_AI.dxf")
    response.headers["X-Stats"] = f"entities={info['entities']};tokens={info['tokens']}"
    return response


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
