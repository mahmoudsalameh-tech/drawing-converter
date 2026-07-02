"""AI-powered image -> CAD geometry -> DXF conversion.

Sends the uploaded image to Claude (vision) which returns structured CAD
geometry as JSON (lines, arcs, circles, ellipses, polylines, text — laid out
as orthographic drawing views with dimensions). The JSON is then rebuilt as a
DXF with ezdxf. Requires ANTHROPIC_API_KEY (env var or passed per request).
"""
import io
import json
import math
import os

import anthropic
import ezdxf

MODEL = "claude-opus-4-8"

LAYERS = {
    "OUTLINE": 7,
    "DIMENSIONS": 3,
    "TEXT": 2,
    "CENTER": 8,
    "DETAIL": 6,
}

_POINT = {
    "type": "object",
    "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
    "required": ["x", "y"],
    "additionalProperties": False,
}

def _entity(kind, extra):
    props = {
        "type": {"type": "string", "enum": [kind]},
        "layer": {"type": "string", "enum": list(LAYERS)},
    }
    props.update(extra)
    return {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }

GEOMETRY_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "notes": {"type": "array", "items": {"type": "string"}},
        "entities": {
            "type": "array",
            "items": {
                "anyOf": [
                    _entity("line", {"start": _POINT, "end": _POINT}),
                    _entity("circle", {"center": _POINT, "radius": {"type": "number"}}),
                    _entity("arc", {"center": _POINT, "radius": {"type": "number"},
                                    "start_angle": {"type": "number"},
                                    "end_angle": {"type": "number"}}),
                    _entity("ellipse", {"center": _POINT, "major_axis": _POINT,
                                        "ratio": {"type": "number"},
                                        "start_param": {"type": "number"},
                                        "end_param": {"type": "number"}}),
                    _entity("polyline", {"points": {"type": "array", "items": _POINT},
                                         "closed": {"type": "boolean"}}),
                    _entity("text", {"insert": _POINT, "height": {"type": "number"},
                                     "rotation": {"type": "number"},
                                     "content": {"type": "string"}}),
                ]
            },
        },
    },
    "required": ["title", "notes", "entities"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """\
You are an expert CAD draftsman and industrial designer. Given an image \
(a photo, sketch, or drawing of a product or furniture piece), produce a \
professional 2D concept drawing as CAD geometry, the way a technical drafter \
would draw it in AutoCAD.

Rules:
- All coordinates and sizes are in millimetres at real-world scale. Estimate \
realistic dimensions from the object's proportions and typical real sizes.
- Lay out multiple orthographic views side by side with generous spacing: \
FRONT VIEW at the origin, RIGHT SIDE VIEW to its right, TOP/PLAN VIEW below \
the front view. Label each view with a text entity.
- Draw clean, minimal geometry: use arcs and ellipses for curved shapes, \
lines and polylines for straight edges. Do not trace pixel noise — idealize \
the shapes as a draftsman would.
- Add dimension lines (layer DIMENSIONS) with text labels (layer TEXT) for \
the overall width, depth, height and other key measurements. Offset dimension \
lines away from the geometry.
- Use layers: OUTLINE for main geometry, DETAIL for secondary parts (legs, \
hardware, seams), DIMENSIONS for dimension lines, TEXT for all text, CENTER \
for centerlines.
- Include a title text and 2-4 notes (dimension schedule, materials guess, \
'confirm before production' disclaimer) placed below the views.
- Angles are in degrees, ellipse params in radians (0 to 6.28318 for full).
- Aim for a complete, well-composed drawing of 40-120 entities."""


def convert_image_ai(img_bytes, media_type, instructions="", api_key=None):
    """Send an image to Claude and build a DXF from the returned geometry.

    Returns (dxf_text, info dict). Raises ValueError with a user-facing
    message on refusal / missing key / bad output.
    """
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise ValueError(
            "No Anthropic API key found. Set the ANTHROPIC_API_KEY environment "
            "variable or paste a key in the form.")

    client = anthropic.Anthropic(api_key=key)

    import base64
    user_content = [
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": base64.standard_b64encode(img_bytes).decode(),
            },
        },
        {
            "type": "text",
            "text": ("Create the CAD concept drawing for this image."
                     + (f" Additional instructions: {instructions}" if instructions else "")),
        },
    ]

    with client.messages.stream(
        model=MODEL,
        max_tokens=64000,
        thinking={"type": "adaptive"},
        system=SYSTEM_PROMPT,
        output_config={"format": {"type": "json_schema", "schema": GEOMETRY_SCHEMA}},
        messages=[{"role": "user", "content": user_content}],
    ) as stream:
        response = stream.get_final_message()

    if response.stop_reason == "refusal":
        raise ValueError("The AI declined to process this image.")
    if response.stop_reason == "max_tokens":
        raise ValueError("The drawing was too complex and got cut off. "
                         "Try again or simplify the instructions.")

    text = next((b.text for b in response.content if b.type == "text"), "")
    data = json.loads(text)

    dxf_text, count = _build_dxf(data)
    usage = response.usage
    return dxf_text, {
        "title": data.get("title", ""),
        "entities": count,
        "tokens": usage.input_tokens + usage.output_tokens,
    }


def _build_dxf(data):
    doc = ezdxf.new("R2000", setup=True)
    doc.header["$INSUNITS"] = 4  # millimetres
    for name, color in LAYERS.items():
        ltype = "CENTER" if name == "CENTER" else "CONTINUOUS"
        doc.layers.add(name, color=color, linetype=ltype)
    msp = doc.modelspace()

    def pt(p):
        return (float(p["x"]), float(p["y"]))

    count = 0
    for e in data.get("entities", []):
        layer = e.get("layer", "OUTLINE")
        attribs = {"layer": layer if layer in LAYERS else "OUTLINE"}
        try:
            kind = e["type"]
            if kind == "line":
                msp.add_line(pt(e["start"]), pt(e["end"]), dxfattribs=attribs)
            elif kind == "circle":
                msp.add_circle(pt(e["center"]), abs(e["radius"]), dxfattribs=attribs)
            elif kind == "arc":
                msp.add_arc(center=pt(e["center"]), radius=abs(e["radius"]),
                            start_angle=e["start_angle"], end_angle=e["end_angle"],
                            dxfattribs=attribs)
            elif kind == "ellipse":
                ratio = min(max(abs(e["ratio"]), 1e-6), 1.0)
                msp.add_ellipse(center=pt(e["center"]), major_axis=pt(e["major_axis"]),
                                ratio=ratio, start_param=e["start_param"],
                                end_param=e["end_param"], dxfattribs=attribs)
            elif kind == "polyline":
                pts = [pt(p) for p in e["points"]]
                if len(pts) >= 2:
                    msp.add_lwpolyline(pts, close=bool(e.get("closed")),
                                       dxfattribs=attribs)
            elif kind == "text":
                msp.add_text(e["content"], dxfattribs={
                    **attribs,
                    "height": max(float(e["height"]), 0.1),
                    "rotation": float(e.get("rotation", 0)),
                    "insert": pt(e["insert"]),
                })
            else:
                continue
            count += 1
        except (KeyError, TypeError, ValueError):
            continue  # skip malformed entities rather than failing the drawing

    if count == 0:
        raise ValueError("The AI returned no usable geometry. Try again.")

    buf = io.StringIO()
    doc.write(buf)
    return buf.getvalue(), count
