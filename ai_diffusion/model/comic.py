"""Comic pages: panels as regions, panel borders and speech bubbles as vector layers.

A page is split into rows of panels. Every panel becomes a region (a filled box layer) with its
own prompt, so one generation draws the whole page with different content per panel (with
MOSS-Image the regions are its layout boxes). Panels can also be generated one at a time. The
borders and the white gutters between panels are a vector layer on top, so the page looks clean
whatever the model draws there. Bubbles and captions are vector shapes with text.
"""

from __future__ import annotations

import math
import re
from enum import Enum
from html import escape
from typing import TYPE_CHECKING, NamedTuple

from ..image import Bounds, Extent
from ..localization import translate as _

if TYPE_CHECKING:
    from .model import DocumentModel
    from .region import Region


class PageLayout(NamedTuple):
    name: str
    rows: tuple[int, ...]  # panels per row, top to bottom


layouts = [
    PageLayout(_("Two panels, stacked"), (1, 1)),
    PageLayout(_("Two panels, side by side"), (2,)),
    PageLayout(_("Three rows"), (1, 1, 1)),
    PageLayout(_("Four panels (2 × 2)"), (2, 2)),
    PageLayout(_("One wide, two below"), (1, 2)),
    PageLayout(_("Two, then one wide"), (2, 1)),
    PageLayout(_("Manga page (2, 1, 2)"), (2, 1, 2)),
    PageLayout(_("Six panels (2 × 3)"), (2, 2, 2)),
    PageLayout(_("Four-panel strip (4-koma)"), (1, 1, 1, 1)),
    PageLayout(_("Horizontal strip (3)"), (3,)),
]

border_layer_name = "[Comic] Panel borders"
bubble_layer_name = "[Comic] Text"

# Region colors, like the layout boxes of Improve Prompt
panel_colors = [0xFF5B8DEF, 0xFFEF8B5B, 0xFF6BC77A, 0xFFC76BC0, 0xFFE3C94F, 0xFF4FC9C9]


def parse_rows(text: str) -> tuple[int, ...]:
    """'2, 1, 3' -> (2, 1, 3): the number of panels in each row."""
    rows = tuple(int(n) for n in re.findall(r"\d+", text))
    if not rows or any(n < 1 or n > 8 for n in rows) or len(rows) > 8:
        raise ValueError(_("Write the number of panels per row, eg. 2, 1, 2 (1 to 8 each)."))
    return rows


def panel_bounds(extent: Extent, rows: tuple[int, ...], margin: int, gutter: int) -> list[Bounds]:
    """Panel rectangles, left to right and top to bottom (reading order)."""
    width, height = extent.width - 2 * margin, extent.height - 2 * margin
    row_height = (height - gutter * (len(rows) - 1)) / len(rows)
    if width < 16 or row_height < 16:
        raise ValueError(_("The margins and gutters are too large for the canvas."))
    result: list[Bounds] = []
    for r, count in enumerate(rows):
        y0 = margin + r * (row_height + gutter)
        panel_width = (width - gutter * (count - 1)) / count
        if panel_width < 16:
            raise ValueError(_("The margins and gutters are too large for the canvas."))
        for c in range(count):
            x0 = margin + c * (panel_width + gutter)
            x, y = round(x0), round(y0)
            w, h = round(x0 + panel_width) - x, round(y0 + row_height) - y
            result.append(Bounds(x, y, w, h))
    return result


def _svg(extent: Extent, body: str):
    w, h = extent.width, extent.height
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
        f"{body}</svg>"
    )


def border_svg(extent: Extent, panels: list[Bounds], width: int, color="#000000", paper="#ffffff"):
    """White page around and between the panels, and a frame around each panel."""
    w, h = extent.width, extent.height
    holes = "".join(f"M{b.x} {b.y}h{b.width}v{b.height}h{-b.width}z" for b in panels)
    body = f'<path d="M0 0H{w}V{h}H0z{holes}" fill="{paper}" fill-rule="evenodd" stroke="none"/>'
    if width > 0:
        half = width / 2
        for b in panels:
            body += (
                f'<rect x="{b.x + half}" y="{b.y + half}" width="{b.width - width}"'
                f' height="{b.height - width}" fill="none" stroke="{color}"'
                f' stroke-width="{width}" stroke-linejoin="miter"/>'
            )
    return _svg(extent, body)


class BubbleKind(Enum):
    speech = "speech"
    thought = "thought"
    caption = "caption"
    shout = "shout"


def wrap_text(text: str, max_chars: int) -> list[str]:
    lines: list[str] = []
    for paragraph in text.splitlines() or [""]:
        line = ""
        for word in paragraph.split():
            if line and len(line) + 1 + len(word) > max_chars:
                lines.append(line)
                line = word
            else:
                line = f"{line} {word}" if line else word
        lines.append(line)
    while len(lines) > 1 and not lines[-1]:
        lines.pop()
    return lines


def bubble_svg(
    extent: Extent,
    bounds: Bounds,
    text: str,
    kind: BubbleKind = BubbleKind.speech,
    font="Arial",
    tail: tuple[float, float] | None = None,
):
    """A bubble filling `bounds` with the text centered inside. `tail`: where the tail points,
    by default below the bubble's left third."""
    x, y, w, h = bounds
    cx, cy = x + w / 2, y + h / 2
    stroke = max(2.0, round(min(w, h) / 40, 1))
    style = f'fill="#ffffff" stroke="#000000" stroke-width="{stroke}" stroke-linejoin="round"'
    body = ""
    if kind is BubbleKind.caption:
        body += f'<rect x="{x}" y="{y}" width="{w}" height="{h}" {style}/>'
        text_w, text_h = w * 0.88, h * 0.8
    else:
        rx, ry = w / 2, h / 2
        tx, ty = tail or (x + w * 0.3, y + h + h * 0.45)
        if kind is BubbleKind.thought:
            body += f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" {style}/>'
            for i, t in enumerate((0.35, 0.65, 0.9)):  # small circles toward the speaker
                px = cx + (tx - cx) * t
                py = cy + ry * 0.9 + (ty - cy - ry * 0.9) * t
                r = max(3.0, min(w, h) * (0.09 - 0.025 * i))
                body += f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r:.1f}" {style}/>'
        else:
            # ellipse with a wedge to the tail point, drawn as one path so the outline is closed
            spread = 0.12 * w
            bx = min(max(tx, x + w * 0.2), x + w * 0.8)  # where the tail leaves the ellipse
            x1, x2 = bx - spread / 2, bx + spread / 2
            y1 = _ellipse_y(cx, cy, rx, ry, x1)
            y2 = _ellipse_y(cx, cy, rx, ry, x2)
            if kind is BubbleKind.shout:
                body += _spiky_path(cx, cy, rx, ry, style)
                body += f'<path d="M{x1:.1f} {y1 - stroke:.1f}L{tx:.1f} {ty:.1f}L{x2:.1f} {y2 - stroke:.1f}" {style}/>'
            else:
                d = (
                    f"M{x1:.1f} {y1:.1f}A{rx:.1f} {ry:.1f} 0 1 1 {x2:.1f} {y2:.1f}"
                    f"L{tx:.1f} {ty:.1f}Z"
                )
                body += f'<path d="{d}" {style}/>'
        text_w, text_h = w * 0.68, h * 0.62
    body += _text_svg(text, cx, cy, text_w, text_h, font, bold=kind is BubbleKind.shout)
    return _svg(extent, body)


def _ellipse_y(cx: float, cy: float, rx: float, ry: float, x: float):
    dx = max(-1.0, min(1.0, (x - cx) / rx))
    return cy + ry * (1 - dx * dx) ** 0.5


def _spiky_path(cx: float, cy: float, rx: float, ry: float, style: str):
    points = []
    spikes = 14
    for i in range(spikes * 2):
        angle = math.pi * i / spikes
        scale = 1.0 if i % 2 == 0 else 0.82
        points.append((cx + rx * scale * math.cos(angle), cy + ry * scale * math.sin(angle)))
    d = "M" + "L".join(f"{px:.1f} {py:.1f}" for px, py in points) + "Z"
    return f'<path d="{d}" {style}/>'


def _text_svg(text: str, cx: float, cy: float, w: float, h: float, font: str, bold=False):
    text = text.strip() or "..."
    # find the largest font size where the wrapped text fits the box
    size = max(8.0, h / 2)
    lines = [text]
    while size > 8:
        max_chars = max(4, int(w / (size * 0.55)))
        lines = wrap_text(text, max_chars)
        longest = max(len(l) for l in lines)
        if len(lines) * size * 1.2 <= h and longest * size * 0.55 <= w:
            break
        size *= 0.9
    line_height = size * 1.2
    top = cy - line_height * len(lines) / 2 + size * 0.85
    weight = ' font-weight="bold"' if bold else ""
    attrs = f'font-family="{escape(font)}" font-size="{size:.1f}"{weight} fill="#000000"'
    return "".join(  # one element per line: SVG readers disagree about positioned tspans
        f'<text x="{cx:.1f}" y="{top + i * line_height:.1f}" text-anchor="middle" {attrs}>'
        f"{escape(line)}</text>"
        for i, line in enumerate(lines)
        if line
    )


def default_bubble_bounds(area: Bounds, kind: BubbleKind):
    """Where a new bubble goes when nothing is selected: the top of the panel (or page)."""
    w = round(area.width * (0.6 if kind is BubbleKind.caption else 0.45))
    h = round(area.height * (0.12 if kind is BubbleKind.caption else 0.2))
    w, h = max(w, 48), max(h, 32)
    inset = round(min(area.width, area.height) * 0.04)
    return Bounds(area.x + inset, area.y + inset, w, h)


# Document operations


def create_page(
    model: DocumentModel,
    rows: tuple[int, ...],
    margin: int,
    gutter: int,
    border: int,
    page_prompt: str = "",
    panel_prompts: list[str] | None = None,
):
    """Add a region for every panel and the panel border layer. Returns the new regions."""
    extent = model.document.extent
    panels = panel_bounds(extent, rows, margin, gutter)
    prompts = list(panel_prompts or [])
    regions: list[Region] = []
    root = model.regions
    for i, bounds in enumerate(panels):
        prompt = prompts[i].strip() if i < len(prompts) else ""
        color = panel_colors[i % len(panel_colors)]
        name = _("Panel") + f" {i + 1}"
        regions.append(root.create_box_region(prompt, bounds, color, name))
    if page_prompt.strip():
        root.positive = page_prompt.strip()
    layers = model.layers
    old = next((l for l in layers.all if l.name == border_layer_name), None)
    if old is not None:
        old.remove()
    layer = layers.create_vector(border_layer_name, border_svg(extent, panels, border))
    layer.move_to_top()
    layer.is_locked = True
    return regions


def panel_regions(model: DocumentModel):
    """The regions of the panels, in reading order (top to bottom, left to right)."""
    found: list[tuple[Bounds, Region]] = []
    panel = _("Panel")
    for region in model.regions:
        for layer in region.layers:
            if layer.name.startswith((panel, "Panel")):
                found.append((layer.compute_bounds(), region))
                break
    found.sort(key=lambda item: (item[0].y, item[0].x))
    return [r for __, r in found]


def generate_panels(model: DocumentModel):
    """Queue one generation per panel, each in its own region."""
    regions = panel_regions(model)
    if not regions:
        raise ValueError(_("This document has no comic panels. Create them first."))
    count = 0
    for region in regions:
        if layer := region.first_layer:
            model.generate_region(layer)
            count += 1
    return count


def add_bubble(model: DocumentModel, text: str, kind: BubbleKind, bounds: Bounds | None = None):
    """Add a bubble to the comic text layer (created on top when missing)."""
    doc = model.document
    extent = doc.extent
    if bounds is None or bounds.area == 0:
        area = Bounds(0, 0, *extent)
        region = model.regions.active
        if region is not model.regions and (layer := getattr(region, "first_layer", None)):
            if (panel := layer.compute_bounds()).area > 0:
                area = panel
        bounds = default_bubble_bounds(area, kind)
    svg = bubble_svg(extent, bounds, text, kind)
    layers = model.layers
    layer = next((l for l in layers.all if l.name == bubble_layer_name), None)
    if layer is None:
        layer = layers.create_vector(bubble_layer_name, svg)
        layer.move_to_top()
    else:
        layer.node.addShapesFromSvg(svg)
        layer.refresh()
    return layer
