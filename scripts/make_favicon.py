"""Draw the favicon, so the binary in assets/ is reproducible rather than
dropped in from nowhere.

A Material Symbol can be passed to st.set_page_config as the page icon, but
the browser then renders a glyph through a web font, and a cached default
can sit in front of it for a long time. A plain PNG removes every variable.

The shape is deliberately simple: anything finer than a page on a coloured
square is mud at sixteen pixels.

Run:  python scripts/make_favicon.py
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

SIZE = 256
# theme.light.primaryColor from .streamlit/config.toml
ORANGE = (194, 65, 12, 255)
PAPER = (255, 255, 255, 255)

OUTPUT = Path(__file__).resolve().parents[1] / "assets" / "favicon.png"


def draw() -> Image.Image:
    image = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    pen = ImageDraw.Draw(image)
    pen.rounded_rectangle((0, 0, SIZE - 1, SIZE - 1), radius=56, fill=ORANGE)

    # A sheet of paper with the top-right corner folded away. No text
    # lines on it: at sixteen pixels they average back into the orange and
    # the whole mark turns to mud. One white block reads at any size.
    fold = 58
    left, top, right, bottom = 56, 40, 200, 216
    pen.polygon(
        [
            (left, top),
            (right - fold, top),
            (right, top + fold),
            (right, bottom),
            (left, bottom),
        ],
        fill=PAPER,
    )
    return image


if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    draw().save(OUTPUT, format="PNG")
    print(f"Written {OUTPUT}")
