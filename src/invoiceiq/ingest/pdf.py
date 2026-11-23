"""PDF ingestion: words + layout boxes from the text layer, page image on demand.

Boxes are normalised to the 0-1000 grid that LayoutLM-family models expect. Scanned
PDFs / images have no text layer; they need OCR (not bundled) or go straight to the VLM tier.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber


@dataclass
class Word:
    text: str
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 on 0..1000 grid
    x0: float
    top: float
    x1: float
    bottom: float


@dataclass
class Document:
    path: str
    words: list[Word] = field(default_factory=list)
    width: float = 0
    height: float = 0
    _image: bytes | None = None

    @property
    def text(self) -> str:
        return "\n".join(" ".join(w.text for w in line) for line in self.lines())

    def lines(self, tol: float = 3.0) -> list[list[Word]]:
        rows: list[list[Word]] = []
        for w in sorted(self.words, key=lambda w: (round(w.top), w.x0)):
            if rows and abs(rows[-1][0].top - w.top) <= tol:
                rows[-1].append(w)
            else:
                rows.append([w])
        return [sorted(r, key=lambda w: w.x0) for r in rows]

    def word_boxes(self) -> list[tuple[str, list[int]]]:
        return [(w.text, list(w.box)) for w in self.words]

    def page_png(self, resolution: int = 110) -> bytes:
        if self._image is None:
            with pdfplumber.open(self.path) as pdf:
                img = pdf.pages[0].to_image(resolution=resolution).original
                buf = io.BytesIO()
                img.convert("RGB").save(buf, format="PNG")
                self._image = buf.getvalue()
        return self._image


def load_pdf(path: str | Path) -> Document:
    with pdfplumber.open(str(path)) as pdf:
        page = pdf.pages[0]
        W, H = float(page.width), float(page.height)
        raw = page.extract_words(keep_blank_chars=False, use_text_flow=False, x_tolerance=1.5)
    words = []
    for w in raw:
        box = (int(1000 * w["x0"] / W), int(1000 * w["top"] / H), int(1000 * w["x1"] / W), int(1000 * w["bottom"] / H))
        box = tuple(max(0, min(1000, v)) for v in box)
        words.append(Word(w["text"], box, w["x0"], w["top"], w["x1"], w["bottom"]))
    return Document(str(path), words, W, H)


def from_word_boxes(words: list[str], boxes: list[list[int]]) -> Document:
    """Build a Document from pre-OCR'd words (e.g. SROIE) on the 0-1000 grid."""
    ws = [Word(t, tuple(b), b[0], b[1], b[2], b[3]) for t, b in zip(words, boxes)]
    return Document("<ocr>", ws, 1000, 1000)
