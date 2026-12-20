"""Classical preprocessing and right-to-left character segmentation (no OCR engine)."""
import cv2
import numpy as np
from PIL import Image, ImageOps

CHAR_SIZE = 64


def load_gray(path):
    """Load an image as uint8 grayscale, honouring the EXIF orientation of phone photos."""
    return np.array(ImageOps.exif_transpose(Image.open(path)).convert("L"))


def binarize(gray):
    """Gaussian blur + Otsu, inverted so ink is 255 and background is 0."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]


def find_components(binary, min_area=None):
    """Bounding boxes (x, y, w, h) of connected blobs, dropping speckle noise."""
    if min_area is None:  # scale with resolution so phone photos and small scans both work
        min_area = max(8, int(1e-4 * binary.size))
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    return [tuple(int(v) for v in s[:4]) for s in stats[1:] if s[4] >= min_area]


def merge_dots(boxes, dot_ratio=0.35):
    """Attach small blobs (nuqat) to the letter body above/below them.

    A blob is a dot when both sides are < dot_ratio * tallest box. It joins the body with the
    most horizontal overlap and the smallest vertical gap. Dots with no body stay separate.
    """
    if not boxes:
        return []
    tall = max(h for _, _, _, h in boxes)
    is_dot = [w < dot_ratio * tall and h < dot_ratio * tall for _, _, w, h in boxes]
    bodies = [[x, y, x + w, y + h] for b, d in zip(boxes, is_dot) if not d for x, y, w, h in [b]]
    loose = []
    for (x, y, w, h), d in zip(boxes, is_dot):
        if not d:
            continue
        best, best_gap = None, 0.5 * tall  # ignore bodies further away than half a line
        for body in bodies:
            if min(x + w, body[2]) - max(x, body[0]) <= 0:
                continue
            gap = max(body[1] - (y + h), y - body[3], 0)
            if gap <= best_gap:
                best, best_gap = body, gap
        if best is None:
            loose.append([x, y, x + w, y + h])
        else:
            best[:] = [min(best[0], x), min(best[1], y), max(best[2], x + w), max(best[3], y + h)]
    return [(a, b, c - a, d - b) for a, b, c, d in bodies + loose]


def sort_rtl(boxes):
    """Right-to-left reading order: rightmost edge first."""
    return sorted(boxes, key=lambda b: b[0] + b[2], reverse=True)


def crop_char(binary, box, size=CHAR_SIZE, pad=0.15):
    """Centre the glyph on a square canvas with padding, then resize to size x size."""
    x, y, w, h = box
    side = int(max(w, h) * (1 + 2 * pad))
    canvas = np.zeros((side, side), np.uint8)
    top, left = (side - h) // 2, (side - w) // 2
    canvas[top:top + h, left:left + w] = binary[y:y + h, x:x + w]
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def segment(gray):
    """Full pipeline. Returns (binary, raw_boxes, rtl_boxes, crops).

    shortcut: relies on letters being separate blobs (isolated/handwritten-spaced letters);
    fully connected cursive print needs a stroke-level splitter, upgrade if you need that.
    """
    binary = binarize(gray)
    raw = find_components(binary)
    boxes = sort_rtl(merge_dots(raw))
    return binary, raw, boxes, [crop_char(binary, b) for b in boxes]
