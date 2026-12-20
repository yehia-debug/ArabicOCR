"""Word reader: segment RTL, classify each crop, join letters, score against labels."""
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from src import classifier, segmenter


def read_word(gray, model, idx_to_class):
    """Returns (word, rtl_boxes, letters). letters[0] is the rightmost = first letter read."""
    _, _, boxes, crops = segmenter.segment(gray)
    letters = classifier.predict(model, idx_to_class, crops)
    return "".join(letters), boxes, letters


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_accuracy(pred, truth):
    """1 - normalized edit distance (1.0 = identical)."""
    return 1 - edit_distance(pred, truth) / max(len(pred), len(truth), 1)


def _font(size):
    for name in ("arial.ttf", "tahoma.ttf", "DejaVuSans.ttf"):  # any font with Arabic glyphs
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def annotate(gray, boxes, letters):
    """RGB image with RTL boxes, index numbers 1,2,3... above and predicted letters below."""
    fs = max(14, gray.shape[0] // 6)
    img = ImageOps.expand(Image.fromarray(gray).convert("RGB"), border=fs + 6, fill="white")
    draw, font, off = ImageDraw.Draw(img), _font(fs), fs + 6
    for i, ((x, y, w, h), letter) in enumerate(zip(boxes, letters), 1):
        x, y = x + off, y + off
        draw.rectangle([x, y, x + w, y + h], outline=(255, 0, 0), width=2)
        draw.text((x, y - fs - 4), str(i), fill=(0, 0, 255), font=font)
        draw.text((x, y + h + 2), letter, fill=(0, 150, 0), font=font)
    return img


def evaluate_words(folder, read, out_dir=None):
    """Score every row of folder/labels.csv (columns: filename,text).

    read(gray) -> (word, boxes, letters). Writes annotated images to out_dir if given.
    """
    folder = Path(folder)
    with open(folder / "labels.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    results = []
    for row in rows:
        gray = segmenter.load_gray(folder / row["filename"])
        word, boxes, letters = read(gray)
        results.append({"filename": row["filename"], "truth": row["text"], "pred": word,
                        "char_accuracy": char_accuracy(word, row["text"])})
        if out_dir:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            annotate(gray, boxes, letters).save(Path(out_dir) / f"{Path(row['filename']).stem}.png")
    n = max(len(results), 1)
    return {"n_words": len(results),
            "char_accuracy": sum(r["char_accuracy"] for r in results) / n,
            "word_accuracy": sum(r["pred"] == r["truth"] for r in results) / n,
            "words": results}
