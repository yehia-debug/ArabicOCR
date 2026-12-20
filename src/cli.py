"""CLI: python -m src.cli [IMAGE ...] [--debug] | --train | --eval-words

With no image, reads every picture in data/raw/words (or data/samples if that is empty)."""
import argparse
import json
import sys
from pathlib import Path

import cv2

from src import classifier, reader, segmenter

MODEL_PATH = Path("models/arabic_char_cnn.pt")
DEBUG_DIR = Path("data/debug")
INPUT_DIRS = (Path("data/raw/words"), Path("data/samples"))
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


def default_images(folders=INPUT_DIRS):
    """Images in the first folder that has any."""
    for folder in folders:
        found = sorted(f for f in Path(folder).glob("*") if f.suffix.lower() in IMAGE_SUFFIXES)
        if found:
            return found
    return []


def save_debug(gray, out=DEBUG_DIR):
    """Binary image, raw component boxes vs dot-merged RTL boxes, and the 64x64 crops."""
    out.mkdir(parents=True, exist_ok=True)
    binary, raw, boxes, crops = segmenter.segment(gray)
    cv2.imwrite(str(out / "binarized.png"), binary)

    raw_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for x, y, w, h in raw:
        cv2.rectangle(raw_img, (x, y), (x + w, y + h), (0, 0, 255), 1)
    cv2.imwrite(str(out / "raw_boxes.png"), raw_img)

    merged = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for i, (x, y, w, h) in enumerate(boxes, 1):
        cv2.rectangle(merged, (x, y), (x + w, y + h), (0, 160, 0), 2)
        cv2.putText(merged, str(i), (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    cv2.imwrite(str(out / "merged_rtl_boxes.png"), merged)

    for i, crop in enumerate(crops, 1):
        cv2.imwrite(str(out / f"char_{i:02d}.png"), crop)


def main():
    p = argparse.ArgumentParser(description="Arabic character/word classifier")
    p.add_argument("images", nargs="*", help="images to read")
    p.add_argument("--train", action="store_true", help="fine-tune ResNet18 on DATA_DIR/train and /val")
    p.add_argument("--eval-words", action="store_true", help="score DATA_DIR/test_words/labels.csv")
    p.add_argument("--predict", metavar="IMAGE", help="read the word in an image")
    p.add_argument("--data-dir", default="data/raw")
    p.add_argument("--output-dir", default="data/output")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--debug", action="store_true", help=f"save segmentation steps to {DEBUG_DIR}")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows default cannot print Arabic
    images = args.images + ([args.predict] if args.predict else [])
    if not (images or args.train or args.eval_words):
        images = default_images()
        if not images:
            p.error(f"put word images in {INPUT_DIRS[0]} or pass an image path")
    out = Path(args.output_dir)

    if args.train:
        acc = classifier.train(args.data_dir, MODEL_PATH, out, epochs=args.epochs)
        print(f"best val character accuracy: {acc:.4f} (report + confusion matrix in {out})")

    if args.eval_words or images:
        model, idx_to_class = classifier.load_model(MODEL_PATH)

        def read(gray):
            return reader.read_word(gray, model, idx_to_class)

        for path in images:
            gray = segmenter.load_gray(path)
            word, boxes, letters = read(gray)
            out.mkdir(parents=True, exist_ok=True)
            saved = out / f"{Path(path).stem}_pred.png"
            reader.annotate(gray, boxes, letters).save(saved)
            print(f"{Path(path).name}: {word}  (saved {saved})")
            if args.debug:
                save_debug(gray)

        if args.eval_words:
            res = reader.evaluate_words(Path(args.data_dir) / "test_words", read, out / "words")
            out.mkdir(parents=True, exist_ok=True)
            (out / "word_report.json").write_text(
                json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"{res['n_words']} words  char acc {res['char_accuracy']:.4f}  "
                  f"word acc {res['word_accuracy']:.4f}")


if __name__ == "__main__":
    main()
