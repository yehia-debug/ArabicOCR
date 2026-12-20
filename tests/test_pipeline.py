"""Fast tests on synthetic images; no pretrained weights are downloaded."""
import cv2
import numpy as np
import torch
from PIL import Image

from src import classifier, cli, reader, segmenter


def synthetic_word():
    """White page, black 'letters'. Right to left: body+dot below, body+2 dots above, plain body."""
    img = np.full((140, 260), 255, np.uint8)
    cv2.rectangle(img, (200, 40), (240, 100), 0, -1)
    cv2.circle(img, (220, 118), 6, 0, -1)
    cv2.rectangle(img, (120, 40), (170, 100), 0, -1)
    cv2.circle(img, (135, 22), 6, 0, -1)
    cv2.circle(img, (155, 22), 6, 0, -1)
    cv2.rectangle(img, (40, 40), (80, 100), 0, -1)
    img[5, 5] = 0  # speckle noise
    return img


def test_otsu_binarization_ink_is_foreground():
    binary = segmenter.binarize(synthetic_word())
    assert set(np.unique(binary)) <= {0, 255}
    assert binary[70, 220] == 255 and binary[130, 10] == 0


def test_dots_merge_into_letters_and_order_is_rtl():
    _, raw, boxes, crops = segmenter.segment(synthetic_word())
    assert len(raw) == 6  # 3 bodies + 3 dots, speckle filtered
    assert len(boxes) == 3
    assert [b[0] + b[2] for b in boxes] == sorted([b[0] + b[2] for b in boxes], reverse=True)
    x, y, _, h = boxes[0]  # rightmost letter now includes its dot below
    assert y + h >= 124 and x <= 200
    assert all(c.shape == (64, 64) for c in crops)


def test_cnn_forward_and_training_step_without_download():
    model = classifier.build_model(5, pretrained=False)
    x, y = torch.randn(4, 3, 64, 64), torch.tensor([0, 1, 2, 3])
    assert model(x).shape == (4, 5)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    assert np.isfinite(classifier.train_step(model, opt, x, y))
    letters = classifier.predict(model, dict(enumerate("abcde")), [np.zeros((64, 64), np.uint8)] * 2)
    assert len(letters) == 2 and set(letters) <= set("abcde")


def test_train_saves_checkpoint_and_reports(tmp_path):
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        for cls in ("a", "b"):
            d = tmp_path / "raw" / split / cls
            d.mkdir(parents=True)
            for i in range(4):
                cv2.imwrite(str(d / f"{i}.png"), rng.integers(0, 255, (32, 32), dtype=np.uint8))
    model_path = tmp_path / "m.pt"
    classifier.train(tmp_path / "raw", model_path, tmp_path / "out", epochs=1, pretrained=False)
    _, idx_to_class = classifier.load_model(model_path)
    assert idx_to_class == {0: "a", 1: "b"}
    assert (tmp_path / "out" / "confusion_matrix.png").exists()
    assert (tmp_path / "out" / "evaluation_report.json").exists()


def test_word_and_char_accuracy(tmp_path):
    assert reader.edit_distance("kitten", "sitting") == 3
    assert reader.char_accuracy("abc", "abc") == 1.0
    assert reader.char_accuracy("abd", "abc") == 1 - 1 / 3
    cv2.imwrite(str(tmp_path / "w1.png"), synthetic_word())
    cv2.imwrite(str(tmp_path / "w2.png"), synthetic_word())
    (tmp_path / "labels.csv").write_text("filename,text\nw1.png,abc\nw2.png,abc\n", encoding="utf-8")
    guesses = iter(["abc", "abd"])
    res = reader.evaluate_words(tmp_path, lambda g: (next(guesses), [], []), tmp_path / "out")
    assert res["word_accuracy"] == 0.5
    assert abs(res["char_accuracy"] - (1 + 2 / 3) / 2) < 1e-9
    assert (tmp_path / "out" / "w1.png").exists()


def test_debug_outputs(tmp_path):
    cli.save_debug(synthetic_word(), tmp_path)
    names = {p.name for p in tmp_path.iterdir()}
    assert {"binarized.png", "raw_boxes.png", "merged_rtl_boxes.png", "char_01.png", "char_03.png"} <= names


def test_frame_ignores_position_and_scale_of_glyph():
    small = np.zeros((32, 32), np.uint8)
    small[2:12, 3:13] = 255
    big = np.zeros((96, 96), np.uint8)
    big[50:80, 40:70] = 255
    a, b = (np.array(classifier.frame(Image.fromarray(i)), float) for i in (small, big))
    assert np.abs(a - b).mean() < 20  # same framing, up to resampling
    assert classifier.frame(Image.new("L", (32, 32))).getbbox() is None


def test_default_images_uses_first_folder_with_pictures(tmp_path):
    empty, full = tmp_path / "a", tmp_path / "b"
    empty.mkdir()
    full.mkdir()
    (empty / ".gitkeep").touch()
    (full / "x.PNG").touch()
    assert cli.default_images((empty, full)) == [full / "x.PNG"]
    assert cli.default_images((empty,)) == []
