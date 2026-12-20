# Arabic OCR

Reads a single Arabic word written as **separate letters** from a photo, without an off-the-shelf OCR engine. It finds each letter with classical image processing, classifies it with a small neural network (ResNet18), and joins the results right to left. It runs on your own computer.

91.2% character accuracy on the isolated-letter validation set.

## Example result

![A handwritten word with each letter boxed, numbered right to left and labelled](docs/result-1.jpg)

## Quick start

1. Install [Python 3.12 to 3.14](https://www.python.org/downloads/).
   On Windows, tick **Add python.exe to PATH** in the installer.
2. On this GitHub page, click **Code** > **Download ZIP**, then unzip it.
3. Put photos of single words in `data/raw/words` (skip this to try the sample).
4. Start it:
   - **Windows:** double-click `run.bat` (or drag an image onto it).
     If Windows shows "Windows protected your PC", click **More info** > **Run anyway**.
   - **Mac / Linux:** run `sh run.sh` in a terminal in this folder.

The first start downloads the requirements and takes a few minutes. Annotated images are saved to `data/output`; check those, because some terminals draw Arabic text wrongly.

## Training data

The model was trained on the [Arabic Handwritten Characters Dataset](https://github.com/mloey/Arabic-Handwritten-Characters-Dataset) (El-Sawy, Loey and EL-Bakry, 2017). The dataset is not included here. To retrain, sort its images into `data/raw/train/<letter>/` and `data/raw/val/<letter>/`, then run `python -m src.cli --train`.

## Limitations and challenges

**Limitations**
- We wanted to read handwritten words. Joined handwriting mostly came out wrong. Not solved: write the letters separately.
- We wanted to read text, but the reader takes one word per image. Two words run together with no space. Not solved.
- Only the 28 basic letters are known. No hamza, ta marbuta or diacritics. Not solved.
- Look-alike letters that differ by dots are sometimes confused. Not solved.
- Real-photo testing is tiny: two separated-letter words, both read correctly. Not solved: expect more errors on your photos.

**Challenges**
- Printing Arabic crashed the program on Windows. Solved by switching its output to UTF-8.

## License

[MIT](LICENSE)
