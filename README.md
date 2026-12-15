# Euro Coin Counter

#### Video Demo: [video link](https://youtu.be/kBKj_THo6tw)

#### Description:

Euro Coin Counter is an iPhone app that counts Euro coins from a photo. You take a picture of the coins on a table (or pick one from the photo library), and the app draws a labelled box around every coin and shows the total value, e.g. "3,47 €", plus a breakdown like "2× 1 €, 3× 20 Cent, …". Behind it is a YOLO object detection model that I fine-tuned in Python on about 2,750 labelled coin images, converted to CoreML and integrated into a SwiftUI app.

## Motivation

In Germany (my home country), people still use cash a lot, but counting coins is quite tedious. I had the idea that this could be simplified using machine learning and the camera of a smartphone. With that idea in mind, I started researching how this could be solved and ended up with a transfer learning approach combined with a SwiftUI iOS app, which does the job in a few seconds (but is not perfect yet, see below).

## Project Structure

The project has two parts:

1. **A Python machine learning pipeline** (`scripts/` and `training/`) that prepares the data, trains the model, evaluates it the way the app uses it and exports it for iOS.
2. **A native iOS app** (`ios_app/`) written in Swift/SwiftUI that runs the model on the device. No internet connection or server is needed.

```
coinCounter/
├── pyproject.toml / poetry.lock   # Python dependencies (Poetry)
├── images/                        # My own coin photos (not committed) 
├── data/                          # Datasets (not committed, see .gitignore)
│   └── dataset.yaml               # Paths and class names for YOLO
├── scripts/                       # One-off data preparation (see note below)
│   ├── download_kaggle.py         # For completeness only (see disclaimer)
│   └── process_datasets.py        # For completeness only (see disclaimer)
├── training/
│   ├── train.py                   # Fine-tunes the model
│   ├── evaluate.py                # Measures if the € total is correct
│   └── export.py                  # Converts the model to CoreML
└── ios_app/CoinCounter/CoinCounter/
    ├── CoinCounterApp.swift
    ├── ContentView.swift
    ├── CoinViewModel.swift
    ├── CoinDetector.swift
    ├── BoundingBoxView.swift
    ├── ImagePicker.swift
    └── best.mlpackage             # The exported model
```

## How to Run It

```bash
poetry install --with export
poetry run python training/train.py
poetry run python training/evaluate.py
poetry run python training/export.py
```

`data/dataset.yaml` contains an absolute path to `data/labeled`, which has to be adjusted on another machine. Ultralytics nests relative output paths, so the trained weights end up in `runs/detect/runs/detect/<name>/weights/best.pt`. `train.py` prints the exact path at the end. After the export, `best.mlpackage` is copied into `ios_app/CoinCounter/CoinCounter/`. The app is then built in Xcode and installed on an iPhone (Developer Mode must be enabled on the phone).

## The Machine Learning Pipeline

### Data preparation: `scripts/` (not part of the grading)

**DISCLAIMER:** The two scripts for downloading and processing the images in `scripts/` were a one-off step to build the dataset and are entirely AI generated. I ran them once at the beginning and did not rework them afterwards, so they are included for completeness and reproducibility but are **not meant to be part of the graded code**.

- `download_kaggle.py` downloads two public datasets from Kaggle (janstaffa/euro-coins-dataset and davidemartinelli/euro-coins-and-bills).
- `process_datasets.py` merges them into one YOLO dataset in `data/labeled/`. The tricky part was that each dataset uses a different class order. The davidemartinelli set even contains bank notes as classes 0–3 and lists the coins in reverse order, so the script removes the bills and remaps all labels to one common order: `1c, 2c, 5c, 10c, 20c, 50c, 1e, 2e`. It then splits the images 70/20/10 into train, validation and test (with a fixed seed) and writes `dataset.yaml`.

In addition, I photographed a few real piles of mixed coins myself (`images/`, not committed), labelled them in Roboflow and let Roboflow create augmented versions. These photos are the closest to how the app is actually used. The final dataset has 2,751 images: 1,924 train, 551 validation and 276 test.

### Training: `training/train.py`

`train.py` fine-tunes a YOLO model that was pre-trained on the COCO dataset. YOLO is a single-stage detector, meaning it finds *where* the coins are and *which* coin each one is in one pass, which is fast enough for a phone. The base model and run name can be chosen via `--model` and `--name`. The script uses a low learning rate (`lr0=0.001`) with a short warm-up and a cosine schedule, so the pre-trained weights are only adjusted gently. Early stopping (`patience=15`) ends training when the validation score stops improving. Training ran on the Mac's GPU (`device="mps"`) with a batch size of 8 to avoid running out of memory.

### Evaluation: `training/evaluate.py`

The standard YOLO metric (mAP) was already above 0.98 for all classes, but that did not tell me whether the app shows the **correct amount of money**. So `evaluate.py` evaluates the model the way the app uses it: for each test image it adds up the values of all coins detected with at least 70% confidence (the same threshold as in the app) and compares this to the true total. It prints:

- **Exact-total accuracy**: share of images where the total is exactly right,
- **Mean absolute error** in €,
- **Per-coin recall**: how many coins of each type were found.

Values are calculated in integer cents to avoid floating-point rounding problems. The results of the final model:

| Metric | Result |
|---|---|
| Exact-total accuracy | 212 / 276 = **76.8%** |
| Mean absolute error | €0.035 |

| Coin | Detected / true | Recall |
|---|---|---|
| 1 Cent | 242 / 254 | 95.3% |
| 2 Cent | 226 / 249 | 90.8% |
| 5 Cent | 114 / 120 | 95.0% |
| 10 Cent | 150 / 166 | 90.4% |
| 20 Cent | 110 / 114 | 96.5% |
| 50 Cent | 26 / 26 | 100.0% |
| 1 € | 48 / 54 | 88.9% |
| 2 € | 31 / 31 | 100.0% |
| **All coins** | **947 / 1014** | **93.4%** |


### Export: `training/export.py`

`export.py` converts the trained model weights into Apple's CoreML format with `nms=True`. This builds Non-Maximum Suppression (removing duplicate boxes for the same coin) into the model itself, so Vision directly returns finished detections and I did not have to implement it in Swift. The image size (640) must match the one used in training. The file must stay named `best.mlpackage`, because Xcode generates a Swift class with the same name (`best`) from it, which `CoinDetector.swift` uses.

## The iOS App

The app follows the MVVM pattern: the view only displays data, the ViewModel holds the state, and the detector does the actual work.

- **`CoinCounterApp.swift`** is the entry point and opens `ContentView`.
- **`ContentView.swift`** is the main screen. It shows the photo with the bounding boxes on top, the total, the number of coins, a tag for each coin type (e.g., "2× 50 Cent") and a hint if some coins could not be identified with certainty. Two buttons open the camera or the photo library. Errors (e.g. no camera available) are shown in an alert, and the phone gives a short haptic feedback when a result appears. The coin tags are arranged by a small custom `FlowLayout`, which places views next to each other and starts a new row when there is no more space.
- **`CoinViewModel.swift`** holds the selected image, the result, a loading flag and an error message as `@Published` properties, so the UI updates automatically. It starts the detection and passes the result back to the main thread.
- **`CoinDetector.swift`** loads the CoreML model and runs it with Vision on a background thread. It also passes the photo's orientation to Vision. Without this, iPhone photos (which store their rotation separately in metadata) were processed sideways and the boxes ended up in the wrong place.
- **`BoundingBoxView.swift`** draws one coloured ellipse with a label per coin. Vision returns coordinates from 0 to 1 with the origin at the bottom left, while SwiftUI starts at the top left, so the y-axis is flipped here.
- **`ImagePicker.swift`** wraps UIKit's `UIImagePickerController` so it can be used in SwiftUI.

## Design Choices

**Which model?** I compared several base models and settings on the exact-total accuracy of the test set:

| Model | Setting | Exact total | Mean error |
|---|---|---|---|
| **YOLOv8s** | full fine-tuning | **76.8%** | **€0.035** |
| YOLO26s | full fine-tuning | 74.3% | €0.054 |
| YOLO26s | first 10 layers frozen | 71.0% | €0.044 |
| YOLOv8n | full fine-tuning | 63.8% | €0.076 |

Interestingly, the newer YOLO26s was not better than YOLOv8s for this task. Freezing the backbone made training faster but the results worse, so all layers are trained (*note: the frozen run also used a higher learning rate of 0.01 instead of 0.001, so the comparison is not perfectly fair*). The small model (v8s) was clearly better than the nano model (v8n), especially for 5 Cent and 1 €, while detection on the phone was still fast. The larger file size does not matter here because the app analyses single photos, not a live video stream.

**Two confidence thresholds.** With a single threshold of 0.5, the app sometimes found more coins than were in the picture. With 0.7 those false detections mostly disappeared, but uncertain coins were then silently ignored. So the app now uses two thresholds: coins above 70% are counted, and coins between 30% and 70% are shown in the image but not added to the total, together with a hint like "1 coin could not be identified with certainty". This way the user knows when to check the result.

**Photo instead of live camera.** A live camera mode would be nice, but the training data consists of still photos, and motion would make detection less reliable. A single photo was the simpler and more robust choice.

## Limitations

- **The national side.** On my iPhone the detection works well when the coins lie with the value side up, but badly on the national side. The value side looks the same in every Euro country, while each country has its own national designs, and many of them appear only rarely in the training data. On top of that, several coins of one country share the same design (German 1, 2 and 5 Cent all show the oak twig, 10, 20 and 50 Cent the Brandenburg Gate), so the coins can only be distinguished by their relative size and their edges, both of which are hard to make out in a photo.
- **1 € is the weakest coin** with 88.9% recall on the test set. Since every missed 1 € coin is a large error, more 1 € images would be the most effective improvement.
- Coins that overlap a lot or lie on a very busy background are harder to detect.
- My own images (which should matter most for the final model) were taken on only two different backgrounds, so new backgrounds could confuse the model.

Possible next steps would be to photograph and label more national sides and 1 € coins and retrain the model. Images on a wider variety of backgrounds would also help. As labelling was very time-consuming and did not add much to my learning, I stopped at this point, so the app is not production-ready yet.

Furthermore, the app has a very basic design, which does the job but is not particularly pretty.

## Use of AI

As mentioned above, the scripts for downloading and preprocessing the Kaggle images were generated with Claude Code and are not part of the graded submission.

For the rest, I used Claude Code as a sparring partner and GitHub Copilot for code auto-completion (but never without checking the auto-completed code myself). While I am familiar with Python and machine learning, I did not know Swift before. Therefore, I had Claude Code generate a first, very basic version of the Swift part, let it explain everything to me in detail until I understood how it worked, and then reworked it step by step into my own version, which is much more user-friendly.

For the Python part of the project (`training/`), I also had Claude Code write a first version, which I then rewrote and customised. Here, the main purpose of using AI was to get a working prototype quickly and see whether what I wanted to achieve could be done at all.

Furthermore, as I'm not a native speaker, I had Claude Code check my comments and this README for spelling, grammar and clarity.
