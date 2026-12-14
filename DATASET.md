# Dataset: Fashion-MNIST

| Item | Value (per the dataset authors) |
|---|---|
| Source | Zalando Research, <https://github.com/zalandoresearch/fashion-mnist> |
| Content | Article images from Zalando's online catalogue |
| Size | 60,000 training + 10,000 test images (this project: 54,000 train / 6,000 validation / 10,000 test) |
| Image | 28 × 28 pixels, 8-bit grayscale (0-255), flattened to 784 features |
| Classes (10) | 0 T-shirt/top, 1 Trouser, 2 Pullover, 3 Dress, 4 Coat, 5 Sandal, 6 Shirt, 7 Sneaker, 8 Bag, 9 Ankle boot |
| Balance | Documented as 6,000 images per class in train, 1,000 per class in test (**verified at run time** in `outputs/class_counts.csv` and `outputs/test_audit.json`) |
| Licence | MIT (see the dataset repository) |

The authors describe the conversion from catalogue photos as: trim borders, resize the longest edge to 28 px,
sharpen, centre on a 28×28 canvas, invert intensities, convert to 8-bit grayscale. Consequence: items are
isolated, centred, front-facing, on a plain background, at very low resolution (see REPORT.md, Task 1 and Task 7).

## How to obtain the data

The data is **not stored in this repository**. `src/data_loader.py` loads it automatically:

1. `tf.keras.datasets.fashion_mnist.load_data()` (downloads to `~/.keras/datasets/` on first use), or, if
   TensorFlow/Keras cannot fetch it,
2. the four official IDX files are downloaded from the dataset's public mirror into `data/`.

Manual alternative: download the four `*-ubyte.gz` files from the GitHub page above into `data/` and run
`python -m src.run_all --source idx`.

## Data-handling protocol used in this project

* Official 60,000 training images -> stratified 54,000 train / 6,000 validation split (seed 42).
* Exploration (EDA) uses the training split only.
* Normalisation statistics (scalar mean/std after dividing by 255) are fitted on the 54,000 training images only.
* The official 10,000 test images are wrapped in a guard (`Splits.get_test`) that raises an error until
  `unlock_test()` is called after model selection; every read is logged to `outputs/test_audit.json`.
