# Dataset setup

The training script expects the training file at `data/train_data.txt`.

Each training row must use this format:

```text
ID ::: TITLE ::: GENRE ::: DESCRIPTION
```

The supplied dataset description identifies the source as:

`ftp://ftp.fu-berlin.de/pub/misc/movies/database/`

The large raw train/test files are not committed here because the provided metadata does not state a redistribution licence. Obtain the dataset from a source where you have permission to use it, then place `train_data.txt` in this folder. The optional test files are not required for the training/validation pipeline.

The training pipeline creates a stratified 80/20 split from `train_data.txt` for model comparison.
