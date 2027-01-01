# CNN Image Classification

Two AI-assisted coursework experiments recovered from previously saved computational-intelligence notebooks: a binary Cat/Dog classifier and a PneumoniaMNIST classifier. Both implement a three-block convolutional network in PyTorch with batch normalization, pooling, dropout, Adam, and validation tracking. Only source code is shared; the original coursework instructions, datasets, patient images and claims without recorded evidence are not included.

## Run

```bash
pip install -r requirements.txt
python cats_dogs.py
python pneumonia_mnist.py
```

For the first script, supply your authorized two-class ImageFolder dataset as `data/<class>/*.jpg`. The class order is inferred from the folders. For the second, obtain the official 28×28 PneumoniaMNIST NPZ from [MedMNIST](https://medmnist.com/) and put it at `pneumoniamnist.npz`; the official splits are retained. Cite the dataset authors when reporting experiments. Both scripts use CUDA, Apple MPS, or CPU. This is educational research, not a clinical system.

## Reproducibility and changes

The original model architectures and training/evaluation loops were retained. During portfolio preparation, the Cat/Dog train and validation transforms were separated (the original split shared the same underlying dataset, causing both transforms to be overwritten), RNG seeding and headless plotting were added, and dataset paths were documented. The original data files and full training logs were unavailable; accuracy, AUC and model comparison claims are not published as verified results. CI checks forward passes and a synthetic gradient step; these checks are not evidence of real-data performance.
