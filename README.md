# Multi-Model Deep Learning Notebook

This repository contains [i220589.ipynb](./i220589.ipynb), a multi-task machine learning notebook with three separate experiments:

1. Signature identification and forgery classification
2. MNIST handwritten-digit generation using PixelCNN
3. Shakespeare word prediction using a word-level LSTM

## Project Overview

### 1. Signature Classification

The signature experiment trains models to classify grayscale signature images into 128 person/genuineness classes.

**Dataset**

- Training directory: `sign_data/train`
- Test directory: `sign_data/test`
- Original training images: 1,649
- Original test images: 500
- Total global classes: 128
- Test classes: 42

Each class corresponds to a folder. Genuine and forged signatures are represented by folders such as `049` and `049_forg`.

**Preprocessing**

- Read images with OpenCV
- Convert images to grayscale
- Resize every image to `128 x 128`
- Normalize CNN pixel values to the range `[0, 1]`
- Create augmented versions through resizing, rotation, translation, scaling, and combined transformations
- Use 9,894 augmented training images
- Keep the 500 original test images unchanged

**CNN Input**

- Shape: `[batch, 1, 128, 128]`
- Batch size: 16
- Labels: integers from 0 to 127

**CNN Output**

- Tensor containing 128 class scores
- `argmax` selects the predicted signature class
- The cross-entropy loss is optimized with Adam

**CNN Architecture**

- Four convolution blocks
- Convolution channel sizes: 32, 64, 128, and 256
- Batch normalization
- Max pooling
- Convolution dropout: 0.3
- Fully connected layers: 512 and 256 units
- Final output layer: 128 units
- Fully connected dropout: 0.5

**Traditional Models**

The notebook also extracts:

- HOG features: 8,100 values per image
- SIFT features: fixed-size 300-value vectors using up to 100 keypoints per image

For both feature types, it trains:

- Support Vector Machine
- Random Forest
- Logistic Regression

**Recorded Signature Results**

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| SVM + HOG | 98.40% | 91.30% | 89.86% | 90.53% |
| Logistic Regression + HOG | 98.00% | 92.74% | 91.48% | 92.01% |
| Random Forest + HOG | 91.40% | 66.91% | 62.12% | 63.82% |
| CNN | 95.80% | 96.87% | 96.12% | 96.04% |
| SVM + SIFT | 15.00% | 15.93% | 6.95% | 8.04% |
| Logistic Regression + SIFT | 16.20% | 14.19% | 5.98% | 7.64% |
| Random Forest + SIFT | 10.60% | 6.59% | 3.99% | 4.29% |

**Saved Signature Files**

- `best_cnn_model.pth`
- `cnn_training_curves.png`
- `confusion_matrices.png`
- `all_models_comparison.png`
- `training_curves_augmented.png`
- `sample_signatures.png`
- `augmentation_comparison.png`
- `hog_visualization.png`
- `sift_visualization.png`

### 2. PixelCNN for MNIST

The PixelCNN experiment learns the joint distribution of MNIST pixels and generates digits one pixel at a time.

**Dataset**

- MNIST training images: 60,000
- MNIST test images: 10,000
- Image size: `28 x 28`
- Input channels: 1
- Pixel values: normalized to `[0, 1]`
- Batch size: 64

**Input**

- Partial or complete MNIST grayscale images
- The model uses masked convolutions to prevent it from seeing the current pixel or any pixel below or to the right of it

**Output**

- 256 logits for every image pixel, corresponding to 256 grayscale intensity levels
- During generation, each pixel intensity is sampled with `torch.multinomial`
- The generated samples are 16 handwritten digits unless another sample count is selected

**Architecture**

- MaskedConv2d layer with Type A or Type B masks
- Default PixelCNN: 64 filters, 7 convolution layers, and kernel size 5
- Hyperparameter configurations:
  - Small: 32 filters, 5 layers, kernel size 3
  - Medium: 64 filters, 7 layers, kernel size 7
  - Deep: 64 filters, 10 layers, kernel size 7
- Loss: cross-entropy between the target pixel intensity and the predicted 256-bin distribution

**Generated Image Files**

- `mnist_samples.png`
- `generated_images.png`
- `real_vs_generated.png`
- `masks.png`
- `hyperparameter_comparison.png`
- `loss_epoch_5.png`
- `loss_epoch_10.png`
- `loss_epoch_15.png`
- `loss_epoch_20.png`

### 3. Shakespeare Word-Level LSTM

The LSTM experiment predicts the next word of Shakespeare text.

**Dataset**

- Text file: `alllines.txt`
- Text is lowercased
- Punctuation is removed
- Words are converted to integer indices

**Input**

- A sequence of the previous 10 words
- Example: `to be or not to`
- Input tensor shape: `[batch, 10]`
- Training and validation split: 90% / 10%

**Output**

- A probability distribution over the word vocabulary
- The predicted word is sampled or selected from the top-k candidates
- The model can generate additional words by appending each prediction and retaining the most recent 10 words

**Architecture**

- Embedding size: 256
- LSTM size: 512
- LSTM layers: 2
- Dropout: 0.3
- Output size: vocabulary size
- Optimizer: Adam
- Learning rate: 0.001
- Epochs: 20
- Batch size: 256

**Recorded LSTM Result**

- Final validation accuracy: 12.92%
- Final validation loss: 6.0694
- Trainable parameters: 14,702,592

**Saved LSTM Files**

- `shakespeare_lstm_model.pth`
- `preprocessed_data.pkl`
- `lstm_training_results.png`
- `training_loss_final.png`

## Environment

The notebook was executed with CUDA-enabled PyTorch.

- PyTorch: `2.9.1+cu130`
- GPU: NVIDIA GeForce RTX 2060
- CUDA: 13.0
- cuDNN: 91200

The notebook falls back to CPU if CUDA is unavailable.

## Dependencies

Install the following packages:

```bash
pip install torch torchvision torchaudio
pip install numpy pandas matplotlib seaborn pillow opencv-python
pip install scikit-learn scikit-image tqdm ipywidgets requests
```

## Running the Notebook

1. Open the project directory in VS Code or Jupyter.
2. Select a Python environment with the dependencies above.
3. Ensure this directory structure exists:

```text
sign_data/
  train/
  test/
alllines.txt
i220589.ipynb
```

4. Run [i220589.ipynb](./i220589.ipynb) from top to bottom.

The notebook uses `./data` for the automatically downloaded MNIST dataset.

## Expected Project Structure

```text
Gen1/
├── i220589.ipynb
├── README.md
├── alllines.txt
├── sign_data/
│   ├── train/
│   ├── test/
│   └── train_augmented/
├── data/
│   └── MNIST/
├── best_cnn_model.pth
├── shakespeare_lstm_model.pth
├── cnn_training_curves.png
├── generated_images.png
├── lstm_training_results.png
└── all_models_comparison.png
```

## Inference Summary

**Signature CNN**

```text
Input:  128 x 128 grayscale signature image
Output: One of 128 genuine/forged signer classes
```

**PixelCNN**

```text
Input:  Partial 28 x 28 MNIST pixel grid
Output: 256 probability values for the next pixel intensity
```

**Shakespeare LSTM**

```text
Input:  A sequence of 10 words
Output: A probability distribution over the next word
```
