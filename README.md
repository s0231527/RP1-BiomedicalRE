# Biomedical Relation Extraction on BioRED

## Overview

This repository implements a biomedical relation extraction (RE) system using pretrained transformer-based language models. The system is designed to identify relationships between biomedical concepts in scientific abstracts from the BioRED dataset.

The implementation supports two experimental paradigms, multiple pretrained encoders, and two classification architectures. It also provides configurable training procedures, evaluation metrics, threshold optimization, and inference timing measurements.

## Repository Structure

The repository is organized into the following Python modules:

```text
repository/
│
├── config.py                   # Experiment configuration and encoder definitions
├── data.py                     # Dataset loading, parsing, and preprocessing
├── encoders.py                 # Transformer-based document encoders
├── heads.py                    # Classification heads
├── losses.py                   # Loss function implementations
├── metrics.py                  # Evaluation metrics and timing statistics
├── model.py                    # Main relation extraction model
├── train.py                    # Main entry point for running experiments
├── trainer.py                  # Training and evaluation loop
├── utils.py                    # Utility functions (seeding, device management)
│
├── requirements.txt
├── data/                       # BioRED dataset
│   ├── biored
│   │    ├── original           # The original files
│   │    └── processed          # Processed BioRED data files acquired from the original
│   └──preprocess_biored.py     # Scripts to process BioRED data files
└── runs/                       # Experiment outputs (generated automatically)
```

## 1. Installation

### Requirements

The project requires Python and the following libraries:

- PyTorch (>= 2.1)
- Transformers (>= 4.48)
- Scikit-learn
- NumPy

Install the dependencies using:

```bash
pip install -r requirements.txt
```

It is recommended to use a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

For Windows:

```bash
venv\Scripts\activate
pip install -r requirements.txt
```

### Hardware

A CUDA-compatible GPU is recommended for training, particularly when using long-context encoders or processing large datasets.

The code automatically selects a GPU when CUDA is available. Otherwise, it falls back to the CPU.

## 2. Dataset Preparation

Before running experiments, the original BioRED dataset must be preprocessed into the format expected by the relation extraction models.

This repository provides a command-line preprocessing script, `preprocess_biored.py`, which supports three preprocessing strategies:

- **Plain:** Converts the original BioRED data without inserting entity markers.
- **Document-level:** Inserts entity markers for all concepts in an abstract.
- **Per-concept-pair:** Creates a separate sample for every candidate concept pair, marking the two concepts as E1 and E2.

### 2.1. Dataset Directory Structure

Place the original BioRED BioC JSON files in `data/biored/original/`.

The directory structure should look like this:

```text
data/
└── biored/
    ├── original/
    │   ├── Train.BioC.JSON
    │   ├── Dev.BioC.JSON
    │   └── Test.BioC.JSON
    │
    └── processed/
        └── (generated automatically)
```

The processed directory is created automatically if it does not exist.

### 2.2. Preprocessing

Run `preprocess_biored.py` from the repository root to preprocess the original BioRED files.

The preprocessing strategy is selected using the `--mode` argument.

#### Mode 1: Plain preprocessing

Converts the original BioRED data into a document-level JSON representation without inserting entity markers.

```bash
python preprocess_biored.py --mode plain
```

Generated files:

```text
data/biored/processed/
├── train.JSON
├── dev.JSON
└── test.JSON
```

This mode preserves the original concept annotations and candidate concept pairs, including their binary relation labels.

#### Mode 2: Document-level entity marking

Processes each abstract as a single document and inserts markers around all entity mentions.

Each unique concept receives a document-local entity identifier (`E1`, `E2`, `E3`, etc.). All mentions belonging to the same concept receive the same identifier.

For example:

```text
[E1]Aspirin[\E1] is used to treat [E2]fever[\E2].
```

Run:

```bash
python preprocess_biored.py --mode document
```

Generated files:

```text
data/biored/processed/
├── train_marked.JSON
├── dev_marked.JSON
└── test_marked.JSON
```

This format is used by **Paradigm 1**, where an entire abstract is encoded in a single forward pass.

#### Mode 3: Per-concept-pair entity marking

Creates a separate sample for every possible concept pair in an abstract.

For each sample, the two concepts are marked as `E1` and `E2`, respectively. All mentions belonging to the same concept receive the corresponding marker.

For example:

```text
[E1]Aspirin[\E1] is used to treat [E2]fever[\E2].
```

Run:

```bash
python preprocess_biored.py --mode pair
```

Generated files:

```text
data/biored/processed/
├── train_per_concept_pair.JSON
├── dev_per_concept_pair.JSON
└── test_per_concept_pair.JSON
```

Each sample contains:

- `doc_id`: Identifier of the original document.
- `text`: Abstract text with entity markers.
- `relation`: Binary relation label (`1` or `0`).

This format is used by **Paradigm 2**, where every candidate concept pair is processed independently.

### 2.3. Custom Input and Output Directories

By default, the preprocessor uses:

- Input directory: `data/biored/original/`
- Output directory: `data/biored/processed/`

Both directories can be overridden through command-line arguments:

```bash
python preprocess_biored.py \
    --mode pair \
    --input-dir data/biored/original \
    --output-dir data/biored/processed
```

### 2.4. Processed Dataset Formats

The expected processed dataset depends on the selected experimental paradigm.

| File | Description |
|---|---|
| `train.JSON` | Unmarked training data |
| `dev.JSON` | Unmarked development data |
| `test.JSON` | Unmarked test data |
| `train_marked.JSON` | Document-level training data (Paradigm 1) |
| `dev_marked.JSON` | Document-level development data (Paradigm 1) |
| `test_marked.JSON` | Document-level test data (Paradigm 1) |
| `train_per_concept_pair.JSON` | Concept-pair training data (Paradigm 2) |
| `dev_per_concept_pair.JSON` | Concept-pair development data (Paradigm 2) |
| `test_per_concept_pair.JSON` | Concept-pair test data (Paradigm 2) |

### 2.5. Dataset Structure

The processed datasets use binary relation labels:

- `1`: A relation exists between the two concepts.
- `0`: No relation exists between the two concepts.

For Paradigm 1, each JSON entry represents an entire document and contains:

- `passage`: The document text, including entity markers.
- `concepts`: Biomedical concepts and their entity mentions.
- `concept_pairs`: All candidate concept pairs and their relation labels.

For Paradigm 2, each JSON entry represents a single candidate concept pair and contains:

- `doc_id`: Original document identifier.
- `text`: Document text with the two concepts explicitly marked.
- `relation`: Binary relation label.

Entity markers follow this convention:

| Marker | Description |
|---|---|
| `[E1]...[\E1]` | First concept in the candidate pair |
| `[E2]...[\E2]` | Second concept in the candidate pair |

### 2.6. Important Notes

- The original BioRED BioC JSON files must be available before preprocessing.
- Preprocessing must be performed before running experiments.
- Use `document` for Paradigm 1 and `pair` for Paradigm 2.
- The `plain` mode generates unmarked data and is not the standard input format for the two marked experimental paradigms.
- The preprocessor preserves the original document identifiers to allow concept-pair samples to be associated with their source abstracts.
- Entity offsets are adjusted when markers are inserted, ensuring that the annotated entity mentions remain aligned with the resulting text.

### Paradigm 1: Document-level processing

Paradigm 1 processes an entire abstract in a single forward pass.

Each JSON entry represents one document and contains:

- The original abstract text.
- The character offsets of biomedical concept mentions.
- The candidate concept pairs.
- The corresponding binary relation labels.

Example structure:

```json
{
  "document_1": {
    "passage": "Example biomedical abstract text.",
    "concepts": {
      "C001": {
        "entities": [
          {
            "offset": 8,
            "length": 10
          }
        ]
      },
      "C002": {
        "entities": [
          {
            "offset": 25,
            "length": 7
          }
        ]
      }
    },
    "concept_pairs": [
      {
        "entity1": "C001",
        "entity2": "C002",
        "relation": 1
      }
    ]
  }
}
```

The relation label must be binary:

- `1`: A relation exists between the two concepts.
- `0`: No relation exists between the two concepts.

Character offsets must refer to the original, unmodified passage.

### Paradigm 2: Concept-pair-level processing

Paradigm 2 processes each candidate concept pair independently.

Each JSON entry represents one concept pair. The two concepts are explicitly marked in the text using entity markers.

Example:

```json
{
  "sample_1": {
    "doc_id": "document_1",
    "text": "Example [E1]biomedical[\E1] abstract containing [E2]disease[\E2].",
    "relation": 1
  }
}
```

The markers follow this format:

- `[E1]...[\E1]`: First concept.
- `[E2]...[\E2]`: Second concept.

Each sample must contain at least one mention of both entities.

The `doc_id` field is optional. When provided, it links multiple concept-pair samples to their original abstract, allowing inference timings to be aggregated at document level.

## 3. Experimental Configurations

All experiments are configured through the `ExperimentConfig` class in `config.py`.

Three main parameters determine the experimental setup:

### Paradigm

Select how documents and concept pairs are processed:

| Value | Description |
|---|---|
| `1` | One forward pass per document, potentially containing multiple concept pairs |
| `2` | One forward pass per concept pair |

### Classification Head

Two classification architectures are available:

| Head | Description |
|---|---|
| `self_featured` | Combines manually constructed pair features and passes them through an MLP |
| `attention` | Uses a Transformer decoder with the two concepts as queries and document tokens as keys and values |

The self-featured head combines the following features:

- Sum of the two concept embeddings.
- Absolute difference between the embeddings.
- Element-wise product of the embeddings.
- Document context embedding.

The attention head uses contextual document information to refine the concept representations before classification.

### Encoder

Three pretrained biomedical language models are supported:

| Encoder | Hugging Face model | Encoding strategy |
|---|---|---|
| `pubmedbert` | Microsoft PubMedBERT | Sliding window |
| `biolinkbert` | BioLinkBERT | Sliding window |
| `bioclinical_modernbert` | BioClinical-ModernBERT | Long context |

PubMedBERT and BioLinkBERT use overlapping windows with a default window size of 512 tokens and a stride of 192 tokens.

BioClinical-ModernBERT processes the passage using a single long-context window, with a default maximum length of 8192 tokens.

The pretrained models and tokenizers are downloaded automatically from Hugging Face when an experiment is initialized.

## 4. Running Experiments

Experiments are launched through `train.py`.

Run commands from the repository root.

If the Python modules are stored in a `src/` directory, use `python src/train.py`. If they are stored directly in the repository root, use `python train.py`.

### Basic experiment

The default configuration uses:

- Paradigm 2.
- Self-featured classification head.
- BioLinkBERT encoder.
- Binary cross-entropy loss.
- Random seed 42.

Run the default experiment:

```bash
python train.py
```

### Example experiments

**Paradigm 2 with self-featured head and BioLinkBERT:**

```bash
python train.py \
    --paradigm 2 \
    --head self_featured \
    --encoder biolinkbert
```

**Paradigm 1 with attention head and PubMedBERT:**

```bash
python train.py \
    --paradigm 1 \
    --head attention \
    --encoder pubmedbert
```

**Paradigm 2 with BioClinical-ModernBERT:**

```bash
python train.py \
    --paradigm 2 \
    --head self_featured \
    --encoder bioclinical_modernbert
```

### Running multiple random seeds

To evaluate the stability of an experiment, multiple random seeds can be specified:

```bash
python train.py \
    --paradigm 2 \
    --head self_featured \
    --encoder biolinkbert \
    --seeds 42 123 456
```

Each seed produces a separate experiment directory.

After all experiments finish, the script reports the mean and standard deviation of test precision, recall, and F1-score.

## 5. Training Configuration

Several training parameters can be modified through command-line arguments.

| Argument | Default | Description |
|---|---:|---|
| `--max-epochs` | 40 | Maximum number of training epochs |
| `--patience` | 7 or 10 | Early stopping patience |
| `--encoder-lr` | 1e-5 | Learning rate for the pretrained encoder |
| `--classifier-lr` | 1e-4 | Learning rate for the classification head |
| `--grad-accum-steps` | 1 or 8 | Gradient accumulation steps |
| `--negative-drop-prob` | 0.80 | Probability of discarding negative pairs during training |
| `--loss` | `bce` | Loss function |
| `--focal-alpha` | 0.25 | Alpha parameter for focal loss |
| `--focal-gamma` | 2.0 | Gamma parameter for focal loss |

The gradient accumulation and early stopping defaults depend on the selected paradigm and classification head.

### Loss functions

Two loss functions are available:

**Binary Cross-Entropy (`bce`)**

The default loss function:

```bash
python train.py --loss bce
```

**Focal Loss (`focal`)**

Designed to address class imbalance by assigning greater importance to difficult training examples:

```bash
python train.py \
    --loss focal \
    --focal-alpha 0.75 \
    --focal-gamma 2.0
```

### Negative undersampling

Biomedical relation extraction datasets typically contain substantially more negative than positive concept pairs.

To address this imbalance, negative pairs are randomly discarded during training.

The default probability of discarding a negative pair is 0.80.

To disable negative undersampling:

```bash
python train.py --negative-drop-prob 0
```

Undersampling is performed independently for every training epoch. It is not applied during development or test evaluation.

## 6. Training and Evaluation Procedure

Each experiment follows the same procedure:

1. Set the random seed for reproducibility.
2. Load the training and development datasets.
3. Initialize the selected pretrained encoder and classification head.
4. Train the model using the configured optimization settings.
5. Evaluate the model on the development set after each epoch.
6. Search for the classification threshold that maximizes development F1-score.
7. Apply early stopping when the development F1-score stops improving.
8. Restore the model checkpoint from the best epoch.
9. Evaluate the restored model on the test set using the selected development threshold.
10. Save the experiment results and, optionally, the trained model checkpoint.

The test set is not used for threshold optimization.

### Evaluation metrics

The following metrics are reported:

- Precision
- Recall
- F1-score
- True positives (TP)
- False positives (FP)
- False negatives (FN)
- True negatives (TN)

The classification threshold is selected from a configurable range:

- Minimum: 0.20
- Maximum: 0.85
- Step size: 0.025

These values can be modified in `config.py`.

### Inference timing

The implementation also measures inference performance.

The timing statistics include:

- Total inference time.
- Average inference time per abstract.
- Average inference time per forward pass.
- Average time for the first concept pair, including encoding overhead.
- Average time for subsequent concept pairs.
- Average processing time per concept-pair position.

For Paradigm 2, timings from samples belonging to the same original abstract are aggregated using their `doc_id`.

To print the additional per-pair-position timing information for Paradigm 1:

```bash
python train.py \
    --paradigm 1 \
    --print-pair-positions
```

## 7. Output Files

All experiment outputs are stored in the configured output directory, which defaults to `runs/`.

Each experiment receives a directory name based on its configuration:

```text
runs/
└── p2_self_featured_biolinkbert_bce_seed42/
    ├── results.json
    └── best_model.pt
```

### results.json

Contains:

- Complete experiment configuration.
- Best training epoch.
- Number of epochs executed.
- Total training time.
- Development metrics.
- Test metrics.
- Inference timing statistics.

### best_model.pt

Contains the model parameters from the best development epoch.

The checkpoint is saved by default.

To disable checkpoint saving:

```bash
python train.py --no-save-checkpoint
```

The results JSON file is still generated.

## 8. Adding New Components

The code is designed to support additional encoders and classification heads.

### Adding a new encoder

1. Register the encoder in `ENCODER_SPECS` in `config.py`.
2. Specify its Hugging Face model identifier.
3. Specify whether it uses sliding-window encoding.
4. Implement a corresponding encoder class in `encoders.py` if its tokenization strategy differs from the existing implementations.
5. Add the encoder name to the supported command-line choices through the configuration registry.

All encoders must return the common `EncodedDocument` representation.

### Adding a new classification head

1. Create a new class in `heads.py`.
2. Subclass `PairHead`.
3. Implement the `forward()` method.
4. Register the new head in `HEAD_REGISTRY`.
5. Add its name to `HEADS` in `config.py`.

The classification head receives the two concept embeddings, a document context embedding, and optionally the token-level document memory.

## 9. Important Notes

- The processed BioRED JSON files must be available before running experiments.
- All character offsets in Paradigm 1 must match the original passage.
- Paradigm 2 requires correctly formatted entity markers.
- The pretrained Hugging Face models must be accessible during the first run unless their weights are already cached locally.
- Training performance and memory consumption depend on the selected encoder, paradigm, and classification head.
- Random seeds are used to improve reproducibility, although complete determinism across hardware and software environments is not guaranteed.
- The default configuration uses negative undersampling, which can be disabled or adjusted through the command line.

## 10. Quick Start

To get started:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Prepare the processed BioRED JSON files
#    Place them in data/biored/processed/

# 3. Run an experiment
python train.py \
    --paradigm 2 \
    --head self_featured \
    --encoder biolinkbert \
    --seeds 42

# 4. Inspect the results
#    Results are stored in runs/
```

The repository is now ready to run biomedical relation extraction experiments using the supported configurations.