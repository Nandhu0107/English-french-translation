# English to French Translation

Fine-tunes the `Helsinki-NLP/opus-mt-en-fr` MarianMT model on the OPUS Books corpus and serves it through a Gradio web interface.

## Training Setup

| Setting | Value |
|---|---|
| Data | 20,000 training, 1,000 validation, and 1,000 test pairs |
| Epochs | 3 |
| Learning rate | 2e-5 |
| Batch size | 16 |
| Metric | SacreBLEU |

## Validation Results

| Epoch | BLEU | Loss |
|---|---|---|
| 1 | 25.83 | 1.716 |
| 2 | 26.33 | 1.674 |
| 3 | 26.38 | 1.664 |

The score of the base model before fine-tuning was not recorded, so these figures do not measure the gain from fine-tuning.

## Getting Started

```bash
git clone https://github.com/Nandhu0107/english-french-translation.git
cd english-french-translation
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS and Linux, then:

```bash
pip install -r requirements.txt
python main.py
python app.py
```

`main.py` trains the model and needs a CUDA GPU because it uses mixed precision. `app.py` then loads the result from `mt_en_fr-final/`. The trained weights (about 300 MB) are not included because they exceed the GitHub file limit.

## Author

**Nandhagopal Rajasekaran** | [GitHub](https://github.com/Nandhu0107) | [LinkedIn](https://www.linkedin.com/in/nandhagopal-r-/)
