# Mini GPT – Next Word Predictor

A small, CPU-compatible, decoder-only Transformer built from scratch with Python and PyTorch. It learns next-token patterns from `data/training.txt`, then generates text from a starting sentence. This is an educational project, not a production chatbot.

The model is initialized with random weights and trained on the project corpus. It uses no pretrained model, Hugging Face pretrained pipeline, OpenAI API, or external LLM service.

## Project overview

The project turns a text file into a word vocabulary, creates shifted next-token examples, trains a small Transformer, saves a checkpoint, and provides both a command-line generator and a Streamlit interface.

### Project files

| File or folder | Purpose |
| --- | --- |
| `data/training.txt` | Original sample corpus. Replace this with your own text before training. |
| `model/` | Stores generated model checkpoints. `model/mini_gpt.pt` is created by training. |
| `tokenizer.py` | Cleans text, tokenizes words and punctuation, builds a vocabulary, and encodes/decodes IDs. |
| `dataset.py` | Creates overlapping input/target sequences and PyTorch training batches. |
| `model.py` | Implements the Mini GPT configuration, causal attention, decoder blocks, and next-token prediction. |
| `train.py` | Trains from scratch with AdamW and cross-entropy, reports loss, and saves a checkpoint. |
| `generate.py` | Loads a checkpoint and generates text from a prompt with temperature sampling. |
| `device_utils.py` | Shares CPU/CUDA device selection between training and generation. |
| `app.py` | Streamlit interface for prompt-based generation. |
| `requirements.txt` | Python dependencies: PyTorch, NumPy, Matplotlib, and Streamlit. |
| `tests/test_tokenizer.py` | Tests text cleanup, vocabulary, encoding, decoding, and unknown/empty text. |
| `tests/test_dataset.py` | Tests shifted targets, batch shapes, and the sample corpus. |
| `tests/test_model.py` | Tests causal masking, output dimensions, and probability values. |
| `tests/test_train.py` | Tests decreasing loss and checkpoint creation/reloading. |
| `tests/test_generate.py` | Tests checkpoint loading, word generation, punctuation, and prompt errors. |

## How next-token prediction works

### 1. Text becomes token IDs

`tokenizer.py` lowercases text and normalizes whitespace. It treats punctuation as separate tokens, builds a deterministic vocabulary from the training corpus, and reserves IDs for `<unk>` (unknown words) and `<eos>` (end of sequence). Unknown words in a prompt map to `<unk>`.

### 2. Inputs and targets are shifted

For example, if the token IDs are `[5, 7, 9, 10, 13]` and the context length is 3, the dataset creates:

| Input | Target |
| --- | --- |
| `[5, 7, 9]` | `[7, 9, 10]` |
| `[7, 9, 10]` | `[9, 10, 13]` |

At each position, the target is the *next* token—not the input token itself. The model's logit at a position is trained against the corresponding shifted target.

### 3. The decoder-only Transformer

The model uses these default dimensions:

- Embedding size: 64
- Attention heads: 4 (16 dimensions per head)
- Transformer decoder blocks: 2
- Maximum context length: 32 tokens
- Dropout: 0.1

Each input token gets a learned token embedding and a learned position embedding. In each decoder block:

1. Linear projections create query, key, and value vectors.
2. Scaled dot-product self-attention compares tokens. A lower-triangular causal mask prevents a position from attending to future tokens.
3. Attention output passes through a residual connection and layer normalization.
4. A per-position feed-forward network expands 64 dimensions to 256, applies GELU, and projects back to 64.
5. A second residual connection and layer normalization complete the block.

The final linear layer returns logits with shape `[batch, time, vocabulary]`. Training passes raw logits to cross-entropy; generation applies softmax to the final position to get next-token probabilities.

## Technologies

- Python
- PyTorch for tensor operations, neural-network layers, training, and checkpointing
- NumPy and Matplotlib are included as requested dependencies for data work and visualization; the current model uses PyTorch directly
- Streamlit for the interactive UI
- Visual Studio Code for development

The verified workspace used Python 3.13.2, PyTorch 2.15.0+cpu, NumPy 2.5.5, Matplotlib 3.11.2, and Streamlit 1.68.0. CUDA was unavailable in that environment, so CPU operation was verified.

## Installation

Open a terminal in the `Mini-GPT` folder and create a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Verify the packages and device availability:

```powershell
python -c "import torch, numpy, matplotlib, streamlit; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

The code works on CPU. The training and generation commands use `--device auto` by default, which selects CUDA when available and otherwise uses CPU. Use `--device cuda` to request CUDA explicitly; this reports an error if CUDA is unavailable.

## Train the model

1. Put your training text in `data/training.txt`. The included corpus is a small original example.
2. From the project folder, run:

   ```powershell
   python train.py --epochs 100 --batch-size 16 --learning-rate 0.001 --context-length 32 --device auto
   ```

3. Training prints an average cross-entropy loss after every epoch and saves `model/mini_gpt.pt`.

Optional arguments include `--data-path`, `--checkpoint-path`, `--seed`, and `--device`. Run `python train.py --help` to see the command options.

### Understanding loss

Cross-entropy measures how much probability the model assigns to the correct next token. A lower value generally means better predictions on the training examples. Loss may fluctuate between epochs; a consistent downward trend is evidence that training is working. A small corpus can be memorized, so low training loss does not guarantee useful or varied text.

On the included sample corpus, a 20-epoch CPU run with batch size 32 reduced loss from `3.9280` to `1.3702`. Your results can differ with the corpus, seed, and settings.

The checkpoint contains model weights, optimizer state, configuration, vocabulary, epoch, and loss. It can be loaded by the generation script without any pretrained weights.

## Generate text from the command line

Pass a prompt, number of words, and temperature:

```powershell
python generate.py --prompt "the baker" --num-words 12 --temperature 0.8
```

Or run `python generate.py` and enter a starting sentence when prompted. Generation samples one vocabulary token at a time, uses up to the configured context length, and stops at `<eos>` or the requested number of word tokens. Punctuation tokens may appear in the output but are not counted as words.

Temperature must be greater than zero. Lower values make sampling more predictable; higher values increase variety. Empty prompts are rejected, and unknown prompt words are encoded as `<unk>`.

Example from a sample run (sampling is stochastic, so your output will vary):

```text
Input:  the baker
Output: the baker places a loaf at the baker sees the child walks
```

The output is intentionally a small-model example, not polished prose.

## Run the Streamlit app

After training, start the UI from the project folder:

```powershell
streamlit run app.py
```

The app includes the **Mini GPT – Next Word Predictor** title, a starting-sentence field, a generated-word count slider, a temperature slider, a Generate button, and an output area. It displays a clear warning for an empty prompt and explains when a checkpoint needs to be trained.

## Tests and validation

Run the test suite from the project folder:

```powershell
python -m unittest discover -s tests -v
```

The 19 tests cover tokenizer encode/decode behavior, special and unknown tokens, empty input, shifted next-token labels, batch dimensions, causal attention, model output shape and probabilities, decreasing training loss, checkpoint reload, and text generation edge cases. The project was also run end to end on CPU, including a CLI generation and a browser check of the Streamlit app.

## Limitations

- The included corpus is deliberately tiny, so generated text can be repetitive, grammatically rough, or end early.
- Word-level vocabulary cannot represent unseen words beyond `<unk>`.
- The context length is fixed at 32 tokens; longer prompts are truncated to their most recent context window during generation.
- The project reports training loss but does not yet include a validation split or a robust measure of generalization.
- The model is educational and is not suitable for factual, safety-critical, or production use.

## Possible improvements

- Train on a larger, carefully prepared corpus and add a validation set.
- Add loss-curve visualization with Matplotlib and compare training/validation loss.
- Add a subword tokenizer to reduce unknown words.
- Experiment with learning-rate schedules, more context, and model size.
- Add checkpoint resume and additional evaluation metrics.
