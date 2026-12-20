# Character-Level GPT on Shakespeare

A small GPT-style (decoder-only Transformer) language model written from scratch in PyTorch. It is trained at the character level on a Shakespeare text corpus and then samples new Shakespeare-like text.

## Project Structure

```
NanoGPT/
├── train.py             # Full pipeline: data loading, model, training loop, text generation
├── train.ipynb          # Notebook version for interactive experimentation
├── generated_text.txt   # Sample output from a trained model
```

## How It Works

1. **Data**: Reads a plain-text Shakespeare file and builds a character vocabulary (each unique character maps to an integer).
2. **Split**: 90% of the text is used for training, 10% for validation.
3. **Model**: A decoder-only Transformer with:
   - token and learned positional embeddings
   - causal (masked) multi-head self-attention
   - position-wise feed-forward layers (4x expansion, ReLU)
   - pre-LayerNorm residual blocks
   - dropout for regularization
4. **Training**: AdamW optimizer with cross-entropy loss. Train and validation loss are printed every `eval_interval` steps.
5. **Generation**: After training, the model generates 500 new characters by sampling from its predicted distribution, starting from a single zero token.

## Hyperparameters

Defined at the top of `train.py`:

| Parameter       | Value |
|-----------------|-------|
| `batch_size`    | 64    |
| `block_size` (context length) | 256 |
| `max_iters`     | 5000  |
| `eval_interval` | 500   |
| `eval_iters`    | 200   |
| `learning_rate` | 3e-4  |
| `n_embed`       | 384   |
| `n_head`        | 6     |
| `n_layer`       | 6     |
| `dropout`       | 0.2   |

A fixed seed (`torch.manual_seed(42)`) is used for reproducibility.

## Requirements

- Python 3.8+
- [PyTorch](https://pytorch.org/)

```bash
pip install torch
```

A CUDA-capable GPU is used automatically if available; otherwise training falls back to CPU (which works but is much slower with these settings).

## Usage

1. Get a Shakespeare text file (for example, the "tiny Shakespeare" dataset) and save it locally.
2. Update the dataset path in `train.py`. It is currently hardcoded to a Windows path:

   ```python
   with open(r"C:\Users\ali\Downloads\archive (2)\shakespeare.txt", 'r', encoding='utf-8') as f:
   ```

   Change it to the location of your file, e.g. `"shakespeare.txt"`.
3. Run training:

   ```bash
   python train.py
   ```

   You will see the device in use, dataset size, vocabulary, periodic loss reports, and finally a 500-character generated sample.

You can also open `train.ipynb` in Jupyter to run the same code step by step.

## Sample Output

The model learns the structure of a play (speaker names in caps, stage directions, line breaks, archaic vocabulary) even though much of the text is not yet coherent:

```
  STATURNINUS. I know it, I'll beseech you not in here.
    O, whas there is thus, bei
```

See `generated_text.txt` for a longer sample. Longer training, a larger model, or more data will improve quality.

## Notes

- The model class is named `BigramLanguageModel` for historical reasons, but it is a full multi-layer Transformer, not a bigram model.
- Tokenization is character-level, so the vocabulary is small (83 characters) and the model never sees unseen tokens, but sequences are long compared to subword tokenizers.
- The trained weights are not saved by `train.py`. Add `torch.save(m.state_dict(), "model.pt")` after training if you want to reuse the model.

## Acknowledgements

The architecture is replicated from Andrej Karpathy's "Let's build GPT: from scratch, in code, spelled out" and the nanoGPT project, and is based on the paper *Attention Is All You Need* (Vaswani et al., 2017).
