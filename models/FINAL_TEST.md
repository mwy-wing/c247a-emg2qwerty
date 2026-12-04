# Final test results

Each checkpoint below was evaluated once on the held-out test session of user 89335547 (`2021-06-02-1622682789-keystrokes-dca-study@1-0efbe614-9ae6-4131-9192-4398359b4f5f`), with `train=False ++evaluate_test=true`, greedy CTC decoding and the whole session fed at once (batch size 1, no windowing). Validation CER was recomputed in the same run as a check that each checkpoint loads correctly; it matches the recorded value for every model (within 0.03 pp).

LSTM/GRU models were evaluated on CPU (`trainer.accelerator=cpu`): on GPU, cuDNN rejects the full-session sequence with `CUDNN_STATUS_NOT_SUPPORTED`. Software: torch 2.11.0+cu130, pytorch-lightning 1.8.6. Date: 2026-12-03.

| Model | Checkpoint | Val CER | Test CER | Test IER | Test DER | Test SER | Device |
|---|---|---|---|---|---|---|---|
| TDS + BiGRU, 25 epochs | `models/bigru/tds_bigru_ctc/best.ckpt` | 17.99 | **18.78** | 2.23 | 2.62 | 13.94 | CPU |
| TDS + Transformer, 25 epochs | `models/transformer/tds_transformer_ctc/best.ckpt` | 19.25 | **19.52** | 1.99 | 3.20 | 14.33 | GPU |
| TDS + BiLSTM, 25 epochs | `models/cnn+rnn/tds-bilstm-25-epochs.ckpt` | 19.61 | **20.60** | 2.59 | 2.31 | 15.69 | CPU |
| TDS baseline, 40 epochs | `models/tds-base/tds-40-epochs.ckpt` | 22.80 | **23.82** | 2.31 | 5.32 | 16.19 | GPU |
| BiLSTM, no context, hidden 512 | `models/bilstm/bilstm_no_context_h512/best.ckpt` | 26.85 | **27.53** | 3.18 | 6.61 | 17.74 | CPU |
| TDS baseline, 30 epochs | `models/tds-base/tds-30-epochs.ckpt` | 29.38 | **29.54** | 2.42 | 8.75 | 18.37 | GPU |
| BiLSTM, no context | `models/bilstm/bilstm_no_context/best.ckpt` | 30.44 | **29.72** | 3.57 | 7.33 | 18.82 | CPU |
| BiLSTM (bilstm_ctc) | `models/bilstm/bilstm_ctc/best.ckpt` | 30.95 | **29.87** | 3.54 | 7.37 | 18.95 | CPU |
| BiGRU (no TDS) | `models/bigru/bigru_ctc/best.ckpt` | 28.80 | **33.54** | 2.44 | 13.36 | 17.74 | CPU |
| TDS baseline, 25 epochs | `models/tds-base/tds-25-epochs.ckpt` | 35.02 | **34.04** | 2.25 | 12.75 | 19.04 | GPU |

CER, IER, DER and SER are percentages (character, insertion, deletion and substitution error rates). The ablation checkpoints (`*.pkt`, approaches (b)-(d)) were not evaluated here.
