# Final test results

Each checkpoint below was evaluated once on the held-out test session of user 89335547 (`2021-06-02-1622682789-keystrokes-dca-study@1-0efbe614-9ae6-4131-9192-4398359b4f5f`), with `train=False ++evaluate_test=true`, greedy CTC decoding and the whole session fed at once (batch size 1, no windowing). Validation CER was recomputed in the same run as a check that each checkpoint loads correctly; it matches the recorded value for every model (within 0.03 pp).

LSTM/GRU models were evaluated on CPU (`trainer.accelerator=cpu`): on GPU, cuDNN rejects the full-session sequence with `CUDNN_STATUS_NOT_SUPPORTED`. Software: torch 2.11.0+cu130, pytorch-lightning 1.8.6. Date: 2026-12-03.

## Approach (a): architectures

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

CER, IER, DER and SER are percentages (character, insertion, deletion and substitution error rates).

## Approach (c): channel ablation

Test CER, with recomputed val CER in parentheses. Each checkpoint was tested with its own channel setting (`+channels=keep_channels` for 100%, `+channels=keep_channels_75/50/25` otherwise), so the test set sees the same electrodes as training. Checkpoints: `models/<model dir>/<model>_channels_<N>.pkt`.

| Channels kept (per wrist) | TDS | TDS + BiGRU | TDS + Transformer |
|---|---|---|---|
| 100% (16) | **54.01** (52.84) | **18.00** (16.11) | **20.03** (17.30) |
| 75% (12) | **35.98** (36.29) | **15.58** (15.53) | **20.29** (17.81) |
| 50% (8) | **33.17** (33.47) | **19.75** (18.52) | **19.75** (18.08) |
| 25% (4) | **60.60** (58.84) | **22.48** (20.93) | **25.50** (21.69) |

## Approach (d): training-data efficiency

Test CER, with recomputed val CER in parentheses. Validation and test sessions are the same for every subset (`user=single_user` for 100%, `user=single_user_75/50/25/12` otherwise). Checkpoints: `models/<model dir>/<model>_training_session_<N>.pkt`.

| Training data | TDS | TDS + BiGRU | TDS + Transformer |
|---|---|---|---|
| 100% | **46.01** (47.19) | **20.36** (18.68) | **21.09** (18.99) |
| 75% | **65.40** (67.99) | **19.28** (19.87) | **21.79** (21.29) |
| 50% | **88.18** (87.82) | **21.83** (21.73) | **25.52** (24.59) |
| 25% | **100.00** (100.00) | **28.40** (31.83) | **30.99** (34.65) |
| 12.5% | **99.37** (95.55) | **78.63** (79.04) | **84.98** (86.18) |

## (c)/(d) error breakdown

| Model | Setting | Checkpoint | Val CER | Test CER | Test IER | Test DER | Test SER |
|---|---|---|---|---|---|---|---|
| TDS | (c) 100% channels | `models/tds-base/tds_conv_ctc/tds_conv_ctc_channels_100.pkt` | 52.84 | 54.01 | 0.30 | 44.85 | 8.86 |
| TDS | (c) 75% channels | `models/tds-base/tds_conv_ctc/tds_conv_ctc_channels_75.pkt` | 36.29 | 35.98 | 1.25 | 16.77 | 17.96 |
| TDS | (c) 50% channels | `models/tds-base/tds_conv_ctc/tds_conv_ctc_channels_50.pkt` | 33.47 | 33.17 | 2.23 | 12.10 | 18.85 |
| TDS | (c) 25% channels | `models/tds-base/tds_conv_ctc/tds_conv_ctc_channels_25.pkt` | 58.84 | 60.60 | 0.17 | 49.71 | 10.72 |
| TDS | (d) 100% data | `models/tds-base/tds_conv_ctc/tds_conv_ctc_training_session_100.pkt` | 47.19 | 46.01 | 0.54 | 33.11 | 12.36 |
| TDS | (d) 75% data | `models/tds-base/tds_conv_ctc/tds_conv_ctc_training_session_75.pkt` | 67.99 | 65.40 | 0.09 | 57.34 | 7.97 |
| TDS | (d) 50% data | `models/tds-base/tds_conv_ctc/tds_conv_ctc_training_session_50.pkt` | 87.82 | 88.18 | 0.00 | 87.94 | 0.24 |
| TDS | (d) 25% data | `models/tds-base/tds_conv_ctc/tds_conv_ctc_training_session_25.pkt` | 100.00 | 100.00 | 0.00 | 100.00 | 0.00 |
| TDS | (d) 12.5% data | `models/tds-base/tds_conv_ctc/tds_conv_ctc_training_session_12p5.pkt` | 95.55 | 99.37 | 0.00 | 99.37 | 0.00 |
| TDS + BiGRU | (c) 100% channels | `models/bigru/tds_bigru_ctc/tds_bigru_ctc_channels_100.pkt` | 16.11 | 18.00 | 1.86 | 2.38 | 13.77 |
| TDS + BiGRU | (c) 75% channels | `models/bigru/tds_bigru_ctc/tds_bigru_ctc_channels_75.pkt` | 15.53 | 15.58 | 1.53 | 2.72 | 11.32 |
| TDS + BiGRU | (c) 50% channels | `models/bigru/tds_bigru_ctc/tds_bigru_ctc_channels_50.pkt` | 18.52 | 19.75 | 1.88 | 3.67 | 14.20 |
| TDS + BiGRU | (c) 25% channels | `models/bigru/tds_bigru_ctc/tds_bigru_ctc_channels_25.pkt` | 20.93 | 22.48 | 2.59 | 3.37 | 16.51 |
| TDS + BiGRU | (d) 100% data | `models/bigru/tds_bigru_ctc/tds_bigru_ctc_training_session_100.pkt` | 18.68 | 20.36 | 2.64 | 2.57 | 15.15 |
| TDS + BiGRU | (d) 75% data | `models/bigru/tds_bigru_ctc/tds_bigru_ctc_training_session_75.pkt` | 19.87 | 19.28 | 2.64 | 2.68 | 13.96 |
| TDS + BiGRU | (d) 50% data | `models/bigru/tds_bigru_ctc/tds_bigru_ctc_training_session_50.pkt` | 21.73 | 21.83 | 3.11 | 3.00 | 15.71 |
| TDS + BiGRU | (d) 25% data | `models/bigru/tds_bigru_ctc/tds_bigru_ctc_training_session_25.pkt` | 31.83 | 28.40 | 2.83 | 6.38 | 19.19 |
| TDS + BiGRU | (d) 12.5% data | `models/bigru/tds_bigru_ctc/tds_bigru_ctc_training_session_12p5.pkt` | 79.04 | 78.63 | 0.00 | 76.12 | 2.51 |
| TDS + Transformer | (c) 100% channels | `models/transformer/tds_transformer_ctc/tds_transformer_ctc_channels_100.pkt` | 17.30 | 20.03 | 1.71 | 4.78 | 13.55 |
| TDS + Transformer | (c) 75% channels | `models/transformer/tds_transformer_ctc/tds_transformer_ctc_channels_75.pkt` | 17.81 | 20.29 | 1.92 | 4.28 | 14.09 |
| TDS + Transformer | (c) 50% channels | `models/transformer/tds_transformer_ctc/tds_transformer_ctc_channels_50.pkt` | 18.08 | 19.75 | 2.10 | 3.72 | 13.94 |
| TDS + Transformer | (c) 25% channels | `models/transformer/tds_transformer_ctc/tds_transformer_ctc_channels_25.pkt` | 21.69 | 25.50 | 2.29 | 4.54 | 18.67 |
| TDS + Transformer | (d) 100% data | `models/transformer/tds_transformer_ctc/tds_transformer_ctc_training_session_100.pkt` | 18.99 | 21.09 | 2.14 | 3.48 | 15.47 |
| TDS + Transformer | (d) 75% data | `models/transformer/tds_transformer_ctc/tds_transformer_ctc_training_session_75.pkt` | 21.29 | 21.79 | 2.18 | 4.21 | 15.39 |
| TDS + Transformer | (d) 50% data | `models/transformer/tds_transformer_ctc/tds_transformer_ctc_training_session_50.pkt` | 24.59 | 25.52 | 2.72 | 5.21 | 17.59 |
| TDS + Transformer | (d) 25% data | `models/transformer/tds_transformer_ctc/tds_transformer_ctc_training_session_25.pkt` | 34.65 | 30.99 | 2.81 | 8.80 | 19.39 |
| TDS + Transformer | (d) 12.5% data | `models/transformer/tds_transformer_ctc/tds_transformer_ctc_training_session_12p5.pkt` | 86.18 | 84.98 | 0.00 | 84.42 | 0.56 |

Recomputed val CER matches the val CER recorded in each checkpoint within 0.03 pp for all 27. TDS and TDS + Transformer ran on GPU; TDS + BiGRU on CPU (`trainer.accelerator=cpu`) for the cuDNN reason above.
