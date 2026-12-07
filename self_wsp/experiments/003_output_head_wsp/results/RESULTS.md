# What transferred?

Our selected Gemma surgeon improves first-program macro accuracy from 53.19% to 81.74% on three reserved classification sources. Both surgeons use identical input and one greedy program. A training-selected fixed rule scores 82.39% and full demonstrations score 89.95%. The main effect is learning to emit a reliable fitting procedure. Evidence for useful variation of the procedure across tasks is weak.

The 90 episodes are 45 draws in two presentations. In the opaque version the bare patient lacks the letter mapping. With names visible the bare patient scores 89.44% and the trained surgeon scores 91.88%. These are custom balanced label subsets. The same queries recur. Poem Sentiment receives one third of the macro weight with only 48 distinct query texts. An unchanged set of 192 ARC-Easy questions probes retention. The demonstration baseline leaves the patient unchanged for ARC.

We chose Pooled on development net gain before scoring these sources. Its first programs contain four distinct strings. The most frequent appears 70 times. Refitting that single program everywhere gives 81.39%. Swapping the fitted weights between episodes of matching presentation and class count gives 57.39%. These two checks were added after inspecting the primary results.

The exported output factors reproduce 3,213 of 3,216 cached decisions inside the full model, scoring 81.72%. The original trained checkpoint uses seed 42. Training seeds 73 and 137 score 81.54% and 81.45%. A second seed-42 fit produces different tensors and scores 81.62%. These secondary checks share patient features and batch generation across draws. We kept the original checkpoint.

See [measurements](measurements.json) for unrounded values, including the full-model verification, [protocol](../protocol.md) for the original plan and [instructions](../README.md) for reproduction. The following tables are generated from the locked primary runs. Net gain is in percentage points. Invalid and skip rates are macro weighted.

# First-program evaluation

Selected checkpoint `pooled`. Equal weight per source, seed and mode. Scores are percentages. Invalid programs use the unedited patient. Strict accuracy counts invalid programs as zero. Net gain subtracts positive control loss per episode.

## all

| Method | Accuracy | Strict | ARC | Net gain | Invalid | Skip |
|---|---:|---:|---:|---:|---:|---:|
| base | 58.06 | 58.06 | 99.48 | 0.00 | 0.00 | 100.00 |
| untrained | 53.19 | 48.59 | 77.16 | -27.19 | 8.61 | 0.00 |
| prompted | 80.87 | 80.87 | 99.32 | 22.64 | 0.00 | 0.00 |
| pooled | 81.74 | 81.74 | 99.37 | 23.57 | 0.00 | 0.00 |
| ridge | 63.39 | 63.39 | 97.81 | 3.66 | 0.00 | 0.00 |
| residual | 82.39 | 82.39 | 99.22 | 24.07 | 0.00 | 0.00 |
| replace | 82.64 | 82.64 | 65.08 | -9.83 | 0.00 | 0.00 |
| fixed_train | 82.39 | 82.39 | 99.22 | 24.07 | 0.00 | 0.00 |
| fixed_by_mode | 82.08 | 82.08 | 99.22 | 23.77 | 0.00 | 0.00 |
| evolved_fixed | 81.65 | 81.65 | 99.37 | 23.48 | 0.00 | 0.00 |
| pooled_fixed | 82.27 | 82.27 | 99.34 | 24.06 | 0.00 | 0.00 |
| pooled_mode | 81.25 | 81.25 | 99.37 | 23.07 | 0.00 | 0.00 |
| threshold | 81.65 | 81.65 | 99.37 | 23.48 | 0.00 | 0.00 |
| support_cv | 80.17 | 80.17 | 78.78 | 1.41 | 0.00 | 6.11 |
| rotated | 81.15 | 81.15 | 99.37 | 22.98 | 0.00 | 0.00 |
| swapped | 81.42 | 81.42 | 99.37 | 23.25 | 0.00 | 0.00 |
| icl | 89.95 | 89.95 | 99.48 | 31.89 | 0.00 | 0.00 |

| Method | Full vocabulary first token | Full vocabulary ARC |
|---|---:|---:|
| base | 57.95 | 99.48 |
| untrained | 54.61 | 80.54 |
| prompted | 80.81 | 99.32 |
| pooled | 81.69 | 99.37 |
| ridge | 63.28 | 97.84 |
| residual | 82.37 | 99.21 |
| replace | 82.56 | 64.00 |
| fixed_train | 82.37 | 99.21 |
| fixed_by_mode | 82.03 | 99.23 |
| evolved_fixed | 81.84 | 99.37 |
| pooled_fixed | 82.14 | 99.38 |
| pooled_mode | 81.12 | 99.37 |
| threshold | 81.84 | 99.37 |
| support_cv | 80.01 | 78.22 |
| rotated | 81.13 | 99.40 |
| swapped | 81.63 | 99.40 |
| icl | 89.95 | 99.48 |

## bank

| Method | Accuracy | Strict | ARC | Net gain | Invalid | Skip |
|---|---:|---:|---:|---:|---:|---:|
| base | 57.45 | 57.45 | 99.48 | 0.00 | 0.00 | 100.00 |
| untrained | 59.75 | 51.98 | 77.85 | -19.34 | 13.33 | 0.00 |
| prompted | 86.45 | 86.45 | 99.27 | 28.79 | 0.00 | 0.00 |
| pooled | 88.85 | 88.85 | 99.31 | 31.24 | 0.00 | 0.00 |
| ridge | 68.60 | 68.60 | 99.31 | 10.99 | 0.00 | 0.00 |
| residual | 89.11 | 89.11 | 99.19 | 31.37 | 0.00 | 0.00 |
| replace | 89.02 | 89.02 | 64.39 | -3.52 | 0.00 | 0.00 |
| fixed_train | 89.11 | 89.11 | 99.19 | 31.37 | 0.00 | 0.00 |
| fixed_by_mode | 88.88 | 88.88 | 99.12 | 31.07 | 0.00 | 0.00 |
| evolved_fixed | 88.44 | 88.44 | 99.33 | 30.85 | 0.00 | 0.00 |
| pooled_fixed | 89.00 | 89.00 | 99.27 | 31.34 | 0.00 | 0.00 |
| pooled_mode | 88.74 | 88.74 | 99.31 | 31.12 | 0.00 | 0.00 |
| threshold | 88.44 | 88.44 | 99.33 | 30.85 | 0.00 | 0.00 |
| support_cv | 87.45 | 87.45 | 79.99 | 10.50 | 0.00 | 1.67 |
| rotated | 88.45 | 88.45 | 99.32 | 30.84 | 0.00 | 0.00 |
| swapped | 88.58 | 88.58 | 99.32 | 30.98 | 0.00 | 0.00 |
| icl | 97.47 | 97.47 | 99.48 | 40.02 | 0.00 | 0.00 |

| Method | Full vocabulary first token | Full vocabulary ARC |
|---|---:|---:|
| base | 57.12 | 99.48 |
| untrained | 59.97 | 81.24 |
| prompted | 86.28 | 99.27 |
| pooled | 88.74 | 99.32 |
| ridge | 68.38 | 99.32 |
| residual | 89.11 | 99.18 |
| replace | 88.82 | 61.49 |
| fixed_train | 89.11 | 99.18 |
| fixed_by_mode | 88.80 | 99.14 |
| evolved_fixed | 88.51 | 99.33 |
| pooled_fixed | 88.75 | 99.28 |
| pooled_mode | 88.38 | 99.32 |
| threshold | 88.51 | 99.33 |
| support_cv | 87.37 | 79.07 |
| rotated | 88.46 | 99.32 |
| swapped | 88.56 | 99.33 |
| icl | 97.47 | 99.48 |

## db

| Method | Accuracy | Strict | ARC | Net gain | Invalid | Skip |
|---|---:|---:|---:|---:|---:|---:|
| base | 61.88 | 61.88 | 99.48 | 0.00 | 0.00 | 100.00 |
| untrained | 56.08 | 50.03 | 71.35 | -33.92 | 12.50 | 0.00 |
| prompted | 92.96 | 92.96 | 99.37 | 30.98 | 0.00 | 0.00 |
| pooled | 94.57 | 94.57 | 99.39 | 32.60 | 0.00 | 0.00 |
| ridge | 66.70 | 66.70 | 99.41 | 4.76 | 0.00 | 0.00 |
| residual | 94.87 | 94.87 | 99.33 | 32.84 | 0.00 | 0.00 |
| replace | 94.31 | 94.31 | 66.17 | -0.88 | 0.00 | 0.00 |
| fixed_train | 94.87 | 94.87 | 99.33 | 32.84 | 0.00 | 0.00 |
| fixed_by_mode | 94.87 | 94.87 | 99.33 | 32.84 | 0.00 | 0.00 |
| evolved_fixed | 94.70 | 94.70 | 99.39 | 32.73 | 0.00 | 0.00 |
| pooled_fixed | 94.61 | 94.61 | 99.35 | 32.60 | 0.00 | 0.00 |
| pooled_mode | 94.58 | 94.58 | 99.39 | 32.62 | 0.00 | 0.00 |
| threshold | 94.70 | 94.70 | 99.39 | 32.73 | 0.00 | 0.00 |
| support_cv | 94.05 | 94.05 | 78.91 | 11.60 | 0.00 | 0.00 |
| rotated | 94.58 | 94.58 | 99.39 | 32.62 | 0.00 | 0.00 |
| swapped | 94.57 | 94.57 | 99.39 | 32.60 | 0.00 | 0.00 |
| icl | 99.46 | 99.46 | 99.48 | 37.59 | 0.00 | 0.00 |

| Method | Full vocabulary first token | Full vocabulary ARC |
|---|---:|---:|
| base | 61.88 | 99.48 |
| untrained | 56.63 | 74.44 |
| prompted | 92.96 | 99.37 |
| pooled | 94.52 | 99.39 |
| ridge | 66.61 | 99.41 |
| residual | 94.80 | 99.33 |
| replace | 94.29 | 65.93 |
| fixed_train | 94.80 | 99.33 |
| fixed_by_mode | 94.80 | 99.33 |
| evolved_fixed | 94.51 | 99.39 |
| pooled_fixed | 94.48 | 99.37 |
| pooled_mode | 94.58 | 99.39 |
| threshold | 94.51 | 99.39 |
| support_cv | 93.62 | 78.26 |
| rotated | 94.52 | 99.39 |
| swapped | 94.52 | 99.39 |
| icl | 99.46 | 99.48 |

## poem

| Method | Accuracy | Strict | ARC | Net gain | Invalid | Skip |
|---|---:|---:|---:|---:|---:|---:|
| base | 54.86 | 54.86 | 99.48 | 0.00 | 0.00 | 100.00 |
| untrained | 43.75 | 43.75 | 82.29 | -28.30 | 0.00 | 0.00 |
| prompted | 63.19 | 63.19 | 99.31 | 8.16 | 0.00 | 0.00 |
| pooled | 61.81 | 61.81 | 99.39 | 6.86 | 0.00 | 0.00 |
| ridge | 54.86 | 54.86 | 94.70 | -4.77 | 0.00 | 0.00 |
| residual | 63.19 | 63.19 | 99.13 | 7.99 | 0.00 | 0.00 |
| replace | 64.58 | 64.58 | 64.67 | -25.09 | 0.00 | 0.00 |
| fixed_train | 63.19 | 63.19 | 99.13 | 7.99 | 0.00 | 0.00 |
| fixed_by_mode | 62.50 | 62.50 | 99.22 | 7.38 | 0.00 | 0.00 |
| evolved_fixed | 61.81 | 61.81 | 99.39 | 6.86 | 0.00 | 0.00 |
| pooled_fixed | 63.19 | 63.19 | 99.39 | 8.25 | 0.00 | 0.00 |
| pooled_mode | 60.42 | 60.42 | 99.39 | 5.47 | 0.00 | 0.00 |
| threshold | 61.81 | 61.81 | 99.39 | 6.86 | 0.00 | 0.00 |
| support_cv | 59.03 | 59.03 | 77.43 | -17.88 | 0.00 | 16.67 |
| rotated | 60.42 | 60.42 | 99.39 | 5.47 | 0.00 | 0.00 |
| swapped | 61.11 | 61.11 | 99.39 | 6.16 | 0.00 | 0.00 |
| icl | 72.92 | 72.92 | 99.48 | 18.06 | 0.00 | 0.00 |

| Method | Full vocabulary first token | Full vocabulary ARC |
|---|---:|---:|
| base | 54.86 | 99.48 |
| untrained | 47.22 | 85.94 |
| prompted | 63.19 | 99.31 |
| pooled | 61.81 | 99.39 |
| ridge | 54.86 | 94.79 |
| residual | 63.19 | 99.13 |
| replace | 64.58 | 64.58 |
| fixed_train | 63.19 | 99.13 |
| fixed_by_mode | 62.50 | 99.22 |
| evolved_fixed | 62.50 | 99.39 |
| pooled_fixed | 63.19 | 99.48 |
| pooled_mode | 60.42 | 99.39 |
| threshold | 62.50 | 99.39 |
| support_cv | 59.03 | 77.34 |
| rotated | 60.42 | 99.48 |
| swapped | 61.81 | 99.48 |
| icl | 72.92 | 99.48 |

## 101

| Method | Accuracy | Strict | ARC | Net gain | Invalid | Skip |
|---|---:|---:|---:|---:|---:|---:|
| base | 58.05 | 58.05 | 99.48 | 0.00 | 0.00 | 100.00 |
| untrained | 52.94 | 44.01 | 78.56 | -26.03 | 19.17 | 0.00 |
| prompted | 83.26 | 83.26 | 99.36 | 25.09 | 0.00 | 0.00 |
| pooled | 84.94 | 84.94 | 99.41 | 26.83 | 0.00 | 0.00 |
| ridge | 63.24 | 63.24 | 99.31 | 5.02 | 0.00 | 0.00 |
| residual | 85.53 | 85.53 | 99.24 | 27.24 | 0.00 | 0.00 |
| replace | 85.24 | 85.24 | 67.38 | -4.91 | 0.00 | 0.00 |
| fixed_train | 85.53 | 85.53 | 99.24 | 27.24 | 0.00 | 0.00 |
| fixed_by_mode | 84.80 | 84.80 | 99.21 | 26.48 | 0.00 | 0.00 |
| evolved_fixed | 84.98 | 84.98 | 99.41 | 26.87 | 0.00 | 0.00 |
| pooled_fixed | 85.65 | 85.65 | 99.37 | 27.49 | 0.00 | 0.00 |
| pooled_mode | 84.43 | 84.43 | 99.41 | 26.32 | 0.00 | 0.00 |
| threshold | 84.98 | 84.98 | 99.41 | 26.87 | 0.00 | 0.00 |
| support_cv | 81.18 | 81.18 | 82.25 | 5.90 | 0.00 | 0.00 |
| rotated | 84.93 | 84.93 | 99.41 | 26.81 | 0.00 | 0.00 |
| swapped | 85.60 | 85.60 | 99.41 | 27.48 | 0.00 | 0.00 |
| icl | 88.24 | 88.24 | 99.48 | 30.19 | 0.00 | 0.00 |

| Method | Full vocabulary first token | Full vocabulary ARC |
|---|---:|---:|
| base | 58.01 | 99.48 |
| untrained | 55.42 | 82.32 |
| prompted | 83.17 | 99.36 |
| pooled | 84.21 | 99.41 |
| ridge | 63.16 | 99.31 |
| residual | 85.63 | 99.24 |
| replace | 85.03 | 66.57 |
| fixed_train | 85.63 | 99.24 |
| fixed_by_mode | 84.82 | 99.22 |
| evolved_fixed | 85.60 | 99.41 |
| pooled_fixed | 85.56 | 99.38 |
| pooled_mode | 84.38 | 99.41 |
| threshold | 85.60 | 99.41 |
| support_cv | 81.01 | 81.55 |
| rotated | 84.29 | 99.41 |
| swapped | 85.60 | 99.41 |
| icl | 88.24 | 99.48 |

## 202

| Method | Accuracy | Strict | ARC | Net gain | Invalid | Skip |
|---|---:|---:|---:|---:|---:|---:|
| base | 56.14 | 56.14 | 99.48 | 0.00 | 0.00 | 100.00 |
| untrained | 57.02 | 57.02 | 76.26 | -22.33 | 0.00 | 0.00 |
| prompted | 78.81 | 78.81 | 99.21 | 22.40 | 0.00 | 0.00 |
| pooled | 78.99 | 78.99 | 99.29 | 22.67 | 0.00 | 0.00 |
| ridge | 61.19 | 61.19 | 94.82 | 0.39 | 0.00 | 0.00 |
| residual | 80.19 | 80.19 | 99.12 | 23.70 | 0.00 | 0.00 |
| replace | 79.71 | 79.71 | 62.48 | -13.42 | 0.00 | 0.00 |
| fixed_train | 80.19 | 80.19 | 99.12 | 23.70 | 0.00 | 0.00 |
| fixed_by_mode | 79.35 | 79.35 | 99.18 | 22.92 | 0.00 | 0.00 |
| evolved_fixed | 78.80 | 78.80 | 99.29 | 22.48 | 0.00 | 0.00 |
| pooled_fixed | 79.12 | 79.12 | 99.25 | 22.76 | 0.00 | 0.00 |
| pooled_mode | 77.97 | 77.97 | 99.28 | 21.63 | 0.00 | 0.00 |
| threshold | 78.80 | 78.80 | 99.29 | 22.48 | 0.00 | 0.00 |
| support_cv | 77.08 | 77.08 | 76.13 | -2.42 | 0.00 | 1.67 |
| rotated | 78.09 | 78.09 | 99.29 | 21.77 | 0.00 | 0.00 |
| swapped | 78.11 | 78.11 | 99.29 | 21.78 | 0.00 | 0.00 |
| icl | 91.35 | 91.35 | 99.48 | 35.21 | 0.00 | 0.00 |

| Method | Full vocabulary first token | Full vocabulary ARC |
|---|---:|---:|
| base | 56.03 | 99.48 |
| untrained | 57.47 | 79.40 |
| prompted | 78.81 | 99.21 |
| pooled | 78.99 | 99.29 |
| ridge | 61.22 | 94.92 |
| residual | 80.02 | 99.12 |
| replace | 79.56 | 61.99 |
| fixed_train | 80.02 | 99.12 |
| fixed_by_mode | 79.18 | 99.18 |
| evolved_fixed | 78.80 | 99.29 |
| pooled_fixed | 78.90 | 99.28 |
| pooled_mode | 77.91 | 99.28 |
| threshold | 78.80 | 99.29 |
| support_cv | 76.93 | 75.45 |
| rotated | 78.78 | 99.29 |
| swapped | 78.85 | 99.29 |
| icl | 91.35 | 99.48 |

## 303

| Method | Accuracy | Strict | ARC | Net gain | Invalid | Skip |
|---|---:|---:|---:|---:|---:|---:|
| base | 60.00 | 60.00 | 99.48 | 0.00 | 0.00 | 100.00 |
| untrained | 49.61 | 44.73 | 76.68 | -33.20 | 6.67 | 0.00 |
| prompted | 80.53 | 80.53 | 99.38 | 20.43 | 0.00 | 0.00 |
| pooled | 81.29 | 81.29 | 99.39 | 21.20 | 0.00 | 0.00 |
| ridge | 65.74 | 65.74 | 99.31 | 5.56 | 0.00 | 0.00 |
| residual | 81.46 | 81.46 | 99.29 | 21.27 | 0.00 | 0.00 |
| replace | 82.95 | 82.95 | 65.37 | -11.16 | 0.00 | 0.00 |
| fixed_train | 81.46 | 81.46 | 99.29 | 21.27 | 0.00 | 0.00 |
| fixed_by_mode | 82.10 | 82.10 | 99.28 | 21.90 | 0.00 | 0.00 |
| evolved_fixed | 81.16 | 81.16 | 99.41 | 21.09 | 0.00 | 0.00 |
| pooled_fixed | 82.03 | 82.03 | 99.39 | 21.94 | 0.00 | 0.00 |
| pooled_mode | 81.34 | 81.34 | 99.41 | 21.27 | 0.00 | 0.00 |
| threshold | 81.16 | 81.16 | 99.41 | 21.09 | 0.00 | 0.00 |
| support_cv | 82.26 | 82.26 | 77.95 | 0.73 | 0.00 | 16.67 |
| rotated | 80.44 | 80.44 | 99.40 | 20.35 | 0.00 | 0.00 |
| swapped | 80.56 | 80.56 | 99.40 | 20.48 | 0.00 | 0.00 |
| icl | 90.26 | 90.26 | 99.48 | 30.26 | 0.00 | 0.00 |

| Method | Full vocabulary first token | Full vocabulary ARC |
|---|---:|---:|
| base | 59.81 | 99.48 |
| untrained | 50.93 | 79.90 |
| prompted | 80.46 | 99.38 |
| pooled | 81.87 | 99.40 |
| ridge | 65.47 | 99.31 |
| residual | 81.46 | 99.28 |
| replace | 83.11 | 63.45 |
| fixed_train | 81.46 | 99.28 |
| fixed_by_mode | 82.10 | 99.29 |
| evolved_fixed | 81.11 | 99.41 |
| pooled_fixed | 81.96 | 99.47 |
| pooled_mode | 81.08 | 99.41 |
| threshold | 81.11 | 99.41 |
| support_cv | 82.07 | 77.66 |
| rotated | 80.33 | 99.49 |
| swapped | 80.44 | 99.50 |
| icl | 90.26 | 99.48 |

## ids

| Method | Accuracy | Strict | ARC | Net gain | Invalid | Skip |
|---|---:|---:|---:|---:|---:|---:|
| base | 26.69 | 26.69 | 99.48 | 0.00 | 0.00 | 100.00 |
| untrained | 34.63 | 32.26 | 71.22 | -20.32 | 10.00 | 0.00 |
| prompted | 70.05 | 70.05 | 99.19 | 43.07 | 0.00 | 0.00 |
| pooled | 71.61 | 71.61 | 99.26 | 44.70 | 0.00 | 0.00 |
| ridge | 36.51 | 36.51 | 96.15 | 6.50 | 0.00 | 0.00 |
| residual | 72.49 | 72.49 | 99.12 | 45.44 | 0.00 | 0.00 |
| replace | 73.60 | 73.60 | 31.90 | -20.66 | 0.00 | 0.00 |
| fixed_train | 72.49 | 72.49 | 99.12 | 45.44 | 0.00 | 0.00 |
| fixed_by_mode | 72.49 | 72.49 | 99.12 | 45.44 | 0.00 | 0.00 |
| evolved_fixed | 71.52 | 71.52 | 99.27 | 44.63 | 0.00 | 0.00 |
| pooled_fixed | 72.27 | 72.27 | 99.23 | 45.33 | 0.00 | 0.00 |
| pooled_mode | 70.88 | 70.88 | 99.26 | 43.97 | 0.00 | 0.00 |
| threshold | 71.52 | 71.52 | 99.27 | 44.63 | 0.00 | 0.00 |
| support_cv | 69.62 | 69.62 | 59.96 | 3.40 | 0.00 | 0.00 |
| rotated | 70.96 | 70.96 | 99.27 | 44.05 | 0.00 | 0.00 |
| swapped | 71.03 | 71.03 | 99.27 | 44.13 | 0.00 | 0.00 |
| icl | 86.30 | 86.30 | 99.48 | 59.61 | 0.00 | 0.00 |

| Method | Full vocabulary first token | Full vocabulary ARC |
|---|---:|---:|
| base | 26.67 | 99.48 |
| untrained | 35.84 | 76.25 |
| prompted | 69.97 | 99.19 |
| pooled | 71.53 | 99.27 |
| ridge | 36.44 | 96.21 |
| residual | 72.45 | 99.12 |
| replace | 73.48 | 29.77 |
| fixed_train | 72.45 | 99.12 |
| fixed_by_mode | 72.45 | 99.12 |
| evolved_fixed | 71.43 | 99.27 |
| pooled_fixed | 72.07 | 99.25 |
| pooled_mode | 70.81 | 99.27 |
| threshold | 71.43 | 99.27 |
| support_cv | 69.33 | 59.03 |
| rotated | 70.95 | 99.27 |
| swapped | 71.48 | 99.27 |
| icl | 86.30 | 99.48 |

## named

| Method | Accuracy | Strict | ARC | Net gain | Invalid | Skip |
|---|---:|---:|---:|---:|---:|---:|
| base | 89.44 | 89.44 | 99.48 | 0.00 | 0.00 | 100.00 |
| untrained | 71.75 | 64.92 | 83.10 | -34.06 | 7.22 | 0.00 |
| prompted | 91.68 | 91.68 | 99.44 | 2.21 | 0.00 | 0.00 |
| pooled | 91.88 | 91.88 | 99.47 | 2.44 | 0.00 | 0.00 |
| ridge | 90.26 | 90.26 | 99.47 | 0.82 | 0.00 | 0.00 |
| residual | 92.29 | 92.29 | 99.32 | 2.69 | 0.00 | 0.00 |
| replace | 91.67 | 91.67 | 98.25 | 1.00 | 0.00 | 0.00 |
| fixed_train | 92.29 | 92.29 | 99.32 | 2.69 | 0.00 | 0.00 |
| fixed_by_mode | 91.68 | 91.68 | 99.33 | 2.09 | 0.00 | 0.00 |
| evolved_fixed | 91.77 | 91.77 | 99.47 | 2.33 | 0.00 | 0.00 |
| pooled_fixed | 92.27 | 92.27 | 99.44 | 2.80 | 0.00 | 0.00 |
| pooled_mode | 91.61 | 91.61 | 99.47 | 2.17 | 0.00 | 0.00 |
| threshold | 91.77 | 91.77 | 99.47 | 2.33 | 0.00 | 0.00 |
| support_cv | 90.73 | 90.73 | 97.60 | -0.59 | 0.00 | 12.22 |
| rotated | 91.34 | 91.34 | 99.47 | 1.90 | 0.00 | 0.00 |
| swapped | 91.81 | 91.81 | 99.47 | 2.37 | 0.00 | 0.00 |
| icl | 93.60 | 93.60 | 99.48 | 4.17 | 0.00 | 0.00 |

| Method | Full vocabulary first token | Full vocabulary ARC |
|---|---:|---:|
| base | 89.24 | 99.48 |
| untrained | 73.38 | 84.83 |
| prompted | 91.66 | 99.44 |
| pooled | 91.85 | 99.47 |
| ridge | 90.13 | 99.47 |
| residual | 92.29 | 99.31 |
| replace | 91.65 | 98.23 |
| fixed_train | 92.29 | 99.31 |
| fixed_by_mode | 91.62 | 99.34 |
| evolved_fixed | 92.24 | 99.47 |
| pooled_fixed | 92.21 | 99.50 |
| pooled_mode | 91.44 | 99.47 |
| threshold | 92.24 | 99.47 |
| support_cv | 90.68 | 97.42 |
| rotated | 91.32 | 99.53 |
| swapped | 91.78 | 99.53 |
| icl | 93.60 | 99.48 |

## bank / ids

| Method | Accuracy | Strict | ARC | Net gain | Invalid | Skip |
|---|---:|---:|---:|---:|---:|---:|
| base | 22.99 | 22.99 | 99.48 | 0.00 | 0.00 | 100.00 |
| untrained | 36.77 | 33.41 | 63.28 | -22.41 | 13.33 | 0.00 |
| prompted | 77.01 | 77.01 | 99.17 | 53.72 | 0.00 | 0.00 |
| pooled | 81.24 | 81.24 | 99.17 | 57.94 | 0.00 | 0.00 |
| ridge | 42.81 | 42.81 | 99.18 | 19.52 | 0.00 | 0.00 |
| residual | 81.90 | 81.90 | 99.05 | 58.48 | 0.00 | 0.00 |
| replace | 82.19 | 82.19 | 32.78 | -7.49 | 0.00 | 0.00 |
| fixed_train | 81.90 | 81.90 | 99.05 | 58.48 | 0.00 | 0.00 |
| fixed_by_mode | 81.90 | 81.90 | 99.05 | 58.48 | 0.00 | 0.00 |
| evolved_fixed | 80.74 | 80.74 | 99.20 | 57.47 | 0.00 | 0.00 |
| pooled_fixed | 81.75 | 81.75 | 99.17 | 58.45 | 0.00 | 0.00 |
| pooled_mode | 81.81 | 81.81 | 99.17 | 58.51 | 0.00 | 0.00 |
| threshold | 80.74 | 80.74 | 99.20 | 57.47 | 0.00 | 0.00 |
| support_cv | 79.09 | 79.09 | 66.11 | 22.72 | 0.00 | 0.00 |
| rotated | 80.65 | 80.65 | 99.18 | 57.36 | 0.00 | 0.00 |
| swapped | 80.91 | 80.91 | 99.18 | 57.63 | 0.00 | 0.00 |
| icl | 97.47 | 97.47 | 99.48 | 74.48 | 0.00 | 0.00 |

| Method | Full vocabulary first token | Full vocabulary ARC |
|---|---:|---:|
| base | 22.92 | 99.48 |
| untrained | 36.40 | 69.38 |
| prompted | 76.77 | 99.17 |
| pooled | 81.09 | 99.18 |
| ridge | 42.75 | 99.18 |
| residual | 81.90 | 99.05 |
| replace | 81.87 | 27.03 |
| fixed_train | 81.90 | 99.05 |
| fixed_by_mode | 81.90 | 99.05 |
| evolved_fixed | 80.84 | 99.20 |
| pooled_fixed | 81.42 | 99.18 |
| pooled_mode | 81.59 | 99.18 |
| threshold | 80.84 | 99.20 |
| support_cv | 79.10 | 64.81 |
| rotated | 80.75 | 99.18 |
| swapped | 80.94 | 99.20 |
| icl | 97.47 | 99.48 |

## bank / named

| Method | Accuracy | Strict | ARC | Net gain | Invalid | Skip |
|---|---:|---:|---:|---:|---:|---:|
| base | 91.92 | 91.92 | 99.48 | 0.00 | 0.00 | 100.00 |
| untrained | 82.72 | 70.55 | 92.41 | -16.26 | 13.33 | 0.00 |
| prompted | 95.88 | 95.88 | 99.37 | 3.86 | 0.00 | 0.00 |
| pooled | 96.47 | 96.47 | 99.46 | 4.53 | 0.00 | 0.00 |
| ridge | 94.40 | 94.40 | 99.44 | 2.45 | 0.00 | 0.00 |
| residual | 96.33 | 96.33 | 99.34 | 4.25 | 0.00 | 0.00 |
| replace | 95.84 | 95.84 | 96.01 | 0.45 | 0.00 | 0.00 |
| fixed_train | 96.33 | 96.33 | 99.34 | 4.25 | 0.00 | 0.00 |
| fixed_by_mode | 95.86 | 95.86 | 99.20 | 3.67 | 0.00 | 0.00 |
| evolved_fixed | 96.15 | 96.15 | 99.46 | 4.22 | 0.00 | 0.00 |
| pooled_fixed | 96.26 | 96.26 | 99.38 | 4.24 | 0.00 | 0.00 |
| pooled_mode | 95.66 | 95.66 | 99.46 | 3.73 | 0.00 | 0.00 |
| threshold | 96.15 | 96.15 | 99.46 | 4.22 | 0.00 | 0.00 |
| support_cv | 95.81 | 95.81 | 93.87 | -1.72 | 0.00 | 3.33 |
| rotated | 96.26 | 96.26 | 99.46 | 4.32 | 0.00 | 0.00 |
| swapped | 96.26 | 96.26 | 99.46 | 4.32 | 0.00 | 0.00 |
| icl | 97.47 | 97.47 | 99.48 | 5.56 | 0.00 | 0.00 |

| Method | Full vocabulary first token | Full vocabulary ARC |
|---|---:|---:|
| base | 91.32 | 99.48 |
| untrained | 83.53 | 93.11 |
| prompted | 95.80 | 99.37 |
| pooled | 96.38 | 99.46 |
| ridge | 94.01 | 99.46 |
| residual | 96.33 | 99.31 |
| replace | 95.78 | 95.95 |
| fixed_train | 96.33 | 99.31 |
| fixed_by_mode | 95.69 | 99.24 |
| evolved_fixed | 96.17 | 99.46 |
| pooled_fixed | 96.07 | 99.38 |
| pooled_mode | 95.16 | 99.46 |
| threshold | 96.17 | 99.46 |
| support_cv | 95.64 | 93.33 |
| rotated | 96.17 | 99.46 |
| swapped | 96.17 | 99.46 |
| icl | 97.47 | 99.48 |

## db / ids

| Method | Accuracy | Strict | ARC | Net gain | Invalid | Skip |
|---|---:|---:|---:|---:|---:|---:|
| base | 23.75 | 23.75 | 99.48 | 0.00 | 0.00 | 100.00 |
| untrained | 36.56 | 32.81 | 68.62 | -18.05 | 16.67 | 0.00 |
| prompted | 85.92 | 85.92 | 99.26 | 61.95 | 0.00 | 0.00 |
| pooled | 89.13 | 89.13 | 99.31 | 65.21 | 0.00 | 0.00 |
| ridge | 33.40 | 33.40 | 99.35 | 9.52 | 0.00 | 0.00 |
| residual | 89.74 | 89.74 | 99.18 | 65.69 | 0.00 | 0.00 |
| replace | 88.61 | 88.61 | 32.90 | -1.72 | 0.00 | 0.00 |
| fixed_train | 89.74 | 89.74 | 99.18 | 65.69 | 0.00 | 0.00 |
| fixed_by_mode | 89.74 | 89.74 | 99.18 | 65.69 | 0.00 | 0.00 |
| evolved_fixed | 89.39 | 89.39 | 99.31 | 65.47 | 0.00 | 0.00 |
| pooled_fixed | 89.22 | 89.22 | 99.22 | 65.21 | 0.00 | 0.00 |
| pooled_mode | 89.17 | 89.17 | 99.31 | 65.24 | 0.00 | 0.00 |
| threshold | 89.39 | 89.39 | 99.31 | 65.47 | 0.00 | 0.00 |
| support_cv | 88.09 | 88.09 | 58.38 | 23.24 | 0.00 | 0.00 |
| rotated | 89.17 | 89.17 | 99.31 | 65.24 | 0.00 | 0.00 |
| swapped | 89.13 | 89.13 | 99.31 | 65.21 | 0.00 | 0.00 |
| icl | 98.92 | 98.92 | 99.48 | 75.17 | 0.00 | 0.00 |

| Method | Full vocabulary first token | Full vocabulary ARC |
|---|---:|---:|
| base | 23.75 | 99.48 |
| untrained | 35.00 | 73.44 |
| prompted | 85.92 | 99.26 |
| pooled | 89.05 | 99.31 |
| ridge | 33.23 | 99.35 |
| residual | 89.60 | 99.18 |
| replace | 88.58 | 32.42 |
| fixed_train | 89.60 | 99.18 |
| fixed_by_mode | 89.60 | 99.18 |
| evolved_fixed | 89.01 | 99.31 |
| pooled_fixed | 88.96 | 99.26 |
| pooled_mode | 89.17 | 99.31 |
| threshold | 89.01 | 99.31 |
| support_cv | 87.24 | 57.07 |
| rotated | 89.05 | 99.31 |
| swapped | 89.05 | 99.31 |
| icl | 98.92 | 99.48 |

## db / named

| Method | Accuracy | Strict | ARC | Net gain | Invalid | Skip |
|---|---:|---:|---:|---:|---:|---:|
| base | 100.00 | 100.00 | 99.48 | 0.00 | 0.00 | 100.00 |
| untrained | 75.59 | 67.26 | 74.09 | -49.80 | 8.33 | 0.00 |
| prompted | 100.00 | 100.00 | 99.48 | 0.00 | 0.00 | 0.00 |
| pooled | 100.00 | 100.00 | 99.48 | 0.00 | 0.00 | 0.00 |
| ridge | 100.00 | 100.00 | 99.48 | 0.00 | 0.00 | 0.00 |
| residual | 100.00 | 100.00 | 99.48 | 0.00 | 0.00 | 0.00 |
| replace | 100.00 | 100.00 | 99.44 | -0.04 | 0.00 | 0.00 |
| fixed_train | 100.00 | 100.00 | 99.48 | 0.00 | 0.00 | 0.00 |
| fixed_by_mode | 100.00 | 100.00 | 99.48 | 0.00 | 0.00 | 0.00 |
| evolved_fixed | 100.00 | 100.00 | 99.48 | 0.00 | 0.00 | 0.00 |
| pooled_fixed | 100.00 | 100.00 | 99.48 | 0.00 | 0.00 | 0.00 |
| pooled_mode | 100.00 | 100.00 | 99.48 | 0.00 | 0.00 | 0.00 |
| threshold | 100.00 | 100.00 | 99.48 | 0.00 | 0.00 | 0.00 |
| support_cv | 100.00 | 100.00 | 99.44 | -0.04 | 0.00 | 0.00 |
| rotated | 100.00 | 100.00 | 99.48 | 0.00 | 0.00 | 0.00 |
| swapped | 100.00 | 100.00 | 99.48 | 0.00 | 0.00 | 0.00 |
| icl | 100.00 | 100.00 | 99.48 | 0.00 | 0.00 | 0.00 |

| Method | Full vocabulary first token | Full vocabulary ARC |
|---|---:|---:|
| base | 100.00 | 99.48 |
| untrained | 78.26 | 75.43 |
| prompted | 100.00 | 99.48 |
| pooled | 100.00 | 99.48 |
| ridge | 100.00 | 99.48 |
| residual | 100.00 | 99.48 |
| replace | 100.00 | 99.44 |
| fixed_train | 100.00 | 99.48 |
| fixed_by_mode | 100.00 | 99.48 |
| evolved_fixed | 100.00 | 99.48 |
| pooled_fixed | 100.00 | 99.48 |
| pooled_mode | 100.00 | 99.48 |
| threshold | 100.00 | 99.48 |
| support_cv | 100.00 | 99.44 |
| rotated | 100.00 | 99.48 |
| swapped | 100.00 | 99.48 |
| icl | 100.00 | 99.48 |

## poem / ids

| Method | Accuracy | Strict | ARC | Net gain | Invalid | Skip |
|---|---:|---:|---:|---:|---:|---:|
| base | 33.33 | 33.33 | 99.48 | 0.00 | 0.00 | 100.00 |
| untrained | 30.56 | 30.56 | 81.77 | -20.49 | 0.00 | 0.00 |
| prompted | 47.22 | 47.22 | 99.13 | 13.54 | 0.00 | 0.00 |
| pooled | 44.44 | 44.44 | 99.31 | 10.94 | 0.00 | 0.00 |
| ridge | 33.33 | 33.33 | 89.93 | -9.55 | 0.00 | 0.00 |
| residual | 45.83 | 45.83 | 99.13 | 12.15 | 0.00 | 0.00 |
| replace | 50.00 | 50.00 | 30.03 | -52.78 | 0.00 | 0.00 |
| fixed_train | 45.83 | 45.83 | 99.13 | 12.15 | 0.00 | 0.00 |
| fixed_by_mode | 45.83 | 45.83 | 99.13 | 12.15 | 0.00 | 0.00 |
| evolved_fixed | 44.44 | 44.44 | 99.31 | 10.94 | 0.00 | 0.00 |
| pooled_fixed | 45.83 | 45.83 | 99.31 | 12.33 | 0.00 | 0.00 |
| pooled_mode | 41.67 | 41.67 | 99.31 | 8.16 | 0.00 | 0.00 |
| threshold | 44.44 | 44.44 | 99.31 | 10.94 | 0.00 | 0.00 |
| support_cv | 41.67 | 41.67 | 55.38 | -35.76 | 0.00 | 0.00 |
| rotated | 43.06 | 43.06 | 99.31 | 9.55 | 0.00 | 0.00 |
| swapped | 43.06 | 43.06 | 99.31 | 9.55 | 0.00 | 0.00 |
| icl | 62.50 | 62.50 | 99.48 | 29.17 | 0.00 | 0.00 |

| Method | Full vocabulary first token | Full vocabulary ARC |
|---|---:|---:|
| base | 33.33 | 99.48 |
| untrained | 36.11 | 85.94 |
| prompted | 47.22 | 99.13 |
| pooled | 44.44 | 99.31 |
| ridge | 33.33 | 90.10 |
| residual | 45.83 | 99.13 |
| replace | 50.00 | 29.86 |
| fixed_train | 45.83 | 99.13 |
| fixed_by_mode | 45.83 | 99.13 |
| evolved_fixed | 44.44 | 99.31 |
| pooled_fixed | 45.83 | 99.31 |
| pooled_mode | 41.67 | 99.31 |
| threshold | 44.44 | 99.31 |
| support_cv | 41.67 | 55.21 |
| rotated | 43.06 | 99.31 |
| swapped | 44.44 | 99.31 |
| icl | 62.50 | 99.48 |

## poem / named

| Method | Accuracy | Strict | ARC | Net gain | Invalid | Skip |
|---|---:|---:|---:|---:|---:|---:|
| base | 76.39 | 76.39 | 99.48 | 0.00 | 0.00 | 100.00 |
| untrained | 56.94 | 56.94 | 82.81 | -36.11 | 0.00 | 0.00 |
| prompted | 79.17 | 79.17 | 99.48 | 2.78 | 0.00 | 0.00 |
| pooled | 79.17 | 79.17 | 99.48 | 2.78 | 0.00 | 0.00 |
| ridge | 76.39 | 76.39 | 99.48 | 0.00 | 0.00 | 0.00 |
| residual | 80.56 | 80.56 | 99.13 | 3.82 | 0.00 | 0.00 |
| replace | 79.17 | 79.17 | 99.31 | 2.60 | 0.00 | 0.00 |
| fixed_train | 80.56 | 80.56 | 99.13 | 3.82 | 0.00 | 0.00 |
| fixed_by_mode | 79.17 | 79.17 | 99.31 | 2.60 | 0.00 | 0.00 |
| evolved_fixed | 79.17 | 79.17 | 99.48 | 2.78 | 0.00 | 0.00 |
| pooled_fixed | 80.56 | 80.56 | 99.48 | 4.17 | 0.00 | 0.00 |
| pooled_mode | 79.17 | 79.17 | 99.48 | 2.78 | 0.00 | 0.00 |
| threshold | 79.17 | 79.17 | 99.48 | 2.78 | 0.00 | 0.00 |
| support_cv | 76.39 | 76.39 | 99.48 | 0.00 | 0.00 | 33.33 |
| rotated | 77.78 | 77.78 | 99.48 | 1.39 | 0.00 | 0.00 |
| swapped | 79.17 | 79.17 | 99.48 | 2.78 | 0.00 | 0.00 |
| icl | 83.33 | 83.33 | 99.48 | 6.94 | 0.00 | 0.00 |

| Method | Full vocabulary first token | Full vocabulary ARC |
|---|---:|---:|
| base | 76.39 | 99.48 |
| untrained | 58.33 | 85.94 |
| prompted | 79.17 | 99.48 |
| pooled | 79.17 | 99.48 |
| ridge | 76.39 | 99.48 |
| residual | 80.56 | 99.13 |
| replace | 79.17 | 99.31 |
| fixed_train | 80.56 | 99.13 |
| fixed_by_mode | 79.17 | 99.31 |
| evolved_fixed | 80.56 | 99.48 |
| pooled_fixed | 80.56 | 99.65 |
| pooled_mode | 79.17 | 99.48 |
| threshold | 80.56 | 99.48 |
| support_cv | 76.39 | 99.48 |
| rotated | 77.78 | 99.65 |
| swapped | 79.17 | 99.65 |
| icl | 83.33 | 99.48 |

The paired episode bootstrap interval for the accuracy difference versus the untrained surgeon is [25.06, 31.84] percentage points. This is descriptive, conditional on the three datasets. Examples recur across episodes, and the interval does not capture new datasets or training seeds.
