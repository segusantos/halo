# Internal edits on previously explored development tasks

Each cell counts correct answers out of 32. Truncations count as errors. An invalid program falls back to the base. Compare each trained surgeon against the original in the same run.

## 16 updates

| Task | Bare patient | Fixed C1 | Original surgeon | Trained surgeon |
|---|---:|---:|---:|---:|
| rg_color_cube_rotation | 23 | 28 | 25 | 25 |
| rg_caesar_cipher | 10 | 9 | 9 | 9 |
| rl_anti_palindromic_substring_counting | 29 | 30 | 28 | 30 |
| rl_bounded_subarray_counting | 7 | 2 | 8 | 8 |
| if_json_format | 25 | 27 | 26 | 25 |
| if_number_bullet_lists | 29 | 28 | 28 | 28 |

| Arm | Correct /192 | Truncated | Wins / losses vs bare | Controls /72 | Mean reward | Failures |
|---|---:|---:|---:|---:|---:|---:|
| Base | 123 (64.1%) | 43 | 0 / 0 | 66 | +0.0000 | 0 |
| C1 | 124 (64.6%) | 45 | 17 / 16 | 67 | +0.0052 | 0 |
| Original | 124 (64.6%) | 43 | 12 / 11 | 67 | +0.0052 | 0 |
| Trained | 125 (65.1%) | 43 | 14 / 12 | 68 | +0.0104 | 0 |

## 33 updates

| Task | Bare patient | Fixed C1 | Original surgeon | Trained surgeon |
|---|---:|---:|---:|---:|
| rg_color_cube_rotation | 23 | 28 | 26 | 25 |
| rg_caesar_cipher | 10 | 10 | 10 | 10 |
| rl_anti_palindromic_substring_counting | 29 | 31 | 31 | 31 |
| rl_bounded_subarray_counting | 6 | 3 | 7 | 7 |
| if_json_format | 25 | 27 | 26 | 26 |
| if_number_bullet_lists | 29 | 27 | 28 | 30 |

| Arm | Correct /192 | Truncated | Wins / losses vs bare | Controls /72 | Mean reward | Failures |
|---|---:|---:|---:|---:|---:|---:|
| Base | 122 (63.5%) | 44 | 0 / 0 | 66 | +0.0000 | 0 |
| C1 | 126 (65.6%) | 44 | 18 / 14 | 68 | +0.0208 | 0 |
| Original | 128 (66.7%) | 45 | 16 / 10 | 67 | +0.0312 | 0 |
| Trained | 129 (67.2%) | 45 | 15 / 8 | 66 | +0.0365 | 0 |
