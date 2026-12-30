# LFM3-1.7B, Q4_0

Runs Liquid AI's `LFM3-1.7B-QAD-Q4_0.gguf` (LFM Open License v1.0) on phone GPUs with int8 dot-product OpenCL kernels.

- `scripts/`: converter from the GGUF to `model.q4.bin` and `model.q4.idx`; build, deploy and run scripts
- `tokenizer.txt` is not made here: it comes with the weights (`scripts/fetch_weights.sh lfm3-1-7b` in the repo root)
- `kernels/q4.cl`: Q4_0 and int8 matrix products; `kernels/ops.cl`: the rest, and token sampling
- `src/app_mode.h`: the app's chat protocol (`<prompt> <max tokens> --chat`, `"" --chat --serve`)

On the first start the engine times several kernel shapes and saves the best in `tune.txt` in its cache folder (under 1 s on Snapdragon, 3 to 13 s on Mali, once).

## Results (2026-12-29)

Greedy top-1 agreement with llama.cpp on the CPU over 582 tokens in 6 texts: 577 on Mali, 572 on Adreno. Every miss is a near-tie (margin 0.22 or less).

Speeds as in the app, with `NNOPT_GPU_YIELD=1`, for a 190-token reply:

| Phone | Writing, tok/s |
|---|---|
| Galaxy S26, Android 16 | 47 |
| Galaxy S25 Ultra, Android 15 | 47 |
| Xiaomi 14, Android 15 | 39 |
| Galaxy S24, Android 14 | 37 |
| Motorola Razr+ 2024, Android 14 | 37 |
| Galaxy S24 Ultra, Android 14 | 36 |
| Galaxy S23 Ultra, Android 14 | 29 |
| Pixel 8 Pro, Android 15 | 21 |
| Galaxy S22 and S22 Ultra | 13 |
| Nothing Phone (4a), Android 16 | 11 |
| Galaxy Tab S7 (Adreno 650) | 11 |
| Galaxy S21 (Adreno 660) | 6 to 9 |
| Galaxy A36 (Adreno 710) | 7 |
| Galaxy A52s, OnePlus Nord CE 3 Lite (Adreno 6xx) | 6, 4 |

Without yield: Galaxy A54 9.7, Galaxy A16 5G 9.4. Xperia 10 II (Adreno 610): the work-group size is refused and the engine exits.

Memory in the process peaks at 1.3 to 1.5 GB on Mali and older Adreno.

Adreno uses its own weight order, `[block][row]` with one lane per row (`row_q4`, `row_i8` in `q4.cl`), made while loading. With the file's order the Galaxy S24 Ultra wrote 3.5 tok/s. `LFM3_ROWS=0` or `1` forces the choice.

With thinking off the model still sometimes writes a draft and `</think>` before the reply, mostly on follow-up questions. The app shows that draft as reasoning.
