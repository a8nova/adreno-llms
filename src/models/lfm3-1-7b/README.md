# LFM3-1.7B, Q4_0

Runs Liquid AI's `LFM3-1.7B-QAD-Q4_0.gguf` (LFM Open License v1.0) on phone GPUs with int8 dot-product OpenCL kernels.

- `scripts/`: converter from the GGUF to `model.q4.bin`, `model.q4.idx` and `tokenizer.txt`, and the build script
- `kernels/q4.cl`: Q4_0 and int8 matrix products; `kernels/ops.cl`: the rest, and token sampling
- `src/app_mode.h`: the app's chat protocol (`<prompt> <max tokens> --chat`, `"" --chat --serve`)

On the first start the engine times several kernel shapes and saves the best in `tune.txt` in its cache folder (3 to 13 s, once).

## Results (2026-12-29)

Greedy top-1 agreement with llama.cpp on the CPU: 505 of 512 tokens; the 7 others are near-ties (margin 0.17 or less).

| Phone | Writing, tok/s | Reading, tok/s |
|---|---|---|
| Pixel 8 Pro, Android 15 | 23.5 | 68 |
| Pixel 8 Pro, Android 14 | 21.6 | 64 |
| Pixel 9 Pro Fold, Android 16 | 23.7 | 57 |
| Galaxy A54, Android 16 | 9.7 | 34 |
| Galaxy A16 5G, Android 16 | 9.4 | 22 |
| Galaxy S24 Ultra, Android 14 | 3.5 | not tuned |

Peak memory is 1.3 to 1.5 GB. Speeds are without `NNOPT_GPU_YIELD`; with it (as in the app) they are a little lower.

Snapdragon is slow and not yet solved. Reading the weights as textures (`LFM3_IMG=1`) was no faster on the Adreno 750, and its driver has no `cl_qcom_dot_product8`.
