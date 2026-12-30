# TinyASR, fp16

Runs [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) (Apache-2.0, 66M parameters, English, Spanish, Italian and Portuguese) on phone GPUs with custom OpenCL kernels. One code path covers Adreno, Mali, PowerVR and Xclipse. The whole model runs on the GPU, from the waveform to the beam search.

- `scripts/`: converter from the float32 checkpoint to `weights/`; build, deploy and run scripts
- `kernels/linear.cl`: the matrix product; `kernels/ops.cl`: the rest
- `src/model.h`: the network and the beam search; `src/linear.h`: picks the matrix product's shape for the GPU
- `src/stream.h`: live transcription, the same protocol as whisper-tiny and moonshine-tiny

```
scripts/fetch_weights.sh tinyasr                     # in the repo root
./scripts/build.sh --release && ./scripts/deploy_android.sh
./scripts/run_android.sh clip.wav en                 # 16 kHz WAV; en, es, it or pt
```

The language must be given: without it the text is poor.

On the first start the engine times several kernel shapes, checks each against the CPU and saves the best in `tune.txt` in its cache folder (0.3 to 3 s, once; about 6 s on PowerVR GE8320).

## Results (2026-12-30)

On every phone below, all 20 test clips (10 English, 10 Spanish) give exactly the text of the original PyTorch model, and the encoder's output has cosine 0.9999999 to it.

Time for a 10.8 s English clip with beam 4: mean of 2 warm runs after a first one, fp16 weights, fp32 sums. "In the app" is with `NNOPT_GPU_YIELD=1`, which lets the phone's screen use the GPU in between.

| Phone | GPU | Time, ms | Times real time | 59 s recording, s | In the app, ms |
|---|---|--:|--:|--:|--:|
| Galaxy Z Fold8 | Adreno 840 | 94 | 114× | 0.6 | 95 |
| Galaxy Z TriFold | Adreno 830 | 101 | 107× | 0.8 | 105 |
| Galaxy S25 | Adreno 830 | 102 | 106× | 0.8 | 106 |
| Galaxy S25 Ultra | Adreno 830 | 102 | 106× | 0.8 | 105 |
| Galaxy S26 | Adreno 840 | 131 | 83× | 0.8 | 135 |
| Galaxy S24 (Exynos) | Xclipse 940 | 135 | 80× | 0.8 | 142 |
| Pixel 8 Pro | Mali-G715 | 167 | 65× | 1.0 | 226 |
| Galaxy S24 (Snapdragon) | Adreno 750 | 175 | 62× | 1.3 | 180 |
| Pixel 11 Pro Fold | PowerVR CXTP-48-1536 | 187 | 58× | 1.2 | 212 |
| Galaxy Z Fold6 | Adreno 750 | 189 | 57× | 1.3 | 197 |
| OnePlus 10T | Adreno 730 | 222 | 49× | 1.6 | 291 |
| Xiaomi 14 | Adreno 750 | 223 | 48× | 1.4 | 229 |
| Xperia 1 V | Adreno 740 | 232 | 47× | 1.4 | 252 |
| Galaxy S22 | Adreno 730 | 238 | 45× | 1.7 | 306 |
| Pixel 10 | PowerVR DXT-48-1536 | 299 | 36× | 1.6 | 262 |
| Galaxy A54 | Mali-G68 | 335 | 32× | 1.8 | 372 |
| Lenovo Tab P12 | Mali-G68 | 355 | 30× | 2.0 | 375 |
| Galaxy A55 | Xclipse 530 | 430 | 25× | 2.8 | 475 |
| Nothing Phone (4a) | Adreno 810 | 445 | 24× | 3.7 | 467 |
| Galaxy S20 FE | Adreno 650 | 447 | 24× | 2.7 | 468 |
| Galaxy A53 | Mali-G68 | 466 | 23× | 2.5 | 516 |
| Galaxy A16 | Mali-G57 | 513 | 21× | 3.4 | 563 |
| Galaxy A36 | Adreno 710 | 528 | 20× | 5.1 | 594 |
| Oppo A79 | Mali-G57 | 631 | 17× | 3.8 | 1031 |
| Galaxy A06 | Mali-G52 | 866 | 12× | 5.3 | 888 |
| OnePlus Nord CE 3 Lite | Adreno 619 | 867 | 12× | 5.4 | 947 |
| Xperia 10 V | Adreno 619 | 954 | 11× | 6.0 | 1036 |
| realme C53 | Mali-G57 (Unisoc) | 1328 | 8× | 8.1 | 1481 |
| Infinix Smart 8 | Mali-G57 (Unisoc) | 1376 | 8× | 7.9 | 1479 |
| Galaxy A05s | Adreno 610 | 2060 | 5× | 13.2 | 2148 |
| Xperia 10 II | Adreno 610 | 2279 | 5× | 16.2 | 2640 |
| Sharp Aquos sense2 | Adreno 506 | 4746 | 2× | 27.6 | 5003 |
| Galaxy A03s | PowerVR GE8320 | 5561 | 2× | 31.6 | 7522 |
| Galaxy A12 | PowerVR GE8320 | 6078 | 2× | 30.6 | 6284 |

The phones are Google Device Run's. Runs on the same phone differ by up to about 15%, on Pixel 10 and Galaxy A12 by up to 40%. Phones with 32-bit Android cannot run it.

Memory: the weights are 130 MB. The process peaks at 90 to 390 MB of CPU memory, depending on the phone.

## What made it fast

- The beam search runs on the GPU, history included, so it needs no answer from the CPU per frame.
- The output layer is cut down to the chosen language's tokens (1056 of 4128 for English, 2080 for the others). The original gives the rest a probability of 0, so the text is the same.
- The audio front end is an FFT, and the 3x3 convolutions run as matrix products.
- fp16 sums were tried and dropped: at most 10% faster on a few phones, slower on others, and one of the 20 clips came out different on Pixel 10.

Samsung's Xclipse driver starts a kernel too early if the one before it had the same buffer bound twice, once to read and once to write. `linear.cl` never does that.
