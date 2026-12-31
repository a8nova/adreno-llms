# TinyASR

Live speech to text in 73 languages on phone GPUs, with custom OpenCL kernels for Adreno, Mali, PowerVR and Xclipse. The model is [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) (Apache-2.0, 66M parameters), with the author's own 4-bit weights. It comes in 38 language packs of 35 to 43 MB.

```
scripts/fetch_weights.sh tinyasr --pack en-es-it-pt     # in the repo root
./scripts/build.sh --release && PACK=en-es-it-pt ./scripts/deploy_android.sh
PACK=en-es-it-pt ./scripts/run_android.sh clip.wav en   # 16 kHz WAV, and a language of the pack
```

## Live

`--stream` reads 16 kHz mono float32 sound from stdin. It prints `PARTIAL:` lines while somebody speaks and one corrected `FINAL:` line after each pause. Only the new sound is processed, so long sentences stay as fast as short ones. On a Galaxy S20, an English word shows up about 0.4 s after it is spoken.

## Speed

4-bit weights, beam 4, English. "Live update" is the work for each 320 ms of speech; below 320 the phone keeps up. Measured 2026-12-30.

| Phone | GPU | 10.8 s clip, ms | Times real time | Live update, ms |
|---|---|--:|--:|--:|
| Galaxy Z Fold8 | Adreno 840 | 65 | 167× | 13 |
| Galaxy Z TriFold | Adreno 830 | 70 | 155× | 13 |
| Galaxy S25 Ultra | Adreno 830 | 70 | 155× | 13 |
| Galaxy S25 | Adreno 830 | 70 | 154× | 13 |
| Galaxy S26 | Adreno 840 | 93 | 116× | 18 |
| Galaxy S24 (Snapdragon) | Adreno 750 | 99 | 109× | 20 |
| Galaxy Z Fold6 | Adreno 750 | 111 | 98× | 20 |
| Galaxy S24 (Exynos) | Xclipse 940 | 112 | 97× | 21 |
| Xiaomi 14 | Adreno 750 | 166 | 65× | 27 |
| Pixel 8 Pro | Mali-G715 | 176 | 61× | 41 |
| Pixel 11 Pro Fold | PowerVR CXTP-48-1536 | 202 | 53× | 39 |
| Xperia 1 V | Adreno 740 | 233 | 46× | 36 |
| Pixel 10 | PowerVR DXT-48-1536 | 276 | 39× | 57 |
| OnePlus 10T | Adreno 730 | 277 | 39× | 51 |
| Galaxy S22 | Adreno 730 | 290 | 37× | 59 |
| Galaxy A54 | Mali-G68 | 304 | 35× | 48 |
| Galaxy A36 | Adreno 710 | 333 | 32× | 29 |
| Nothing Phone (4a) | Adreno 810 | 335 | 32× | 27 |
| Lenovo Tab P12 | Mali-G68 | 351 | 31× | 49 |
| Galaxy A55 | Xclipse 530 | 368 | 29× | 27 |
| Galaxy S20 FE | Adreno 650 | 370 | 29× | 41 |
| Galaxy A53 | Mali-G68 | 411 | 26× | 50 |
| Galaxy A16 | Mali-G57 | 519 | 21× | 56 |
| Oppo A79 | Mali-G57 | 620 | 17× | 94 |
| Xperia 10 V | Adreno 619 | 732 | 15× | 44 |
| OnePlus Nord CE 3 Lite | Adreno 619 | 785 | 14× | 54 |
| Galaxy A06 | Mali-G52 | 840 | 13× | 59 |
| Infinix Smart 8 | Mali-G57 | 1298 | 8× | 68 |
| realme C53 | Mali-G57 | 1401 | 8× | 98 |
| Galaxy A05s | Adreno 610 | 1680 | 6× | 72 |
| Xperia 10 II | Adreno 610 | 1952 | 6× | 110 |
| Sharp Aquos sense2 | Adreno 506 | 3877 | 3× | 130 |
| Galaxy A03s | PowerVR GE8320 | 4373 | 2× | 553 |
| Galaxy A12 | PowerVR GE8320 | 4769 | 2× | 470 |

All 1326 texts on these phones are the same as the original PyTorch model's. Needs 64-bit Android.

## Packs

| Pack | Languages |
|---|---|
| `am` | Amharic |
| `ar` | Arabic (standard and 11 regional) |
| `be` | Belarusian |
| `bg-sr-hr-bs-sl-mk` | Bulgarian, Serbian, Croatian, Bosnian, Slovenian, Macedonian |
| `bn` | Bengali |
| `el` | Greek |
| `en-es-it-pt` | English, Spanish, Italian, Portuguese |
| `en-fa` | English, Persian |
| `en-km` | English, Khmer |
| `en-ru-uk` | English, Russian, Ukrainian |
| `fa` | Persian |
| `fr-de` | French, German |
| `gu-bn-pa-si-or-as` | Gujarati, Bengali, Punjabi, Sinhala, Odia, Assamese |
| `he` | Hebrew |
| `hi-mr-ur` | Hindi, Marathi, Urdu |
| `hu-fi-et` | Hungarian, Finnish, Estonian |
| `id-ms` | Indonesian, Malay |
| `ja` | Japanese |
| `ka-hy` | Georgian, Armenian |
| `kk-ky` | Kazakh, Kyrgyz |
| `ko` | Korean |
| `ku` | Kurdish (Kurmanji, Sorani) |
| `lt-lv` | Lithuanian, Latvian |
| `mn` | Mongolian |
| `my` | Burmese |
| `nl-sv-no-da-is-af` | Dutch, Swedish, Norwegian, Danish, Icelandic, Afrikaans |
| `pl-cs-sk` | Polish, Czech, Slovak |
| `ro-sq` | Romanian, Albanian |
| `ta-te-kn-ml` | Tamil, Telugu, Kannada, Malayalam |
| `tg` | Tajik |
| `th-lo` | Thai, Lao |
| `tk` | Turkmen |
| `tr-az` | Turkish, Azerbaijani |
| `tt-ba` | Tatar, Bashkir |
| `uz` | English, Uzbek |
| `vi` | Vietnamese |
| `yue` | Cantonese |
| `zh` | Chinese (Simplified, Traditional) |
