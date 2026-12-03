`cafe.jpg` (640x480, from smolvlm-256m-instruct/fixtures/sample.jpg) -> 15x20 = 300 image tokens at full
resolution.

`expected.txt`: llama.cpp `a9d27ac` (CPU), `Ternary-Bonsai-2.5-27B-Q2_0.gguf` +
`Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf` at revision 28a7093c, greedy, 96 tokens:

    llama-mtmd-cli -m Ternary-Bonsai-2.5-27B-Q2_0.gguf --mmproj Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf \
      --image cafe.jpg -p "<__media__>Describe this image in one sentence." --jinja --temp 0 -n 96 -c 2048

Image chunk at positions 46..65 (t = 46, h/w = 46 + row/col), the 15 text tokens after it at 66..80.
