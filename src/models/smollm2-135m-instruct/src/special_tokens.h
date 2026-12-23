// Added tokens of SmolLM2 135M Instruct ("added_tokens" of its tokenizer.json, 17 of them). Hugging Face finds them in
// the text before it splits the rest into pieces, so the engine does the same.
#pragma once
#include "bpe.h"

static const bpe::Special kSpecialTokens[] = {
    {"<|endoftext|>", 0}, {"<|im_start|>", 1}, {"<|im_end|>", 2}, {"<repo_name>", 3}, {"<reponame>", 4}, {"<file_sep>", 5},
    {"<filename>", 6}, {"<gh_stars>", 7}, {"<issue_start>", 8}, {"<issue_comment>", 9}, {"<issue_closed>", 10},
    {"<jupyter_start>", 11}, {"<jupyter_text>", 12}, {"<jupyter_code>", 13}, {"<jupyter_output>", 14}, {"<jupyter_script>", 15},
    {"<empty_output>", 16},
};
