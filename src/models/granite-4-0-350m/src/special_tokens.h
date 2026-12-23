// Added tokens of Granite 4.0 350M ("added_tokens" of its tokenizer.json, 96 of them). Hugging Face finds them in
// the text before it splits the rest into pieces, so the engine does the same.
#pragma once
#include "bpe.h"

static const bpe::Special kSpecialTokens[] = {
    {"<|pad|>", 100256}, {"<|end_of_text|>", 100257}, {"<|fim_prefix|>", 100258}, {"<|fim_middle|>", 100259},
    {"<|fim_suffix|>", 100260}, {"<|fim_pad|>", 100261}, {"<|filename|>", 100262}, {"<|reponame|>", 100263},
    {"<|start_of_role|>", 100264}, {"<|end_of_role|>", 100265}, {"<|unused_1|>", 100266}, {"<|start_of_plugin|>", 100267},
    {"<|end_of_plugin|>", 100268}, {"<|unk|>", 100269}, {"<tool_call>", 100270}, {"</tool_call>", 100271},
    {"<tool_response>", 100272}, {"</tool_response>", 100273}, {"<think>", 100274}, {"</think>", 100275}, {"<think_on>", 100276},
    {"<think_off>", 100277}, {"<schema>", 100278}, {"</schema>", 100279}, {"<tools>", 100280}, {"</tools>", 100281},
    {"<documents>", 100282}, {"</documents>", 100283}, {"<|unused_15|>", 100284}, {"<|unused_16|>", 100285},
    {"<|unused_17|>", 100286}, {"<|unused_18|>", 100287}, {"<|unused_19|>", 100288}, {"<|unused_20|>", 100289},
    {"<|unused_21|>", 100290}, {"<|unused_22|>", 100291}, {"<|unused_23|>", 100292}, {"<|unused_24|>", 100293},
    {"<|unused_25|>", 100294}, {"<|unused_26|>", 100295}, {"<|unused_27|>", 100296}, {"<|unused_28|>", 100297},
    {"<|unused_29|>", 100298}, {"<|unused_30|>", 100299}, {"<|unused_31|>", 100300}, {"<|unused_32|>", 100301},
    {"<|unused_33|>", 100302}, {"<|unused_34|>", 100303}, {"<|unused_35|>", 100304}, {"<|unused_36|>", 100305},
    {"<|unused_37|>", 100306}, {"<|unused_38|>", 100307}, {"<|unused_39|>", 100308}, {"<|unused_40|>", 100309},
    {"<|unused_41|>", 100310}, {"<|unused_42|>", 100311}, {"<|unused_43|>", 100312}, {"<|unused_44|>", 100313},
    {"<|unused_45|>", 100314}, {"<|unused_46|>", 100315}, {"<|unused_47|>", 100316}, {"<|unused_48|>", 100317},
    {"<|unused_49|>", 100318}, {"<|unused_50|>", 100319}, {"<|unused_51|>", 100320}, {"<|unused_52|>", 100321},
    {"<|unused_53|>", 100322}, {"<|unused_54|>", 100323}, {"<|unused_55|>", 100324}, {"<|unused_56|>", 100325},
    {"<|unused_57|>", 100326}, {"<|unused_58|>", 100327}, {"<|unused_59|>", 100328}, {"<|unused_60|>", 100329},
    {"<|unused_61|>", 100330}, {"<|unused_62|>", 100331}, {"<|unused_63|>", 100332}, {"<|unused_64|>", 100333},
    {"<|unused_65|>", 100334}, {"<|unused_66|>", 100335}, {"<|unused_67|>", 100336}, {"<|unused_68|>", 100337},
    {"<|unused_69|>", 100338}, {"<|unused_70|>", 100339}, {"<|unused_71|>", 100340}, {"<|unused_72|>", 100341},
    {"<|unused_73|>", 100342}, {"<|unused_74|>", 100343}, {"<|unused_75|>", 100344}, {"<|unused_76|>", 100345},
    {"<|unused_77|>", 100346}, {"<|unused_78|>", 100347}, {"<|unused_79|>", 100348}, {"<|unused_80|>", 100349},
    {"<|unused_81|>", 100350}, {"<|unused_82|>", 100351},
};
