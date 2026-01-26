# -------------------------------------------------------
# 10-01 モジュールと関数の設定
# -------------------------------------------------------

import MeCab
import pandas as pd
import math
from tabulate import tabulate


def my_tokenizer(text):
    tagger = MeCab.Tagger("-r /etc/mecabrc -d /var/lib/mecab/dic/ipadic-utf8")
    tagger.parse("")
    text = text.lower()  # アルファベット小文字化
    node = tagger.parseToNode(text)
    result = []
    while node:
        features = node.feature.split(",")
        if features[0] != "BOS/EOS":
            if features[0] not in ["助詞", "助動詞", "記号"]:
                if features[6] != "*":
                    token = features[6]
                else:
                    token = node.surface
                result.append(token)
        node = node.next
    return result


# -------------------------------------------------------
# 10-02 全ての文章の主要トークンのBoWを算出する
# -------------------------------------------------------

documents = [
    "好物はリンゴとミカンだ",
    "リンゴもミカンもレモンより高価",
    "ミカンは冷凍ミカンが美味",
]


bow_dic = {}
all_token_lst = []
for text in documents:
    all_token_lst = my_tokenizer(text)
    for token in all_token_lst:
        bow_dic.setdefault(token, 0)
        bow_dic[token] += 1
print(bow_dic)
