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
# 10-03 各文章の主要トークンのBoWを算出する
# -------------------------------------------------------

documents = [
    "好物はリンゴとミカンだ",
    "リンゴもミカンもレモンより高価",
    "ミカンは冷凍ミカンが美味",
]

# トークンのセットを作成
text_lst = []
all_token_lst = []
for text in documents:
    text_lst.append(my_tokenizer(text))
    all_token_lst += my_tokenizer(text)
# セットにして重複を除去
all_token_set = set(all_token_lst)

# Bow値を格納するデータフレームdf_bowを作成
# カラム名だけ指定して空のDataFrameを作成
df_bow = pd.DataFrame(columns=list(all_token_set))

for text in text_lst:
    bow_dic = dict.fromkeys(all_token_set, 0)
    for token in text:
        bow_dic.setdefault(token, 0)
        bow_dic[token] += 1
    df_bow.loc[len(df_bow)] = bow_dic
# BoWの表示
print()
print("各文章のBow値")
print(tabulate(df_bow, headers="keys", tablefmt="github", showindex=True))
