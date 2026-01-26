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
# 10-04 各文章の主要トークンのBoWをCountVectorizerで算出する
# -------------------------------------------------------

documents = [
    "好物はリンゴとミカンだ",
    "リンゴもミカンもレモンより高価",
    "ミカンは冷凍ミカンが美味",
]


from sklearn.feature_extraction.text import CountVectorizer

for i, text in enumerate(documents):
    print(f"{i + 1}: {my_tokenizer(text)}")

# CountVectorizerで出現数（カウント）取得
vectorizer = CountVectorizer(tokenizer=my_tokenizer, token_pattern=None)
w_counts = vectorizer.fit_transform(documents)

# 出現数 → DataFrame に変換
feature_names = vectorizer.get_feature_names_out()
df_bow = pd.DataFrame(w_counts.toarray(), columns=feature_names)

# 結果表示
print("各文章のBoW値")
print(tabulate(df_bow, headers="keys", tablefmt="github", showindex=True))
