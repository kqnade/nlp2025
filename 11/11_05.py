# -------------------------------------------------------
# 11-01 モジュールと関数の設定
# -------------------------------------------------------

import MeCab
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from tabulate import tabulate
import math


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
# 11-05 各文章の主要トークンのTF-IDFをTfidfVectorizer()を使って算出する
# -------------------------------------------------------

from sklearn.feature_extraction.text import TfidfVectorizer

documents = [
    "好物はリンゴとミカンだ",
    "リンゴもミカンもレモンより高価",
    "ミカンは冷凍ミカンが美味",
]

vectorizer = TfidfVectorizer(tokenizer=my_tokenizer, token_pattern=None)
tfidf_matrix = vectorizer.fit_transform(documents)

# 出現数 → DataFrame に変換
feature_names = vectorizer.get_feature_names_out()
df_tfidf = pd.DataFrame(tfidf_matrix.toarray(), columns=feature_names)

# 結果表示
print("各文章のトークンのTFIDF値 (TfidfVectorizer)")
print(tabulate(df_tfidf, headers="keys", tablefmt="github", showindex=True))
