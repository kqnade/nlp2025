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
# 11-02 各文章の主要トークンのTFを算出する
# -------------------------------------------------------

documents = [
    "好物はリンゴとミカンだ",
    "リンゴもミカンもレモンより高価",
    "ミカンは冷凍ミカンが美味",
]

for i, text in enumerate(documents):
    print(f"{i + 1}: {my_tokenizer(text)}")

# CountVectorizerで出現数（カウント）取得
vectorizer = CountVectorizer(tokenizer=my_tokenizer, token_pattern=None)
w_counts = vectorizer.fit_transform(documents)
# 出現数 → DataFrame に変換
feature_names = vectorizer.get_feature_names_out()
df_bow = pd.DataFrame(w_counts.toarray(), columns=feature_names)
# 文内の単語総数で割って TF を計算
df_tf = df_bow.div(df_bow.sum(axis=1), axis=0)

# TFの結果表示
print("各文章のトークンのTF値")
print(tabulate(df_tf, headers="keys", tablefmt="github", showindex=True))
print("")

# -------------------------------------------------------
# 11-03 全ての主要トークンのIDFを算出する
# -------------------------------------------------------

# IDF値を格納するデータフレームdf_idfを作成
# カラム名だけ指定して空のDataFrameを作成
df_idf = pd.DataFrame(columns=feature_names)
idf_dic = dict.fromkeys(feature_names, 0)
for text in documents:
    for token in set(my_tokenizer(text)):  # トークンの重複を除去
        idf_dic[token] += 1
N = len(documents)

for token in feature_names:
    idf_dic[token] = math.log((1 + N) / (1 + idf_dic[token])) + 1
df_idf.loc[len(df_idf)] = idf_dic
# IDFの結果表示
print("各トークンのIDF値")
print(tabulate(df_idf, headers="keys", tablefmt="github", showindex=True))
print("")

# -------------------------------------------------------
# 11-04 各文章の主要トークンのTF-IDFを算出する
# -------------------------------------------------------

# TFIDF値を格納するデータフレームdf_tfidfを作成
# IDFの行（index=0）をSeriesに変換
idf_series = df_idf.loc[0]
# TFとIDFの要素ごとの掛け算
df_tfidf = df_tf.multiply(idf_series, axis=1)

# TF-IDFの結果表示
print("各文章のトークンのTFIDF値")
print(tabulate(df_tfidf, headers="keys", tablefmt="github", showindex=True))
print("")
