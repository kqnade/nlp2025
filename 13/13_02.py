# -------------------------------------------------------
# 13-01 モジュールと関数の設定
# -------------------------------------------------------

import MeCab
import pandas as pd
from tabulate import tabulate
from sklearn.feature_extraction.text import CountVectorizer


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
# 13-02 学習テキストデータ(train_data.csv)のBoWを算出
# -------------------------------------------------------

# 学習テキストデータ読み込み
train_data = pd.read_csv("./train_data.csv")
train_texts = train_data["text"]  # text行をリスト化

# Bag of Words計算
vectorizer = CountVectorizer(tokenizer=my_tokenizer, token_pattern=None)
train_bow = vectorizer.fit_transform(train_texts)
# ボキャブラリの表示
print(vectorizer.vocabulary_)
# BoWの表示
print(train_bow.toarray())
# トークン数の表示
print("Number of Terms:", len(train_bow.toarray()[0]))
# 学習テキスト数の表示
print("Number of Sentences:", len(train_bow.toarray()))
