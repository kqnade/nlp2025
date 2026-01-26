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
# 13-03 SVMで入力テキストのクラスを予測し，返答文を出力
# -------------------------------------------------------
from sklearn.svm import SVC

# 学習テキストデータ読み込み
train_data = pd.read_csv("./train_data.csv")
train_texts = train_data["text"]  # text行をリスト化
train_label = train_data["label"]  # label行のリスト化

# Bag of Words計算
vectorizer = CountVectorizer(tokenizer=my_tokenizer, token_pattern=None)
train_bow = vectorizer.fit_transform(train_texts)

model_svm = SVC(gamma="auto")  # 学習機をSVM
model_svm.fit(train_bow, train_label)  # 学習させる

reply_data = pd.read_csv("./replies.csv")
reply_ans = reply_data["answer"]  # 返答文を読み込んでリスト化

input_text = "名前を教えてよ"  # 入力文
bow_in = vectorizer.transform([input_text])  # 入力文のBoWを導出
predict_label = model_svm.predict(bow_in)[0]  # テキストの予想クラス

ans = reply_data[reply_data["label"] == predict_label]["answer"].values[0]
print(ans)  # クラスに対応する返答
