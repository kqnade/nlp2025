import MeCab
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
# 12-04 CountVectorizerを使って単語n-gramを抽出
# -------------------------------------------------------

documents = [
    "好物はリンゴとミカンとメロンだ",
    "リンゴもミカンもレモンより高価で人気が高い",
    "ミカンは冷凍ミカンが冷たくて美味だ",
]

vectorizer = CountVectorizer(
    tokenizer=my_tokenizer, token_pattern=None, ngram_range=(3, 3)
)
for text in documents:
    # fit_transformしてn-gramを作る
    X = vectorizer.fit_transform([text])
    ngram_lst = vectorizer.get_feature_names_out()
    print(text)
    print(ngram_lst)
    print()
