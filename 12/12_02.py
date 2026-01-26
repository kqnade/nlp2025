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
# 文字n-gramを作る関数
# -------------------------------------------------------


def generate_char_ngrams(text, n):
    ngram_lst = []
    for i in range(len(text) - n + 1):
        ngram = text[i : i + n]
        ngram_lst.append(ngram)
    return ngram_lst


# -------------------------------------------------------
# 12-02 1つの文章の文字n-gramを導出
# -------------------------------------------------------

text = "好物はリンゴとミカンとメロンだ"
ngram_lst = generate_char_ngrams(text, 3)
print(text)
print(ngram_lst)
