import MeCab

# -------------------------------------------------------
# 09-05 MeCabを使ったトークナイザの実現
# -------------------------------------------------------


# 入力文から"助詞", "助動詞", "記号"を除去し，
# 動詞を原型化したトークンリストを返すトークナイザ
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
# Main Code 文章をトークン化する
# -------------------------------------------------------

text = "学生は寮でおいしい昼食をゆっくり食べる"
print(my_tokenizer(text))

# ['学生', '寮', 'おいしい', '昼食', 'ゆっくり', '食べる']
