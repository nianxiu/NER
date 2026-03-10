#!/usr/bin/env python 
# -*- coding: utf-8 -*-
# @Author  : Cao Zejun
# @Time    : 2023/4/7 16:11
# @File    : predict.py
# @Software: PyCharm
# @System  : Windows
# @desc    : 预测文件
import re

import torch

from BiLSTM_CRF.data_processor import get_vocab, get_label_map
from BiLSTM_CRF.model import BiLSTM_CRF


def chunks_extract(pred):
    if not pred:
        return []

    cur_entity = None
    res = []
    st_idx, end_idx = 0, 0
    for i, pred_single in enumerate(pred):
        pred_start_B = pred_single.startswith('B')
        pred_entity = pred_single.split('-')[-1]
        if cur_entity:
            if pred_start_B or cur_entity != pred_entity:
                res.append({
                    'st_idx': st_idx,
                    'end_idx': i - 1,
                    'label': cur_entity
                })
                cur_entity = None
        if pred_start_B:
            st_idx = i
            cur_entity = pred_entity
    if cur_entity:
        res.append({
            'st_idx': st_idx,
            'end_idx': len(pred),
            'label': cur_entity,
        })
    return res


def predict_sentence(sentence):
    print(1111)
    embedding_size = 128
    hidden_dim = 768

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(device)
    # 加载训练时保存的词表
    vocab = get_vocab()[0]
    # 加载训练时保存的标签字典
    label_map, label_map_inv = get_label_map()
    model = BiLSTM_CRF(embedding_size, hidden_dim, vocab, label_map, device)
    model.load_state_dict(torch.load(r'C:\Users\yangtao\Desktop\论文\entityDisambiguation\BiLSTM_CRF\model.bin', weights_only=True))
    model.to(device)

    # text = '浙商银行企业信贷部叶老桂博士则从另一个角度对五道门槛进行了解读。叶老桂认为，对目前国内商业银行而言，'
    text = sentence
    str_text = text
    # print(str_text)
    model.eval()
    model.state = 'pred'
    with torch.no_grad():
        text = [vocab.get(t, vocab['UNK']) for t in text]  # 转换为id
        seq_len = torch.tensor(len(text), dtype=torch.long).unsqueeze(0)
        seq_len = seq_len.to(device)
        text = torch.tensor(text, dtype=torch.long).unsqueeze(0)
        text = text.to(device)
        batch_tag = model(text, seq_len)
        pred = [label_map_inv[t] for t in batch_tag]
        labels = chunks_extract(pred)
        print(pred)
        print(labels)

        keep_words = []
        seen_words = set()
        for label in labels:
            start = label['st_idx']
            end = label['end_idx'] + 1  # 加1是因为Python的切片不包括结束索引
            word = re.sub(r'\W+','', str_text[start:end])
            # keep_words.append(re.sub(r'\W+','', str_text[start:end]))
            if word and word not in seen_words:
                keep_words.append(word)
                seen_words.add(word)

        return keep_words, str_text


if __name__ == '__main__':
    print(222)
    keep_words, str_text = predict_sentence('彭小军认为，国内银行现在走的是台湾的发卡模式，先通过跑马圈地再在圈的地里面选择客户')
    print(keep_words)
    print(str_text)