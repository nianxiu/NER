#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
实体消歧系统（数据库写入版）
在 test6.py 的基础上，将每一步计算结果写入 MySQL 数据库
"""

import re
import json
import os
import torch
import jieba
import OpenHowNet
import networkx as nx
import numpy as np
import pymysql
from transformers import BertTokenizer, BertModel

# 第二分词方法：HanLP（若加载失败则回退到 jieba HMM=False）
try:
    import hanlp
    _HANLP_TOK = hanlp.load(hanlp.pretrained.tok.COARSE_ELECTRA_SMALL_ZH)
    _HAS_HANLP = True
except Exception:
    _HANLP_TOK = None
    _HAS_HANLP = False

# 停用词与标点
_STOPWORDS = set()
_PUNCT = set('，。！？、；：""''（）【】《》…—·')
def _load_stopwords():
    global _STOPWORDS
    if _STOPWORDS:
        return
    path = os.path.join(os.path.dirname(__file__), 'Data', 'stopwords.txt')
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            _STOPWORDS = set(line.strip() for line in f if line.strip())
from BiLSTM_CRF.model import BiLSTM_CRF
from BiLSTM_CRF.data_processor import get_vocab, get_label_map

# ============================================================s
# 数据库配置（与 app.py 保持一致）
# ============================================================
DB_CONFIG = {
    'host': '127.0.0.1',
    'port': 3306,
    'user': 'root',
    'password': '0000',           # ← 修改为你的密码
    'database': 'entitydisambiguation',
    'charset': 'utf8mb4',
    'cursorclass': pymysql.cursors.DictCursor
}


def get_db():
    return pymysql.connect(**DB_CONFIG)


# ============================================================
# 主系统类
# ============================================================

class EntityDisambiguationSystem:
    """实体识别与消歧集成系统（含数据库写入）"""

    def __init__(self, model_path, vocab_path, label_map_path,
                 bert_model_path='bert-base-chinese', debug=False):
        self.debug = debug
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        print(f'使用设备: {self.device}')

        import pickle
        # 加载词表
        with open(vocab_path, 'rb') as fp:
            self.vocab = pickle.load(fp)
        self.vocab_inv = {v: k for k, v in self.vocab.items()}

        # 加载标签映射
        with open(label_map_path, 'r', encoding='utf-8') as fp:
            self.label_map = json.load(fp)
        self.label_map_inv = {v: k for k, v in self.label_map.items()}

        # 加载 BiLSTM+CRF 模型
        self.ner_model = BiLSTM_CRF(128, 768, self.vocab, self.label_map, self.device)
        try:
            self.ner_model.load_state_dict(
                torch.load(model_path, map_location=self.device, weights_only=True)
            )
            print('✓ BiLSTM+CRF 模型加载成功')
        except Exception as e:
            print(f'⚠ 模型加载失败: {e}，使用随机初始化')
        self.ner_model.to(self.device)
        self.ner_model.eval()
        self.ner_model.state = 'pred'

        # 加载 BERT
        self.tokenizer = BertTokenizer.from_pretrained(bert_model_path)
        self.bert_model = BertModel.from_pretrained(bert_model_path)
        self.bert_model.to(self.device)
        self.bert_model.eval()
        print('✓ BERT 模型加载成功')

        # 加载 HowNet
        try:
            self.hownet_dict = OpenHowNet.HowNetDict()
            print('✓ HowNet 加载成功')
        except Exception:
            OpenHowNet.download()
            self.hownet_dict = OpenHowNet.HowNetDict()

        self.graph = nx.DiGraph()
        print('系统初始化完成！')

    # ----------------------------------------------------------
    # 顶层入口：处理句子并将所有中间结果写入数据库
    # ----------------------------------------------------------

    def process_and_save(self, text: str) -> dict:
        """完整处理一条句子，将结果存入数据库，返回 sentence_id"""
        conn = get_db()
        try:
            sentence_id = self._save_sentence(conn, text)

            # Step 1: 字嵌入
            embeddings_tensor = self._save_embeddings(conn, sentence_id, text)

            # Step 2-3: BiLSTM 计算 + CRF 解码
            entities, labels, lstm_feats = self._ner_and_save(
                conn, sentence_id, text, embeddings_tensor
            )

            # Step 4: 歧义检测
            ambiguous_entities, _ = self.ambiguity_detection(entities)

            # Step 5-7: 消歧（最佳分割 + BERT中间向量 + 语义网络，始终执行）
            self._disambiguate_and_save(conn, sentence_id, text, entities,
                                        ambiguous_entities)

            conn.commit()
            return {'sentence_id': sentence_id, 'entities': entities, 'labels': labels}
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ----------------------------------------------------------
    # 1. 保存句子
    # ----------------------------------------------------------

    def _save_sentence(self, conn, text: str) -> int:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO sentences (sentence, sentence_length) VALUES (%s, %s)",
                (text, len(text))
            )
            return cur.lastrowid

    # ----------------------------------------------------------
    # 2. 字嵌入：计算并保存
    # ----------------------------------------------------------

    def _save_embeddings(self, conn, sentence_id: int, text: str):
        """计算 Embedding 层输出，写入 char_embeddings 表"""
        with torch.no_grad():
            text_ids = [self.vocab.get(t, self.vocab['UNK']) for t in text]
            text_tensor = torch.tensor(text_ids, dtype=torch.long).unsqueeze(0).to(self.device)
            embeddings = self.ner_model.word_embeds(text_tensor)  # (1, seq_len, 128)

        rows = []
        for i, ch in enumerate(text):
            vocab_id = self.vocab.get(ch, self.vocab['UNK'])
            vec = embeddings[0, i].cpu().tolist()
            rows.append((sentence_id, i, ch, vocab_id, json.dumps(vec, ensure_ascii=False)))

        with conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO char_embeddings
                   (sentence_id, position_index, `character`, vocab_id, char_embedding)
                   VALUES (%s, %s, %s, %s, %s)""",
                rows
            )
        return embeddings

    # ----------------------------------------------------------
    # 3. BiLSTM+CRF 推理，保存门值、发射分数、BIO标签、损失
    # ----------------------------------------------------------

    def _ner_and_save(self, conn, sentence_id: int, text: str, embeddings):
        """
        运行 BiLSTM+CRF，收集每时间步的门值和发射分数，
        写入 bilstm_outputs / crf_bio_sequences / crf_loss
        """
        with torch.no_grad():
            text_ids = [self.vocab.get(t, self.vocab['UNK']) for t in text]
            text_tensor = torch.tensor(text_ids, dtype=torch.long).unsqueeze(0).to(self.device)
            seq_len = torch.tensor([len(text_ids)], dtype=torch.long).to(self.device)

            # ---- 获取 BiLSTM 完整输出（发射分数） ----
            lstm_feats = self.ner_model._get_lstm_features(text_tensor, seq_len)
            # lstm_feats shape: (1, seq_len, tagset_size)

            # ---- 获取每时间步的门均值（手动前向展开） ----
            gate_info = self._extract_gate_values(embeddings, text)

            # ---- Viterbi 解码 ----
            self.ner_model.state = 'pred'
            batch_tag = self.ner_model(text_tensor, seq_len)
            labels = [self.label_map_inv[t] for t in batch_tag]

            # ---- 保存 bilstm_outputs ----
            bilstm_rows = []
            for i, ch in enumerate(text):
                gate = gate_info[i] if i < len(gate_info) else {}
                emission_dict = {
                    self.label_map_inv[j]: round(lstm_feats[0, i, j].item(), 6)
                    for j in range(lstm_feats.shape[2])
                    if not self.label_map_inv[j].startswith('<')
                }
                bilstm_rows.append((
                    sentence_id, i, ch,
                    gate.get('i_fwd'), gate.get('f_fwd'),
                    gate.get('g_fwd'), gate.get('o_fwd'),
                    gate.get('i_bwd'), gate.get('f_bwd'),
                    gate.get('g_bwd'), gate.get('o_bwd'),
                    json.dumps(emission_dict, ensure_ascii=False)
                ))

            with conn.cursor() as cur:
                cur.executemany(
                    """INSERT INTO bilstm_outputs
                       (sentence_id, time_step, `character`,
                        input_gate_forward,  forget_gate_forward,
                        cell_gate_forward,   output_gate_forward,
                        input_gate_backward, forget_gate_backward,
                        cell_gate_backward,  output_gate_backward,
                        emission_scores)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                    bilstm_rows
                )

            # ---- 保存 crf_bio_sequences ----
            bio_rows = []
            for i, (ch, label) in enumerate(zip(text, labels)):
                label_id = self.label_map.get(label, -1)
                emission_vals = [lstm_feats[0, i, j].item() for j in range(lstm_feats.shape[2])]
                max_score = max(emission_vals)
                exp_vals = [np.exp(v - max_score) for v in emission_vals]
                softmax_sum = sum(exp_vals)
                confidence = round(exp_vals[label_id] / softmax_sum, 4) if label_id >= 0 else None
                bio_rows.append((sentence_id, i, ch, label, label_id, confidence))

            with conn.cursor() as cur:
                cur.executemany(
                    """INSERT INTO crf_bio_sequences
                       (sentence_id, char_index, `character`, bio_label, label_id, confidence)
                       VALUES (%s,%s,%s,%s,%s,%s)""",
                    bio_rows
                )

            # ---- 保存 crf_loss ----
            label_tensor = torch.tensor(
                [[self.label_map[l] for l in labels]], dtype=torch.long
            ).to(self.device)
            gold_score = self.ner_model.crf._score_sentence(lstm_feats, label_tensor, seq_len)
            partition = self.ner_model.crf._forward_alg(lstm_feats, seq_len)
            nll = (partition - gold_score).mean().item()

            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO crf_loss
                       (sentence_id, gold_score, partition_function,
                        negative_log_likelihood, sequence_length,
                        predicted_labels)
                       VALUES (%s,%s,%s,%s,%s,%s)""",
                    (
                        sentence_id,
                        round(gold_score.mean().item(), 6),
                        round(partition.mean().item(), 6),
                        round(nll, 6),
                        len(text),
                        json.dumps(labels, ensure_ascii=False)
                        # 删掉了最后一个 json.dumps(labels)
                    )
                )

            # ---- 保存 crf_computations（Viterbi解码中间过程）----
            self._save_viterbi(conn, sentence_id, text, lstm_feats, labels)

        entities = self._extract_entities(text, labels)

        # ---- 保存 identified_entities ----
        with conn.cursor() as cur:
            for e in entities:
                cur.execute(
                    """INSERT INTO identified_entities
                       (sentence_id, entity_text, entity_label,
                        start_position, end_position, is_ambiguous)
                       VALUES (%s,%s,%s,%s,%s,%s)""",
                    (sentence_id, e['text'], e['label'],
                     e['start'], e['end'], 0)
                )
                e['entity_id'] = cur.lastrowid

        return entities, labels, lstm_feats

    # ----------------------------------------------------------
    # Viterbi 解码过程提取并写入 crf_computations
    # ----------------------------------------------------------

    def _save_viterbi(self, conn, sentence_id: int, text: str, lstm_feats, labels):
        """
        手动重现 Viterbi 解码过程，逐时间步记录：
        - 每个标签的 viterbi_score（当前最优路径累计得分）
        - 每个标签的 best_previous_tag（最优前驱标签，用于回溯）
        - 该时间步的预测标签（最终路径上的标签）
        """
        import torch.nn.functional as F

        crf = self.ner_model.crf
        seq_len = lstm_feats.shape[1]
        tagset_size = lstm_feats.shape[2]

        # 转移矩阵 transitions[i][j] = 从标签j转移到标签i的得分
        transitions = crf.transitions.detach().cpu()
        START_TAG_IDX = self.label_map.get('<START>', tagset_size - 2)
        STOP_TAG_IDX  = self.label_map.get('<STOP>',  tagset_size - 1)

        feats = lstm_feats[0].detach().cpu()  # (seq_len, tagset_size)

        # 初始化：t=0
        # viterbi[j] = START→j 的得分 + 发射分数[0][j]
        viterbi = transitions[:, START_TAG_IDX] + feats[0]  # (tagset_size,)
        backpointers = []  # 每步的最优前驱

        # 逐步前向
        viterbi_history = [viterbi.clone()]
        for t in range(1, seq_len):
            # 对每个当前标签 j，找最优前驱 i：viterbi[i] + transitions[j][i]
            # shape: (tagset_size, tagset_size) → 每列是前驱，每行是当前
            score_mat = viterbi.unsqueeze(0) + transitions  # (tagset_size, tagset_size)
            best_prev_scores, best_prev_tags = score_mat.max(dim=1)
            viterbi = best_prev_scores + feats[t]
            backpointers.append(best_prev_tags.tolist())
            viterbi_history.append(viterbi.clone())

        # 写入数据库：每个时间步一行
        label_names = [self.label_map_inv[j] for j in range(tagset_size)]
        rows = []
        for t in range(seq_len):
            scores_dict = {
                label_names[j]: round(viterbi_history[t][j].item(), 6)
                for j in range(tagset_size)
                if not label_names[j].startswith('<')
            }
            prev_dict = {}
            if t > 0:
                prev_dict = {
                    label_names[j]: label_names[backpointers[t-1][j]]
                    for j in range(tagset_size)
                    if not label_names[j].startswith('<')
                }
            rows.append((
                sentence_id, t, text[t],
                json.dumps(scores_dict, ensure_ascii=False),
                json.dumps(prev_dict, ensure_ascii=False),
                labels[t]
            ))

        with conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO crf_computations
                   (sentence_id, time_step, `character`,
                    viterbi_scores, best_previous_tags, predicted_tag)
                   VALUES (%s,%s,%s,%s,%s,%s)""",
                rows
            )

    # ----------------------------------------------------------
    # 辅助：提取 LSTM 门均值（前向，只取第一层）
    # ----------------------------------------------------------

    def _extract_gate_values(self, embeddings, text):
        lstm = self.ner_model.lstm
        hidden_size = self.ner_model.hidden_dim // 2
        W_ih = lstm.weight_ih_l0
        W_hh = lstm.weight_hh_l0
        b_ih = lstm.bias_ih_l0
        b_hh = lstm.bias_hh_l0
        W_ii, W_if, W_ig, W_io = W_ih.chunk(4, 0)
        W_hi, W_hf, W_hg, W_ho = W_hh.chunk(4, 0)
        b_ii, b_if, b_ig, b_io = b_ih.chunk(4, 0)
        b_hi, b_hf, b_hg, b_ho = b_hh.chunk(4, 0)

        # 后向第一层
        W_ih_b = lstm.weight_ih_l0_reverse
        W_hh_b = lstm.weight_hh_l0_reverse
        b_ih_b = lstm.bias_ih_l0_reverse
        b_hh_b = lstm.bias_hh_l0_reverse
        W_ii_b, W_if_b, W_ig_b, W_io_b = W_ih_b.chunk(4, 0)
        W_hi_b, W_hf_b, W_hg_b, W_ho_b = W_hh_b.chunk(4, 0)
        b_ii_b, b_if_b, b_ig_b, b_io_b = b_ih_b.chunk(4, 0)
        b_hi_b, b_hf_b, b_hg_b, b_ho_b = b_hh_b.chunk(4, 0)

        h_fwd = torch.zeros(hidden_size, device=self.device)
        c_fwd = torch.zeros(hidden_size, device=self.device)
        h_bwd = torch.zeros(hidden_size, device=self.device)
        c_bwd = torch.zeros(hidden_size, device=self.device)

        gate_info = []
        # 前向
        fwd_gates = []
        for t in range(embeddings.shape[1]):
            x = embeddings[0, t]
            i = torch.sigmoid(W_ii @ x + b_ii + W_hi @ h_fwd + b_hi).mean().item()
            f = torch.sigmoid(W_if @ x + b_if + W_hf @ h_fwd + b_hf).mean().item()
            g = torch.tanh(W_ig @ x + b_ig + W_hg @ h_fwd + b_hg).mean().item()
            o = torch.sigmoid(W_io @ x + b_io + W_ho @ h_fwd + b_ho).mean().item()
            fwd_gates.append({'i_fwd': round(i, 4), 'f_fwd': round(f, 4),
                               'g_fwd': round(g, 4), 'o_fwd': round(o, 4)})
            c_fwd = torch.sigmoid(W_if @ x + b_if + W_hf @ h_fwd + b_hf) * c_fwd + \
                    torch.sigmoid(W_ii @ x + b_ii + W_hi @ h_fwd + b_hi) * \
                    torch.tanh(W_ig @ x + b_ig + W_hg @ h_fwd + b_hg)
            h_fwd = torch.sigmoid(W_io @ x + b_io + W_ho @ h_fwd + b_ho) * torch.tanh(c_fwd)

        # 后向
        bwd_gates = [None] * embeddings.shape[1]
        for t in range(embeddings.shape[1] - 1, -1, -1):
            x = embeddings[0, t]
            i = torch.sigmoid(W_ii_b @ x + b_ii_b + W_hi_b @ h_bwd + b_hi_b).mean().item()
            f = torch.sigmoid(W_if_b @ x + b_if_b + W_hf_b @ h_bwd + b_hf_b).mean().item()
            g = torch.tanh(W_ig_b @ x + b_ig_b + W_hg_b @ h_bwd + b_hg_b).mean().item()
            o = torch.sigmoid(W_io_b @ x + b_io_b + W_ho_b @ h_bwd + b_ho_b).mean().item()
            bwd_gates[t] = {'i_bwd': round(i, 4), 'f_bwd': round(f, 4),
                             'g_bwd': round(g, 4), 'o_bwd': round(o, 4)}
            c_bwd = torch.sigmoid(W_if_b @ x + b_if_b + W_hf_b @ h_bwd + b_hf_b) * c_bwd + \
                    torch.sigmoid(W_ii_b @ x + b_ii_b + W_hi_b @ h_bwd + b_hi_b) * \
                    torch.tanh(W_ig_b @ x + b_ig_b + W_hg_b @ h_bwd + b_hg_b)
            h_bwd = torch.sigmoid(W_io_b @ x + b_io_b + W_ho_b @ h_bwd + b_ho_b) * torch.tanh(c_bwd)

        for t in range(len(fwd_gates)):
            merged = {**fwd_gates[t], **(bwd_gates[t] or {})}
            gate_info.append(merged)

        return gate_info

    # ----------------------------------------------------------
    # 4. 歧义检测
    # ----------------------------------------------------------

    def ambiguity_detection(self, entities):
        ambiguous, unambiguous = [], []
        for entity in entities:
            sememes = self._get_word_meanings(entity['text'])
            entity['sememes'] = sememes
            entity['is_ambiguous'] = len(sememes) >= 2
            (ambiguous if entity['is_ambiguous'] else unambiguous).append(entity)
        return ambiguous, unambiguous

    def _get_word_meanings(self, word):
        try:
            result_list = self.hownet_dict.get_sememes_by_word(word)
            word_list = []
            for item in result_list:
                chinese = re.findall(r'[\u4e00-\u9fa5]+', str(item))
                if chinese:
                    word_list.append(chinese)
            unique = list(set(tuple(s) for s in word_list))
            return [list(s) for s in unique]
        except Exception:
            return []

    # ----------------------------------------------------------
    # 5-7. 消歧并写入数据库（完整流程：最佳分割 + BERT中间向量 + 语义网络）
    # ----------------------------------------------------------

    def _filter_segment(self, words, entities_set):
        """去除停用词和标点，保留实体及有意义词（分词结果应包含实体）"""
        _load_stopwords()
        seen = set()
        out = []
        for w in words:
            if not w or w in seen:
                continue
            if all(c in _PUNCT for c in w):
                continue
            if w.isdigit():
                continue
            if w in entities_set:
                out.append(w)
                seen.add(w)
                continue
            if len(w) < 2:
                continue
            if w in _STOPWORDS:
                continue
            out.append(w)
            seen.add(w)
        return out

    def _segment_two_methods(self, text, entities):
        """两种分词方法：jieba 精确 + HanLP，实体强制不分割"""
        entity_texts = {e['text'] for e in entities}
        for e in entities:
            jieba.add_word(e['text'], freq=100000)  # 高频率确保实体不被切分
        # 方法1: jieba 精确
        w1 = list(jieba.cut(text, cut_all=False, HMM=True))
        w1 = self._filter_segment(w1, entity_texts)
        # 方法2: HanLP 或 jieba HMM=False 回退
        if _HAS_HANLP and _HANLP_TOK is not None:
            try:
                out = _HANLP_TOK([text])
                w2 = out[0] if out and isinstance(out[0], (list, tuple)) else []
                w2 = list(w2) if w2 else list(jieba.cut(text, cut_all=False, HMM=False))
                w2 = self._merge_entity_tokens(w2, entity_texts)
            except Exception:
                w2 = list(jieba.cut(text, cut_all=False, HMM=False))
            method2_name = 'HanLP'
        else:
            w2 = list(jieba.cut(text, cut_all=False, HMM=False))
            method2_name = 'jieba精确模式(HMM=False)'
        w2 = self._filter_segment(w2, entity_texts)
        return w1, 'jieba精确模式', w2, method2_name

    def _merge_entity_tokens(self, tokens, entity_texts):
        """将 HanLP 等分词器可能拆开的实体词合并为整体（实体不被分割）"""
        if not entity_texts or not tokens:
            return tokens
        entities_sorted = sorted(entity_texts, key=len, reverse=True)
        merged, i = [], 0
        while i < len(tokens):
            found = False
            for ent in entities_sorted:
                max_n = min(len(tokens) - i, max(len(e) for e in entity_texts) + 5)
                for n in range(1, max_n + 1):
                    if ''.join(tokens[i:i+n]) == ent:
                        merged.append(ent)
                        i += n
                        found = True
                        break
                if found:
                    break
            if not found:
                merged.append(tokens[i])
                i += 1
        return merged

    def _find_ambiguous_and_reference(self, words1, words2):
        """找出两种方法各自的歧义词项和参考词项（共有的上下文词）"""
        set1, set2 = set(words1), set(words2)
        # 方法 1 独有的词（歧义）
        ambiguous1 = list(set1 - set2)
        # 方法 2 独有的词（歧义）
        ambiguous2 = list(set2 - set1)
        # 两种方法共有的词（参考）
        reference = list(set1 & set2)
        return ambiguous1, ambiguous2, reference
    
    def _disambiguate_and_save(self, conn, sentence_id, text, entities, ambiguous_entities):
        # 更新实体的 is_ambiguous 标志
        with conn.cursor() as cur:
            for e in ambiguous_entities:
                if 'entity_id' in e:
                    cur.execute(
                        "UPDATE identified_entities SET is_ambiguous=1 WHERE entity_id=%s",
                        (e['entity_id'],)
                    )

        # 两种分词方法
        words1, m1_name, words2, m2_name = self._segment_two_methods(text, entities)
        ambiguous1, ambiguous2, reference_words = self._find_ambiguous_and_reference(words1, words2)

        # 保存 text_segmentation（两种方法的原始分词）
        with conn.cursor() as cur:
            for idx, word in enumerate(words1):
                cur.execute(
                    """INSERT INTO text_segmentation (sentence_id, method, segment)
                       VALUES (%s,%s,%s)""", (sentence_id, m1_name, word))
            for idx, word in enumerate(words2):
                cur.execute(
                    """INSERT INTO text_segmentation (sentence_id, method, segment)
                       VALUES (%s,%s,%s)""", (sentence_id, m2_name, word))

        # 保存 ambiguous 歧义词项（区分方法 1 和方法 2）
        amb1_ids = {}
        amb2_ids = {}
        with conn.cursor() as cur:
            for seg in ambiguous1:
                cur.execute(
                    """INSERT INTO ambiguous (sentence_id, method, segment) VALUES (%s,%s,%s)""",
                    (sentence_id, m1_name, seg))
                amb1_ids[seg] = cur.lastrowid
            for seg in ambiguous2:
                cur.execute(
                    """INSERT INTO ambiguous (sentence_id, method, segment) VALUES (%s,%s,%s)""",
                    (sentence_id, m2_name, seg))
                amb2_ids[seg] = cur.lastrowid

        # 保存 reference 参考词项
        ref_ids = {}
        with conn.cursor() as cur:
            for seg in reference_words:
                cur.execute(
                    """INSERT INTO reference (sentence_id, segment) VALUES (%s,%s)""",
                    (sentence_id, seg))
                ref_ids[seg] = cur.lastrowid

        # 合并两种分词方法的所有词（用于 BERT 向量计算和 input_vector 存储）
        all_words = list(dict.fromkeys(w for w in words1 + words2 if len(w) >= 1))
        
        # HowNet 义原查询（仅针对 NER 识别的歧义实体）
        ambiguous_entity_texts = {e['text'] for e in ambiguous_entities}
        words_sememes = []
        for word in all_words:
            # 只有歧义实体才进行 HowNet 查询，其他词用词本身表示
            if word in ambiguous_entity_texts:
                sememes = self._get_word_meanings(word)
                if not sememes:
                    sememes = [[word]]
            else:
                sememes = [[word]]  # 非歧义实体直接用词本身
            words_sememes.append(sememes)

        # BERT 向量及中间结果（含 input_vector, output_vector, multihead, singlehead）
        sememe_vectors, node_to_intermediates = self._compute_sememe_vectors_with_intermediates(
            words_sememes, all_words
        )

        # network_nodes（无义原用词本身，有义原用义原）
        node_ids = {}
        with conn.cursor() as cur:
            for wi, sememes in enumerate(words_sememes):
                word = all_words[wi] if wi < len(all_words) else ''
                for si, sememe in enumerate(sememes):
                    display = '-'.join(sememe) if sememe else word
                    if display == '无义原' or not display:
                        display = word
                    cur.execute(
                        """INSERT INTO network_nodes
                           (sentence_id, word_index, node_index, node_value)
                           VALUES (%s,%s,%s,%s)""",
                        (sentence_id, wi, si, display))
                    node_id = cur.lastrowid
                    node_ids[(wi, si)] = node_id

        # segment_score：分别计算方法 1 和方法 2 的歧义词与参考词的语义相似度
        if (ambiguous1 or ambiguous2) and reference_words:
            print(f'\n=== 语义相似度计算开始 ===')
            print(f'方法 1 ({m1_name}): 歧义词项={len(ambiguous1)}, 参考词项={len(reference_words)}')
            print(f'方法 2 ({m2_name}): 歧义词项={len(ambiguous2)}, 参考词项={len(reference_words)}')
            print(f'words1: {words1}')
            print(f'words2: {words2}')
            print(f'all_words: {all_words}')
            try:
                self._compute_and_save_segment_scores_v2(
                    conn, sentence_id, 
                    ambiguous1, ambiguous2, reference_words,
                    amb1_ids, amb2_ids, ref_ids, 
                    words_sememes, all_words, sememe_vectors,
                    m1_name, m2_name
                )
                print(f'✓ 语义相似度得分计算完成')
            except Exception as e:
                print(f'✗ 计算语义相似度得分失败：{e}')
                import traceback
                traceback.print_exc()

        # best_segmentation：基于相似度选最佳分词
        best_words = self._select_best_segmentation_v2(
            words1, words2, ambiguous1, ambiguous2, reference_words,
            words_sememes, sememe_vectors, all_words
        )
        with conn.cursor() as cur:
            for idx, word in enumerate(best_words):
                cur.execute(
                    """INSERT INTO best_segmentation (sentence_id, word_index, segment)
                       VALUES (%s,%s,%s)""", (sentence_id, idx, word))

        # BERT 中间向量写入
        self._save_bert_intermediates(conn, node_ids, node_to_intermediates, words_sememes)

        # network_edges + 最短路径
        similarity_matrix = self._compute_similarity_matrix(sememe_vectors, all_words)
        with conn.cursor() as cur:
            for i in range(len(words_sememes) - 1):
                for j in range(len(words_sememes[i])):
                    for k in range(len(words_sememes[i + 1])):
                        sim = similarity_matrix[i][j][k]
                        from_id = node_ids.get((i, j))
                        to_id = node_ids.get((i + 1, k))
                        if from_id and to_id:
                            cur.execute(
                                """INSERT INTO network_edges
                                   (sentence_id, from_node_id, to_node_id, weight_value)
                                   VALUES (%s,%s,%s,%s)""",
                                (sentence_id, from_id, to_id, round(1.0 - sim, 6))
                            )

        best_sememes, total_path_len = self._shortest_path_with_length(
            words_sememes, similarity_matrix
        )
        with conn.cursor() as cur:
            for wi, (word, sememe) in enumerate(zip(all_words, best_sememes)):
                node_idx = words_sememes[wi].index(sememe) if sememe in words_sememes[wi] else 0
                pl = round(total_path_len, 6) if total_path_len is not None and wi == 0 else None
                cur.execute(
                    """INSERT INTO shortest_path
                       (sentence_id, word_index, segment, shortest_path_length, node_index)
                       VALUES (%s,%s,%s,%s,%s)""",
                    (sentence_id, wi, word, pl, node_idx)
                )

        # HowNet 查询结果
        with conn.cursor() as cur:
            for e in ambiguous_entities:
                eid = e.get('entity_id')
                if not eid:
                    continue
                sememes = e.get('sememes', [])
                cur.execute(
                    """INSERT INTO hownet_queries
                       (entity_id, word, has_result, sense_count, all_sememes)
                       VALUES (%s,%s,%s,%s,%s)""",
                    (eid, e['text'], 1 if sememes else 0, len(sememes),
                     json.dumps(sememes, ensure_ascii=False))
                )

    # ----------------------------------------------------------
    # 工具方法
    # ----------------------------------------------------------

    def _compute_sememe_vectors_with_intermediates(self, words_sememes, words):
        """计算义原向量并提取 BERT 中间结果，供后续写入 input_vector 等表"""
        _load_stopwords()
        node_to_intermediates = {}
        sememe_vectors = []
        with torch.no_grad():
            node_idx = 0
            for wi, word_sememes in enumerate(words_sememes):
                vecs = []
                for si, sememe in enumerate(word_sememes):
                    sememe_text = ''.join(sememe)
                    interm = self._run_bert_with_intermediates(sememe_text)
                    vecs.append(interm['output_cls'])
                    node_to_intermediates[(wi, si)] = interm
                    node_idx += 1
                sememe_vectors.append(vecs)
        return sememe_vectors, node_to_intermediates

    def _run_bert_with_intermediates(self, text):
        """运行 BERT 并提取 input/output/attention 中间向量"""
        enc = self.tokenizer(text, return_tensors='pt', truncation=True, max_length=128).to(self.device)
        input_ids = enc['input_ids']
        token_type_ids = enc.get('token_type_ids', torch.zeros_like(input_ids, device=self.device))

        emb = self.bert_model.embeddings
        pos_ids = torch.arange(input_ids.size(1), device=self.device).unsqueeze(0).expand_as(input_ids)
        token_emb = emb.word_embeddings(input_ids)
        pos_emb = emb.position_embeddings(pos_ids)
        seg_emb = emb.token_type_embeddings(token_type_ids)
        inp_sum = token_emb + pos_emb + seg_emb
        embed_out = emb.LayerNorm(emb.dropout(inp_sum))

        outputs = self.bert_model(
            input_ids=input_ids,
            attention_mask=enc.get('attention_mask'),
            token_type_ids=token_type_ids,
            output_attentions=True,
            output_hidden_states=True
        )

        cls_out = outputs.last_hidden_state[:, 0, :][0]
        hidden_states = outputs.hidden_states
        attentions = outputs.attentions

        head_size = 64
        total_heads = 12
        singlehead_data = []
        multihead_data = []
        for layer_idx in range(len(attentions)):
            attn_weights = attentions[layer_idx]
            attn = attn_weights[0]
            prev_hidden = hidden_states[layer_idx][0]
            self_attn = self.bert_model.encoder.layer[layer_idx].attention.self
            q = self_attn.query(prev_hidden.unsqueeze(0))[0]
            k = self_attn.key(prev_hidden.unsqueeze(0))[0]
            v = self_attn.value(prev_hidden.unsqueeze(0))[0]
            seq_len = prev_hidden.size(0)
            q_heads = q.view(seq_len, total_heads, head_size)
            k_heads = k.view(seq_len, total_heads, head_size)
            v_heads = v.view(seq_len, total_heads, head_size)
            for head_i in range(total_heads):
                att_score = float(attn[head_i, 0, :].max().item())
                v_head = v_heads[0, head_i, :].cpu().tolist()
                att_row = attn[head_i, 0, :]
                ctx = (att_row.unsqueeze(0) @ v_heads[:, head_i, :]).squeeze(0).cpu().tolist()
                q1 = q_heads[0, head_i, :].cpu().tolist()
                k1 = k_heads[0, head_i, :].cpu().tolist()
                singlehead_data.append({
                    'layer': layer_idx, 'head': head_i,
                    'query': [round(float(x), 6) for x in q1],
                    'key': [round(float(x), 6) for x in k1],
                    'att_score': round(att_score, 6),
                    'value': [round(float(x), 6) for x in v_head],
                    'output': [round(float(x), 6) for x in ctx]
                })
            layer_hidden = hidden_states[layer_idx + 1]
            multi_out = layer_hidden[0, 0, :].cpu().tolist()
            multihead_data.append({'layer': layer_idx, 'vector': [round(x, 6) for x in multi_out]})

        return {
            'token_emb': [round(x, 6) for x in token_emb[0, 0, :].cpu().tolist()],
            'pos_emb': [round(x, 6) for x in pos_emb[0, 0, :].cpu().tolist()],
            'seg_emb': [round(x, 6) for x in seg_emb[0, 0, :].cpu().tolist()],
            'embedding': [round(x, 6) for x in embed_out[0, 0, :].cpu().tolist()],
            'output_cls': cls_out,
            'singlehead': singlehead_data,
            'multihead': multihead_data
        }

    def _save_bert_intermediates(self, conn, node_ids, node_to_intermediates, words_sememes):
        """将 BERT 中间向量写入 attention_heads, input_vector, output_vector 等表"""
        with conn.cursor() as cur:
            for layer_idx in range(12):
                for head_idx in range(12):
                    cur.execute(
                        """INSERT INTO attention_heads (layer_index, head_index, head_size, total_heads)
                           VALUES (%s,%s,64,12)""", (layer_idx, head_idx))
            
            # 首先插入 input_vector 表（使用 token 文本），然后通过 input_vec_id 关联其他表
            for (wi, si), interm in node_to_intermediates.items():
                # 获取对应的 token 文本
                sememe = words_sememes[wi][si] if wi < len(words_sememes) and si < len(words_sememes[wi]) else None
                token_text = '-'.join(sememe) if sememe else ''
                
                # 插入 input_vector，获取自增 ID
                cur.execute(
                    """INSERT INTO input_vector (token, token_embedding, position_embedding,
                       segment_embedding, embedding_vector, embed_dim)
                       VALUES (%s,%s,%s,%s,%s,768)""",
                    (token_text,
                     json.dumps(interm['token_emb']),
                     json.dumps(interm['pos_emb']),
                     json.dumps(interm['seg_emb']),
                     json.dumps(interm['embedding']))
                )
                input_vec_id = cur.lastrowid
                
                # 使用 input_vec_id 插入到其他表
                out_vec = [round(x, 6) for x in interm['output_cls'].cpu().tolist()]
                cur.execute(
                    """INSERT INTO output_vector (input_vec_id, embedding_dim, embedding_vector)
                       VALUES (%s,768,%s)""", (input_vec_id, json.dumps(out_vec))
                )
                
                for mh in interm['multihead']:
                    cur.execute(
                        """INSERT INTO multihead_attention_outputs
                           (input_vec_id, layer_index, vector_dim, embedding_vector, total_heads)
                           VALUES (%s,%s,768,%s,12)""",
                        (input_vec_id, mh['layer'], json.dumps(mh['vector']))
                    )
                
                for sh in interm['singlehead']:
                    cur.execute(
                        """INSERT INTO singlehead_attention_outputs
                           (input_vec_id, layer_index, head_index, vector_dim,
                            query_vector, key_vector, att_score, value_vector, embedding_vector)
                           VALUES (%s,%s,%s,64,%s,%s,%s,%s,%s)""",
                        (input_vec_id, sh['layer'], sh['head'],
                         json.dumps(sh['query']), json.dumps(sh['key']), sh['att_score'],
                         json.dumps(sh['value']), json.dumps(sh['output']))
                    )

    def _compute_and_save_segment_scores_v2(self, conn, sentence_id,
                                         ambiguous1, ambiguous2, reference_words,
                                         amb1_ids, amb2_ids, ref_ids,
                                         words_sememes, words, sememe_vectors,
                                         m1_name, m2_name):
        """计算歧义词与参考词的语义相似度，写入 segment_score"""
        print(f'  [方法 1: {m1_name}] 处理 {len(ambiguous1)} 个歧义词项')
        print(f'  [方法 2: {m2_name}] 处理 {len(ambiguous2)} 个歧义词项')
        print(f'  words 列表：{words}')
        print(f'  words_sememes: {words_sememes}')
        
        amb1_vecs = {}
        amb2_vecs = {}
        ref_vecs = {}
        for i, w in enumerate(words):
            if i >= len(sememe_vectors) or not sememe_vectors[i]:
                print(f'  ⚠ word[{i}]="{w}" 无向量 (sememe_vectors[{i}]={sememe_vectors[i] if i < len(sememe_vectors) else "out of range"})')
                continue
            vec = sememe_vectors[i][0]
            if w in ambiguous1 and w not in amb1_vecs:
                amb1_vecs[w] = vec
            if w in ambiguous2 and w not in amb2_vecs:
                amb2_vecs[w] = vec
            if w in reference_words and w not in ref_vecs:
                ref_vecs[w] = vec
        
        # 收集所有得分用于计算全局最大值
        all_scores_method1 = []
        all_scores_method2 = []
        
        # 保存方法 1 的得分（先收集，后统一判断最大值）
        saved_count_1 = 0
        for amb in ambiguous1:
            if amb not in amb1_vecs:
                print(f'    ⚠ 歧义词 "{amb}" 无向量，跳过')
                continue
            va = amb1_vecs[amb]
            scores = []
            for ref in reference_words:
                if ref not in ref_vecs:
                    continue
                vr = ref_vecs[ref]
                sim = torch.nn.functional.cosine_similarity(
                    va.unsqueeze(0), vr.unsqueeze(0)
                ).item()
                scores.append((ref, sim))
                all_scores_method1.append(sim)
            if not scores:
                continue
            with conn.cursor() as cur:
                for ref, sim in scores:
                    cur.execute(
                        """INSERT INTO segment_score
                           (sentence_id, reference_id, ambiguous_id, method, sim_score)
                           VALUES (%s,%s,%s,%s,%s)""",
                        (sentence_id, ref_ids[ref], amb1_ids[amb], m1_name, round(sim, 6))
                    )
                    saved_count_1 += 1
        print(f'    ✓ 保存 {saved_count_1} 条得分记录')
        
        # 保存方法 2 的得分（先收集，后统一判断最大值）
        saved_count_2 = 0
        for amb in ambiguous2:
            if amb not in amb2_vecs:
                print(f'    ⚠ 歧义词 "{amb}" 无向量，跳过')
                continue
            va = amb2_vecs[amb]
            scores = []
            for ref in reference_words:
                if ref not in ref_vecs:
                    continue
                vr = ref_vecs[ref]
                sim = torch.nn.functional.cosine_similarity(
                    va.unsqueeze(0), vr.unsqueeze(0)
                ).item()
                scores.append((ref, sim))
                all_scores_method2.append(sim)
            if not scores:
                continue
            with conn.cursor() as cur:
                for ref, sim in scores:
                    cur.execute(
                        """INSERT INTO segment_score
                           (sentence_id, reference_id, ambiguous_id, method, sim_score)
                           VALUES (%s,%s,%s,%s,%s)""",
                        (sentence_id, ref_ids[ref], amb2_ids[amb], m2_name, round(sim, 6))
                    )
                    saved_count_2 += 1
        print(f'    ✓ 保存 {saved_count_2} 条得分记录')
        
        # 更新 isMax 字段（每个方法下只有一个全局最大值）
        if all_scores_method1:
            max_sim_global_1 = max(all_scores_method1)
            with conn.cursor() as cur:
                cur.execute(
                    """UPDATE segment_score SET isMax='Y'
                       WHERE sentence_id=%s AND method=%s AND ABS(sim_score-%s)<1e-6
                       LIMIT 1""",
                    (sentence_id, m1_name, max_sim_global_1)
                )
        
        if all_scores_method2:
            max_sim_global_2 = max(all_scores_method2)
            with conn.cursor() as cur:
                cur.execute(
                    """UPDATE segment_score SET isMax='Y'
                       WHERE sentence_id=%s AND method=%s AND ABS(sim_score-%s)<1e-6
                       LIMIT 1""",
                    (sentence_id, m2_name, max_sim_global_2)
                )

    def _select_best_segmentation_v2(self, words1, words2, ambiguous1, ambiguous2, reference_words,
                                  words_sememes, sememe_vectors, all_words):
        """
        最佳分词选择逻辑：
        1. 计算方法 1 的每个歧义词与所有参考词的语义相似度，得到最大相似度 max_sim1
        2. 计算方法 2 的每个歧义词与所有参考词的语义相似度，得到最大相似度 max_sim2
        3. 比较 max_sim1 和 max_sim2，选择更大的一组对应的分词方法作为最佳分割
        """
        # 如果没有歧义或两种方法结果一致，默认返回 jieba（方法 1）
        if words1 == words2 or (not ambiguous1 and not ambiguous2):
            return words1 if words1 else words2
        
        # 构建词到向量的映射
        word_to_vec = {}
        for i, w in enumerate(all_words):
            if i >= len(sememe_vectors) or not sememe_vectors[i]:
                continue
            if w not in word_to_vec:
                word_to_vec[w] = sememe_vectors[i][0]
        
        # 计算方法 1 的最大相似度
        max_sim1 = 0.0
        for amb in ambiguous1:
            if amb not in word_to_vec:
                continue
            va = word_to_vec[amb]
            for ref in reference_words:
                if ref not in word_to_vec:
                    continue
                vr = word_to_vec[ref]
                sim = torch.nn.functional.cosine_similarity(
                    va.unsqueeze(0), vr.unsqueeze(0)
                ).item()
                max_sim1 = max(max_sim1, sim)
        
        # 计算方法 2 的最大相似度
        max_sim2 = 0.0
        for amb in ambiguous2:
            if amb not in word_to_vec:
                continue
            va = word_to_vec[amb]
            for ref in reference_words:
                if ref not in word_to_vec:
                    continue
                vr = word_to_vec[ref]
                sim = torch.nn.functional.cosine_similarity(
                    va.unsqueeze(0), vr.unsqueeze(0)
                ).item()
                max_sim2 = max(max_sim2, sim)
        
        # 比较两组最大相似度，选择更大的对应的方法
        # 如果 max_sim1 >= max_sim2，选择方法 1；否则选择方法 2
        if max_sim1 >= max_sim2:
            return words1
        else:
            return words2

    def _shortest_path_detailed(self, entity_sememes_list, similarity_matrix):
        """
        详细的最短路径计算 (针对歧义实体),返回：
        1. 最佳义原序列
        2. 最短路径长度 (总权重)
        3. 路径详情 (包含每条边的权重)
        """
        G = nx.DiGraph()
        G.add_node('START')
        G.add_node('END')
        node_map = {}  # 节点名 -> (实体索引，义原)
        
        # 为每个实体的每个义原创建节点
        for i, sememes in enumerate(entity_sememes_list):
            for j, sememe in enumerate(sememes):
                name = f'e{i}_s{j}'  # entity_i, sememe_j
                G.add_node(name)
                node_map[name] = (i, sememe)
        
        # START 连接到第一个实体的所有义原 (权重为 0)
        for j in range(len(entity_sememes_list[0])):
            G.add_edge('START', f'e0_s{j}', weight=0)
        
        # 相邻实体的义原之间全连接 (权重=1-相似度)
        for i in range(len(entity_sememes_list) - 1):
            for j in range(len(entity_sememes_list[i])):
                for k in range(len(entity_sememes_list[i + 1])):
                    w = 1 - similarity_matrix[i][j][k]
                    G.add_edge(f'e{i}_s{j}', f'e{i+1}_s{k}', weight=w)
        
        # 最后一个实体的所有义原连接到 END(权重为 0)
        last = len(entity_sememes_list) - 1
        for j in range(len(entity_sememes_list[last])):
            G.add_edge(f'e{last}_s{j}', 'END', weight=0)
        
        try:
            # 计算从 START 到所有节点的最短路径
            lengths, predecessors = nx.single_source_dijkstra(G, 'START', weight='weight')
            total_len = lengths.get('END', 0)
            
            # 回溯找到最短路径
            path = nx.shortest_path(G, 'START', 'END', weight='weight')
            path_nodes = [n for n in path if n not in ('START', 'END')]
            
            # 提取最佳义原序列
            best_sememes = [node_map[n][1] for n in path_nodes]
            
            # 计算路径上每条边的权重
            path_details = []
            for idx in range(len(path) - 1):
                from_node = path[idx]
                to_node = path[idx + 1]
                if from_node != 'START' and to_node != 'END':
                    weight = G[from_node][to_node]['weight']
                    path_details.append({
                        'from': from_node,
                        'to': to_node,
                        'weight': weight
                    })
            
            return best_sememes, total_len, path_details
        except Exception as e:
            print(f"最短路径计算失败：{e}")
            return [s[0] for s in entity_sememes_list], None, []

    def _shortest_path_with_length(self, words_sememes, similarity_matrix):
        """最短路径消歧，返回最佳义原序列及整图唯一的最短路径长度"""
        best_sememes, total_len, _ = self._shortest_path_detailed(words_sememes, similarity_matrix)
        return best_sememes, total_len

    def _compute_similarity_matrix(self, sememe_vectors, words):
        sim_matrix = []
        for i in range(len(sememe_vectors) - 1):
            row = []
            for v1 in sememe_vectors[i]:
                cols = []
                for v2 in sememe_vectors[i + 1]:
                    sim = torch.nn.functional.cosine_similarity(
                        v1.unsqueeze(0), v2.unsqueeze(0)
                    ).item()
                    cols.append(sim)
                row.append(cols)
            sim_matrix.append(row)
        return sim_matrix

    def _shortest_path_disambiguation(self, words_sememes, similarity_matrix, words):
        G = nx.DiGraph()
        G.add_node('START')
        G.add_node('END')
        node_map = {}
        for i, sememes in enumerate(words_sememes):
            for j, sememe in enumerate(sememes):
                name = f'w{i}_s{j}'
                G.add_node(name)
                node_map[name] = sememe
        for j, sememe in enumerate(words_sememes[0]):
            G.add_edge('START', f'w0_s{j}', weight=0)
        for i in range(len(words_sememes) - 1):
            for j in range(len(words_sememes[i])):
                for k in range(len(words_sememes[i + 1])):
                    w = 1 - similarity_matrix[i][j][k]
                    G.add_edge(f'w{i}_s{j}', f'w{i+1}_s{k}', weight=w)
        last = len(words_sememes) - 1
        for j in range(len(words_sememes[last])):
            G.add_edge(f'w{last}_s{j}', 'END', weight=0)
        try:
            path = nx.shortest_path(G, 'START', 'END', weight='weight')
            return [node_map[n] for n in path if n not in ('START', 'END')]
        except Exception:
            return [s[0] for s in words_sememes]

    def _extract_entities(self, text, labels):
        entities, cur_entity = [], None
        for i, label in enumerate(labels):
            if label.startswith('B-'):
                if cur_entity:
                    entities.append(cur_entity)
                cur_entity = {'text': text[i], 'label': label[2:], 'start': i, 'end': i}
            elif label.startswith('I-') and cur_entity:
                cur_entity['text'] += text[i]
                cur_entity['end'] = i
            elif cur_entity:
                entities.append(cur_entity)
                cur_entity = None
        if cur_entity:
            entities.append(cur_entity)
        seen, result = set(), []
        for e in entities:
            key = (e['text'], e['start'])
            if key not in seen:
                result.append(e)
                seen.add(key)
        return result
