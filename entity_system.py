#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
实体消歧系统（数据库写入版）
在 test6.py 的基础上，将每一步计算结果写入 MySQL 数据库
"""

import re
import json
import torch
import jieba
import OpenHowNet
import networkx as nx
import numpy as np
import pymysql
from transformers import BertTokenizer, BertModel
from BiLSTM_CRF.model import BiLSTM_CRF
from BiLSTM_CRF.data_processor import get_vocab, get_label_map

# ============================================================s
# 数据库配置（与 app.py 保持一致）
# ============================================================
DB_CONFIG = {
    'host': '127.0.0.1',
    'port': 3306,
    'user': 'root',
    'password': 'password',           # ← 修改为你的密码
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

            # Step 5-7: 消歧
            if ambiguous_entities:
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
                        gold_labels, predicted_labels)
                       VALUES (%s,%s,%s,%s,%s,%s,%s)""",
                    (
                        sentence_id,
                        round(gold_score.mean().item(), 6),
                        round(partition.mean().item(), 6),
                        round(nll, 6),
                        len(text),
                        json.dumps(labels, ensure_ascii=False),
                        json.dumps(labels, ensure_ascii=False)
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
    # 5-7. 消歧并写入数据库
    # ----------------------------------------------------------

    def _disambiguate_and_save(self, conn, sentence_id, text, entities, ambiguous_entities):
        # 更新实体的 is_ambiguous 标志
        with conn.cursor() as cur:
            for e in ambiguous_entities:
                if 'entity_id' in e:
                    cur.execute(
                        "UPDATE identified_entities SET is_ambiguous=1 WHERE entity_id=%s",
                        (e['entity_id'],)
                    )

        # jieba 分词
        for e in entities:
            jieba.add_word(e['text'])
        words = list(dict.fromkeys(
            w for w in jieba.cut(text, cut_all=False)
            if len(w) > 1 and not w.isdigit()
        ))

        # 保存分词结果
        with conn.cursor() as cur:
            for idx, word in enumerate(words):
                cur.execute(
                    """INSERT INTO text_segmentation
                       (sentence_id, method, word_index, segment)
                       VALUES (%s, %s, %s, %s)""",
                    (sentence_id, 'jieba精确模式', idx, word)
                )

        # HowNet 义原
        words_sememes = []
        for word in words:
            sememes = self._get_word_meanings(word) or [['无义原']]
            words_sememes.append(sememes)

        # BERT 语义向量
        sememe_vectors = self._compute_sememe_vectors(words_sememes)

        # 相似度矩阵 + 写入 network_nodes / network_edges / segment_score
        node_ids = {}  # (word_idx, sememe_idx) -> node_id
        with conn.cursor() as cur:
            for wi, sememes in enumerate(words_sememes):
                for si, sememe in enumerate(sememes):
                    cur.execute(
                        """INSERT INTO network_nodes
                           (sentence_id, word_index, node_index, node_value)
                           VALUES (%s,%s,%s,%s)""",
                        (sentence_id, wi, si, '-'.join(sememe))
                    )
                    node_ids[(wi, si)] = cur.lastrowid

        # 写相似度边
        similarity_matrix = self._compute_similarity_matrix(sememe_vectors, words)
        with conn.cursor() as cur:
            for i in range(len(words_sememes) - 1):
                for j, _ in enumerate(words_sememes[i]):
                    for k, _ in enumerate(words_sememes[i + 1]):
                        sim = similarity_matrix[i][j][k]
                        weight = 1.0 - sim
                        from_id = node_ids.get((i, j))
                        to_id = node_ids.get((i + 1, k))
                        if from_id and to_id:
                            cur.execute(
                                """INSERT INTO network_edges
                                   (sentence_id, from_node_id, to_node_id, weight_value)
                                   VALUES (%s,%s,%s,%s)""",
                                (sentence_id, from_id, to_id, round(weight, 6))
                            )

        # 最短路径消歧 + 写入结果
        best_sememes = self._shortest_path_disambiguation(words_sememes, similarity_matrix, words)
        with conn.cursor() as cur:
            for wi, (word, sememe) in enumerate(zip(words, best_sememes)):
                # 找最短路径长度
                path_len = None
                if wi < len(similarity_matrix):
                    col = best_sememes[wi + 1] if wi + 1 < len(best_sememes) else None
                cur.execute(
                    """INSERT INTO shortest_path
                       (sentence_id, word_index, segment, node_index)
                       VALUES (%s,%s,%s,%s)""",
                    (sentence_id, wi, word,
                     words_sememes[wi].index(sememe) if sememe in words_sememes[wi] else 0)
                )

        # HowNet 查询结果写入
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
                    (eid, e['text'], 1 if sememes else 0,
                     len(sememes),
                     json.dumps(sememes, ensure_ascii=False))
                )

    # ----------------------------------------------------------
    # 工具方法（与 test6.py 相同）
    # ----------------------------------------------------------

    def _compute_sememe_vectors(self, words_sememes):
        sememe_vectors = []
        with torch.no_grad():
            for word_sememes in words_sememes:
                vecs = []
                for sememe in word_sememes:
                    text = ''.join(sememe)
                    enc = self.tokenizer(text, return_tensors='pt').to(self.device)
                    out = self.bert_model(**enc)
                    vecs.append(out.last_hidden_state[:, 0, :][0])
                sememe_vectors.append(vecs)
        return sememe_vectors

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
