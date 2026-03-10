#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
实体消歧系统 - Flask Web应用
提供前端页面 + 后端API接口 + 数据库读写
"""

from flask import Flask, render_template, request, jsonify
import pymysql
import json
import traceback

app = Flask(__name__)

# ============================================================
# 数据库配置（请根据实际情况修改）
# ============================================================
DB_CONFIG = {
    'host': '127.0.0.1',
    'port': 3306,
    'user': 'root',
    'password': 'password',          # ← 修改为你的数据库密码
    'database': 'ner_system',
    'charset': 'utf8mb4',
    'cursorclass': pymysql.cursors.DictCursor
}

def get_db():
    """获取数据库连接"""
    return pymysql.connect(**DB_CONFIG)


# ============================================================
# 页面路由
# ============================================================

@app.route('/')
def index():
    """主页 - 输入句子"""
    return render_template('index.html')

@app.route('/result/<int:sentence_id>')
def result(sentence_id):
    """结果页 - 展示完整分析过程"""
    return render_template('result.html', sentence_id=sentence_id)

@app.route('/history')
def history():
    """历史记录页"""
    return render_template('history.html')


# ============================================================
# API 接口
# ============================================================

@app.route('/api/analyze', methods=['POST'])
def analyze():
    """
    主分析接口：接收句子，调用模型，写入数据库，返回 sentence_id
    """
    data = request.get_json()
    sentence = data.get('sentence', '').strip()
    if not sentence:
        return jsonify({'error': '句子不能为空'}), 400

    try:
        # 动态导入（避免启动时必须加载模型）
        from entity_system import EntityDisambiguationSystem
        import os

        MODEL_PATH     = os.environ.get('MODEL_PATH',     r'BiLSTM_CRF/model.bin')
        VOCAB_PATH     = os.environ.get('VOCAB_PATH',     r'data/cluener_public/vocab.pkl')
        LABEL_MAP_PATH = os.environ.get('LABEL_MAP_PATH', r'data/cluener_public/label_map.json')
        BERT_PATH      = os.environ.get('BERT_PATH',      'bert-base-chinese')

        system = EntityDisambiguationSystem(
            model_path=MODEL_PATH,
            vocab_path=VOCAB_PATH,
            label_map_path=LABEL_MAP_PATH,
            bert_model_path=BERT_PATH,
            debug=False
        )

        result = system.process_and_save(sentence)
        return jsonify({'sentence_id': result['sentence_id'], 'status': 'ok'})

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/sentence/<int:sentence_id>', methods=['GET'])
def get_sentence(sentence_id):
    """获取句子基本信息"""
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM sentences WHERE sentence_id = %s", (sentence_id,)
            )
            row = conn.cursor().fetchone() if False else None
            cur.execute("SELECT * FROM sentences WHERE sentence_id = %s", (sentence_id,))
            row = cur.fetchone()
        return jsonify(row or {})
    finally:
        conn.close()


@app.route('/api/embeddings/<int:sentence_id>', methods=['GET'])
def get_embeddings(sentence_id):
    """获取字嵌入数据"""
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT position_index, `character`, vocab_id,
                          char_embedding
                   FROM char_embeddings
                   WHERE sentence_id = %s
                   ORDER BY position_index""",
                (sentence_id,)
            )
            rows = cur.fetchall()
            # char_embedding 已是 JSON 字符串，解析为列表
            for r in rows:
                if isinstance(r['char_embedding'], str):
                    r['char_embedding'] = json.loads(r['char_embedding'])
        return jsonify(rows)
    finally:
        conn.close()


@app.route('/api/bilstm/<int:sentence_id>', methods=['GET'])
def get_bilstm(sentence_id):
    """获取BiLSTM每个时间步的输出（门值 + 发射分数）"""
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT time_step, `character`,
                          input_gate_forward,  forget_gate_forward,
                          cell_gate_forward,   output_gate_forward,
                          input_gate_backward, forget_gate_backward,
                          cell_gate_backward,  output_gate_backward,
                          emission_scores
                   FROM bilstm_outputs
                   WHERE sentence_id = %s
                   ORDER BY time_step""",
                (sentence_id,)
            )
            rows = cur.fetchall()
            for r in rows:
                if isinstance(r['emission_scores'], str):
                    r['emission_scores'] = json.loads(r['emission_scores'])
        return jsonify(rows)
    finally:
        conn.close()


@app.route('/api/crf_bio/<int:sentence_id>', methods=['GET'])
def get_crf_bio(sentence_id):
    """获取CRF BIO标签序列"""
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT char_index, `character`, bio_label, label_id, confidence
                   FROM crf_bio_sequences
                   WHERE sentence_id = %s
                   ORDER BY char_index""",
                (sentence_id,)
            )
            rows = cur.fetchall()
        return jsonify(rows)
    finally:
        conn.close()


@app.route('/api/crf_loss/<int:sentence_id>', methods=['GET'])
def get_crf_loss(sentence_id):
    """获取CRF损失函数计算结果"""
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT gold_score, partition_function, negative_log_likelihood,
                          sequence_length, gold_labels, predicted_labels
                   FROM crf_loss
                   WHERE sentence_id = %s""",
                (sentence_id,)
            )
            row = cur.fetchone()
            if row:
                for key in ('gold_labels', 'predicted_labels'):
                    if isinstance(row[key], str):
                        row[key] = json.loads(row[key])
        return jsonify(row or {})
    finally:
        conn.close()


@app.route('/api/entities/<int:sentence_id>', methods=['GET'])
def get_entities(sentence_id):
    """获取识别出的实体列表"""
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT entity_id, entity_text, entity_label,
                          start_position, end_position, is_ambiguous
                   FROM identified_entities
                   WHERE sentence_id = %s
                   ORDER BY start_position""",
                (sentence_id,)
            )
            rows = cur.fetchall()
        return jsonify(rows)
    finally:
        conn.close()


@app.route('/api/disambiguation/<int:sentence_id>', methods=['GET'])
def get_disambiguation(sentence_id):
    """获取消歧结果（最短路径）"""
    conn = get_db()
    try:
        with conn.cursor() as cur:
            # 歧义词项
            cur.execute(
                "SELECT * FROM ambiguous WHERE sentence_id = %s", (sentence_id,)
            )
            ambiguous = cur.fetchall()

            # 语义相似度得分
            cur.execute(
                """SELECT ss.*, a.segment AS amb_segment, r.segment AS ref_segment
                   FROM segment_score ss
                   LEFT JOIN ambiguous a ON ss.ambiguous_id = a.ambiguous_id
                   LEFT JOIN reference r ON ss.reference_id = r.reference_id
                   WHERE ss.sentence_id = %s""",
                (sentence_id,)
            )
            scores = cur.fetchall()

            # 最短路径结果
            cur.execute(
                """SELECT * FROM shortest_path
                   WHERE sentence_id = %s ORDER BY word_index""",
                (sentence_id,)
            )
            paths = cur.fetchall()

            # HowNet义原
            cur.execute(
                """SELECT hq.word, hq.sense_count, hq.all_sememes, hq.senses_detail
                   FROM hownet_queries hq
                   JOIN identified_entities ie ON hq.entity_id = ie.entity_id
                   WHERE ie.sentence_id = %s""",
                (sentence_id,)
            )
            hownet = cur.fetchall()
            for h in hownet:
                for key in ('all_sememes', 'senses_detail'):
                    if isinstance(h.get(key), str):
                        h[key] = json.loads(h[key])

        return jsonify({
            'ambiguous': ambiguous,
            'scores': scores,
            'shortest_paths': paths,
            'hownet': hownet
        })
    finally:
        conn.close()


@app.route('/api/history', methods=['GET'])
def get_history():
    """获取历史处理记录"""
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT s.sentence_id, s.sentence, s.sentence_length,
                          COUNT(DISTINCT ie.entity_id) AS entity_count,
                          COUNT(DISTINCT a.ambiguous_id) AS ambiguous_count
                   FROM sentences s
                   LEFT JOIN identified_entities ie ON s.sentence_id = ie.sentence_id
                   LEFT JOIN ambiguous a ON s.sentence_id = a.sentence_id
                   GROUP BY s.sentence_id
                   ORDER BY s.sentence_id DESC
                   LIMIT 50"""
            )
            rows = cur.fetchall()
        return jsonify(rows)
    finally:
        conn.close()


@app.route('/api/crf_viterbi/<int:sentence_id>', methods=['GET'])
def get_crf_viterbi(sentence_id):
    """获取CRF Viterbi解码过程"""
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT time_step, `character`, viterbi_scores,
                          best_previous_tags, predicted_tag
                   FROM crf_computations
                   WHERE sentence_id = %s
                   ORDER BY time_step""",
                (sentence_id,)
            )
            rows = cur.fetchall()
            for r in rows:
                for key in ('viterbi_scores', 'best_previous_tags'):
                    if isinstance(r.get(key), str):
                        r[key] = json.loads(r[key])
        return jsonify(rows)
    finally:
        conn.close()


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
