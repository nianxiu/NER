#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
实体消歧系统 - Flask Web应用（含用户/管理双端 + 登录认证 + CRUD）
"""

from flask import Flask, render_template, request, jsonify, session
from functools import wraps
import pymysql
import json
import hashlib
import traceback

app = Flask(__name__)
app.secret_key = 'ner-disambig-secret-2024'

DB_CONFIG = {
    'host': '127.0.0.1',
    'port': 3306,
    'user': 'root',
    'password': '0000',
    'database': 'entitydisambiguation',
    'charset': 'utf8mb4',
    'cursorclass': pymysql.cursors.DictCursor
}

def get_db():
    return pymysql.connect(**DB_CONFIG)

def sha256(s):
    return hashlib.sha256(s.encode()).hexdigest()

def login_required(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if 'user_id' not in session:
            if request.path.startswith('/api/'):
                return jsonify({'error': '请先登录', 'redirect': '/login'}), 401
            return render_template('login.html')
        return f(*args, **kwargs)
    return wrapper

def admin_required(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if 'user_id' not in session:
            if request.path.startswith('/api/'):
                return jsonify({'error': '请先登录', 'redirect': '/login'}), 401
            return render_template('login.html')
        if session.get('role') != 'admin':
            if request.path.startswith('/api/'):
                return jsonify({'error': '权限不足'}), 403
            return jsonify({'error': '权限不足'}), 403
        return f(*args, **kwargs)
    return wrapper

# 页面路由
@app.route('/login')
def login_page():
    return render_template('login.html')

@app.route('/')
@login_required
def index():
    if session.get('role') == 'admin':
        return render_template('admin.html')
    return render_template('index.html')

@app.route('/result/<int:sentence_id>')
@login_required
def result(sentence_id):
    return render_template('result.html', sentence_id=sentence_id)

@app.route('/history')
@login_required
def history():
    return render_template('history.html')

@app.route('/admin')
@admin_required
def admin():
    return render_template('admin.html')

# 认证API
@app.route('/api/login', methods=['POST'])
def api_login():
    data = request.get_json()
    username = data.get('username','').strip()
    password = data.get('password','')
    if not username or not password:
        return jsonify({'error': '用户名和密码不能为空'}), 400
    conn = get_db()
    try:
        with conn.cursor() as cur:

            cur.execute(
                "SELECT user_id,username,role,is_active FROM users WHERE username=%s AND password=%s",
                (username, sha256(password))
            )
            user = cur.fetchone()
        if not user:
            return jsonify({'error': '用户名或密码错误'}), 401
        if not user['is_active']:
            return jsonify({'error': '账号已被禁用'}), 403
        session['user_id']  = user['user_id']
        session['username'] = user['username']
        session['role']     = user['role']
        return jsonify({'role': user['role'], 'username': user['username']})
    finally:
        conn.close()

@app.route('/api/logout', methods=['POST'])
def api_logout():
    session.clear()
    return jsonify({'ok': True})

@app.route('/api/me', methods=['GET'])
def api_me():
    if 'user_id' not in session:
        return jsonify({'logged_in': False})
    return jsonify({'logged_in':True,'user_id':session['user_id'],'username':session['username'],'role':session['role']})

# 分析接口
@app.route('/api/analyze', methods=['POST'])
@login_required
def analyze():
    data = request.get_json()
    sentence = data.get('sentence','').strip()
    if not sentence:
        return jsonify({'error': '句子不能为空'}), 400
    try:
        from entity_system import EntityDisambiguationSystem
        import os
        system = EntityDisambiguationSystem(
            model_path=os.environ.get('MODEL_PATH','BiLSTM_CRF/model.bin'),
            vocab_path=os.environ.get('VOCAB_PATH','data/cluener_public/vocab.pkl'),
            label_map_path=os.environ.get('LABEL_MAP_PATH','data/cluener_public/label_map.json'),
            bert_model_path=os.environ.get('BERT_PATH','bert-base-chinese'),
            debug=False
        )
        result = system.process_and_save(sentence)
        return jsonify({'sentence_id': result['sentence_id'], 'status': 'ok'})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

# 原有查询接口（加登录保护）
@app.route('/api/sentence/<int:sid>', methods=['GET'])
@login_required
def get_sentence(sid):
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM sentences WHERE sentence_id=%s",(sid,))
            row = cur.fetchone()
        return jsonify(row or {})
    finally:
        conn.close()

@app.route('/api/embeddings/<int:sid>', methods=['GET'])
@login_required
def get_embeddings(sid):
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT position_index,`character`,vocab_id,char_embedding FROM char_embeddings WHERE sentence_id=%s ORDER BY position_index",(sid,))
            rows = cur.fetchall()
            for r in rows:
                if isinstance(r['char_embedding'],str): r['char_embedding']=json.loads(r['char_embedding'])
        return jsonify(rows)
    finally:
        conn.close()

@app.route('/api/bilstm/<int:sid>', methods=['GET'])
@login_required
def get_bilstm(sid):
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT time_step,`character`,input_gate_forward,forget_gate_forward,cell_gate_forward,output_gate_forward,input_gate_backward,forget_gate_backward,cell_gate_backward,output_gate_backward,emission_scores FROM bilstm_outputs WHERE sentence_id=%s ORDER BY time_step",(sid,))
            rows = cur.fetchall()
            for r in rows:
                if isinstance(r['emission_scores'],str): r['emission_scores']=json.loads(r['emission_scores'])
        return jsonify(rows)
    finally:
        conn.close()

@app.route('/api/crf_bio/<int:sid>', methods=['GET'])
@login_required
def get_crf_bio(sid):
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT char_index,`character`,bio_label,label_id,confidence FROM crf_bio_sequences WHERE sentence_id=%s ORDER BY char_index",(sid,))
            rows = cur.fetchall()
        return jsonify(rows)
    finally:
        conn.close()

@app.route('/api/crf_loss/<int:sid>', methods=['GET'])
@login_required
def get_crf_loss(sid):
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT gold_score,partition_function,negative_log_likelihood,sequence_length,predicted_labels FROM crf_loss WHERE sentence_id=%s",(sid,))
            row = cur.fetchone()
            if row:
                if isinstance(row.get('predicted_labels'),str):
                    row['predicted_labels']=json.loads(row['predicted_labels'])
        return jsonify(row or {})
    finally:
        conn.close()

@app.route('/api/entities/<int:sid>', methods=['GET'])
@login_required
def get_entities(sid):
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT entity_id,entity_text,entity_label,start_position,end_position,is_ambiguous FROM identified_entities WHERE sentence_id=%s ORDER BY start_position",(sid,))
            rows = cur.fetchall()
        return jsonify(rows)
    finally:
        conn.close()

@app.route('/api/disambiguation/<int:sid>', methods=['GET'])
@login_required
def get_disambiguation(sid):
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM ambiguous WHERE sentence_id=%s",(sid,))
            ambiguous = cur.fetchall()
            cur.execute("SELECT ss.*,a.segment AS amb_segment,r.segment AS ref_segment,a.method AS method FROM segment_score ss LEFT JOIN ambiguous a ON ss.ambiguous_id=a.ambiguous_id LEFT JOIN reference r ON ss.reference_id=r.reference_id WHERE ss.sentence_id=%s",(sid,))
            scores = cur.fetchall()
            cur.execute("SELECT * FROM shortest_path WHERE sentence_id=%s ORDER BY word_index",(sid,))
            paths = cur.fetchall()
            cur.execute("SELECT hq.word,hq.sense_count,hq.all_sememes FROM hownet_queries hq JOIN identified_entities ie ON hq.entity_id=ie.entity_id WHERE ie.sentence_id=%s",(sid,))
            hownet = cur.fetchall()
            for h in hownet:
                if isinstance(h.get('all_sememes'),str): h['all_sememes']=json.loads(h['all_sememes'])
            cur.execute("SELECT method,segment FROM text_segmentation WHERE sentence_id=%s ORDER BY method",(sid,))
            text_seg = cur.fetchall()
            cur.execute("SELECT word_index,segment FROM best_segmentation WHERE sentence_id=%s ORDER BY word_index",(sid,))
            best_seg = cur.fetchall()
            cur.execute("SELECT reference_id,segment FROM reference WHERE sentence_id=%s",(sid,))
            reference = cur.fetchall()
            cur.execute("SELECT node_id,word_index,node_index,node_value FROM network_nodes WHERE sentence_id=%s ORDER BY word_index,node_index",(sid,))
            network_nodes = cur.fetchall()
            cur.execute("SELECT from_node_id,to_node_id,weight_value FROM network_edges WHERE sentence_id=%s",(sid,))
            network_edges = cur.fetchall()
            total_path_len = None
            cur.execute("SELECT shortest_path_length FROM shortest_path WHERE sentence_id=%s AND word_index=0 LIMIT 1",(sid,))
            row = cur.fetchone()
            if row and row.get('shortest_path_length') is not None:
                total_path_len = row['shortest_path_length']
        return jsonify({
            'ambiguous':ambiguous,'scores':scores,'shortest_paths':paths,'hownet':hownet,
            'text_segmentation':text_seg,'best_segmentation':best_seg,'reference':reference,
            'network_nodes':network_nodes,'network_edges':network_edges,
            'total_path_length':total_path_len
        })
    except Exception as e:
        print(f'获取消歧数据失败 (sid={sid}): {e}')
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

@app.route('/api/bert_vectors/<int:sid>', methods=['GET'])
@login_required
def get_bert_vectors(sid):
    """获取 BERT 中间向量（input_vector, output_vector 等），可选 node_id 限制"""
    node_id = request.args.get('node_id', type=int)
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT nn.node_id,nn.word_index,nn.node_index,nn.node_value FROM network_nodes nn WHERE nn.sentence_id=%s ORDER BY nn.node_id LIMIT 20",(sid,))
            nodes = cur.fetchall()
            if not nodes:
                return jsonify({'nodes':[],'input_vectors':[],'output_vectors':[]})
            node_ids = [n['node_id'] for n in nodes]
            if node_id is not None:
                node_ids = [n for n in node_ids if n == node_id]
            placeholders = ','.join(['%s']*len(node_ids)) if node_ids else '0'
            cur.execute(f"SELECT * FROM input_vector WHERE token_id IN ({placeholders})", tuple(node_ids))
            inp = cur.fetchall()
            cur.execute(f"SELECT * FROM output_vector WHERE token_id IN ({placeholders})", tuple(node_ids))
            out = cur.fetchall()
            for r in inp:
                for k in ('token_embedding','position_embedding','segment_embedding','embedding_vector'):
                    if isinstance(r.get(k),str): r[k]=json.loads(r[k])
            for r in out:
                if isinstance(r.get('embedding_vector'),str): r['embedding_vector']=json.loads(r['embedding_vector'])
        return jsonify({'nodes':nodes,'input_vectors':inp,'output_vectors':out})
    finally:
        conn.close()

@app.route('/api/history', methods=['GET'])
@login_required
def get_history():
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT s.sentence_id,s.sentence,s.sentence_length,COUNT(DISTINCT ie.entity_id) AS entity_count,COUNT(DISTINCT a.ambiguous_id) AS ambiguous_count FROM sentences s LEFT JOIN identified_entities ie ON s.sentence_id=ie.sentence_id LEFT JOIN ambiguous a ON s.sentence_id=a.sentence_id GROUP BY s.sentence_id ORDER BY s.sentence_id DESC LIMIT 50")
            rows = cur.fetchall()
        return jsonify(rows)
    finally:
        conn.close()

@app.route('/api/crf_viterbi/<int:sid>', methods=['GET'])
@login_required
def get_crf_viterbi(sid):
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT time_step,`character`,viterbi_scores,best_previous_tags,predicted_tag FROM crf_computations WHERE sentence_id=%s ORDER BY time_step",(sid,))
            rows = cur.fetchall()
            for r in rows:
                for k in ('viterbi_scores','best_previous_tags'):
                    if isinstance(r.get(k),str): r[k]=json.loads(r[k])
        return jsonify(rows)
    finally:
        conn.close()

# ============================================================
# 管理端 CRUD API
# ============================================================

@app.route('/api/admin/stats', methods=['GET'])
@admin_required
def admin_stats():
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS c FROM sentences"); sentences=cur.fetchone()['c']
            cur.execute("SELECT COUNT(*) AS c FROM identified_entities"); entities=cur.fetchone()['c']
            cur.execute("SELECT COUNT(*) AS c FROM identified_entities WHERE is_ambiguous=1"); ambiguous=cur.fetchone()['c']
            cur.execute("SELECT COUNT(*) AS c FROM users"); users=cur.fetchone()['c']
            cur.execute("SELECT entity_label,COUNT(*) AS cnt FROM identified_entities GROUP BY entity_label ORDER BY cnt DESC LIMIT 8")
            label_dist = cur.fetchall()
        return jsonify({'sentences':sentences,'entities':entities,'ambiguous':ambiguous,'users':users,'label_dist':label_dist})
    finally:
        conn.close()

# 句子 CRUD
@app.route('/api/admin/sentences', methods=['GET'])
@admin_required
def admin_sentences():
    page=int(request.args.get('page',1)); size=int(request.args.get('size',20)); kw=request.args.get('kw','').strip()
    offset=(page-1)*size
    conn = get_db()
    try:
        with conn.cursor() as cur:
            if kw:
                cur.execute("SELECT COUNT(*) AS total FROM sentences WHERE sentence LIKE %s",(f'%{kw}%',)); total=cur.fetchone()['total']
                cur.execute("SELECT s.sentence_id,s.sentence,s.sentence_length,COUNT(DISTINCT ie.entity_id) AS entity_count,COUNT(DISTINCT a.ambiguous_id) AS ambiguous_count FROM sentences s LEFT JOIN identified_entities ie ON s.sentence_id=ie.sentence_id LEFT JOIN ambiguous a ON s.sentence_id=a.sentence_id WHERE s.sentence LIKE %s GROUP BY s.sentence_id ORDER BY s.sentence_id DESC LIMIT %s OFFSET %s",(f'%{kw}%',size,offset))
            else:
                cur.execute("SELECT COUNT(*) AS total FROM sentences"); total=cur.fetchone()['total']
                cur.execute("SELECT s.sentence_id,s.sentence,s.sentence_length,COUNT(DISTINCT ie.entity_id) AS entity_count,COUNT(DISTINCT a.ambiguous_id) AS ambiguous_count FROM sentences s LEFT JOIN identified_entities ie ON s.sentence_id=ie.sentence_id LEFT JOIN ambiguous a ON s.sentence_id=a.sentence_id GROUP BY s.sentence_id ORDER BY s.sentence_id DESC LIMIT %s OFFSET %s",(size,offset))
            rows=cur.fetchall()
        return jsonify({'total':total,'page':page,'size':size,'data':rows})
    finally:
        conn.close()

@app.route('/api/admin/sentences/<int:sid>', methods=['PUT'])
@admin_required
def admin_update_sentence(sid):
    data=request.get_json(); new_s=data.get('sentence','').strip()
    if not new_s: return jsonify({'error':'句子不能为空'}),400
    conn=get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("UPDATE sentences SET sentence=%s,sentence_length=%s WHERE sentence_id=%s",(new_s,len(new_s),sid))
        conn.commit(); return jsonify({'ok':True})
    finally:
        conn.close()

@app.route('/api/admin/sentences/<int:sid>', methods=['DELETE'])
@admin_required
def admin_delete_sentence(sid):
    conn=get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM sentences WHERE sentence_id=%s",(sid,))
        conn.commit(); return jsonify({'ok':True})
    finally:
        conn.close()

# 实体 CRUD
@app.route('/api/admin/entities', methods=['GET'])
@admin_required
def admin_entities():
    page=int(request.args.get('page',1)); size=int(request.args.get('size',20))
    kw=request.args.get('kw','').strip(); label=request.args.get('label','').strip()
    offset=(page-1)*size
    conn=get_db()
    try:
        with conn.cursor() as cur:
            conds,params=[],[]
            if kw: conds.append("ie.entity_text LIKE %s"); params.append(f'%{kw}%')
            if label: conds.append("ie.entity_label=%s"); params.append(label)
            where=('WHERE '+' AND '.join(conds)) if conds else ''
            cur.execute(f"SELECT COUNT(*) AS total FROM identified_entities ie {where}",params); total=cur.fetchone()['total']
            cur.execute(f"SELECT ie.entity_id,ie.sentence_id,s.sentence,ie.entity_text,ie.entity_label,ie.start_position,ie.end_position,ie.is_ambiguous FROM identified_entities ie JOIN sentences s ON ie.sentence_id=s.sentence_id {where} ORDER BY ie.entity_id DESC LIMIT %s OFFSET %s",params+[size,offset])
            rows=cur.fetchall()
        return jsonify({'total':total,'page':page,'size':size,'data':rows})
    finally:
        conn.close()

@app.route('/api/admin/entities/<int:eid>', methods=['PUT'])
@admin_required
def admin_update_entity(eid):
    data=request.get_json(); conn=get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("UPDATE identified_entities SET entity_text=%s,entity_label=%s,is_ambiguous=%s WHERE entity_id=%s",(data.get('entity_text'),data.get('entity_label'),data.get('is_ambiguous',0),eid))
        conn.commit(); return jsonify({'ok':True})
    finally:
        conn.close()

@app.route('/api/admin/entities/<int:eid>', methods=['DELETE'])
@admin_required
def admin_delete_entity(eid):
    conn=get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM identified_entities WHERE entity_id=%s",(eid,))
        conn.commit(); return jsonify({'ok':True})
    finally:
        conn.close()

# 消歧结果 CRUD
@app.route('/api/admin/disambig', methods=['GET'])
@admin_required
def admin_disambig():
    page=int(request.args.get('page',1)); size=int(request.args.get('size',20)); offset=(page-1)*size
    conn=get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS total FROM shortest_path"); total=cur.fetchone()['total']
            cur.execute("SELECT sp.path_id,sp.sentence_id,s.sentence,sp.word_index,sp.segment,sp.shortest_path_length,sp.node_index FROM shortest_path sp JOIN sentences s ON sp.sentence_id=s.sentence_id ORDER BY sp.path_id DESC LIMIT %s OFFSET %s",(size,offset))
            rows=cur.fetchall()
        return jsonify({'total':total,'page':page,'size':size,'data':rows})
    finally:
        conn.close()

@app.route('/api/admin/disambig/<int:pid>', methods=['PUT'])
@admin_required
def admin_update_disambig(pid):
    data=request.get_json(); conn=get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("UPDATE shortest_path SET node_index=%s WHERE path_id=%s",(data.get('node_index',0),pid))
        conn.commit(); return jsonify({'ok':True})
    finally:
        conn.close()

@app.route('/api/admin/disambig/<int:pid>', methods=['DELETE'])
@admin_required
def admin_delete_disambig(pid):
    conn=get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM shortest_path WHERE path_id=%s",(pid,))
        conn.commit(); return jsonify({'ok':True})
    finally:
        conn.close()

# 用户 CRUD
@app.route('/api/admin/users', methods=['GET'])
@admin_required
def admin_users():
    conn=get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT user_id,username,role,created_at,is_active FROM users ORDER BY user_id DESC")
            rows=cur.fetchall()
            for r in rows:
                if hasattr(r.get('created_at'),'isoformat'): r['created_at']=r['created_at'].isoformat()
        return jsonify(rows)
    finally:
        conn.close()

@app.route('/api/admin/users', methods=['POST'])
@admin_required
def admin_create_user():
    data=request.get_json(); username=data.get('username','').strip(); password=data.get('password','').strip(); role=data.get('role','user')
    if not username or not password: return jsonify({'error':'用户名和密码不能为空'}),400
    if role not in ('user','admin'): return jsonify({'error':'角色无效'}),400
    conn=get_db()
    try:
        with conn.cursor() as cur:
            try:
                cur.execute("INSERT INTO users (username,password,role) VALUES (%s,%s,%s)",(username,sha256(password),role))
                conn.commit(); return jsonify({'ok':True,'user_id':cur.lastrowid})
            except pymysql.err.IntegrityError:
                return jsonify({'error':'用户名已存在'}),409
    finally:
        conn.close()

@app.route('/api/admin/users/<int:uid>', methods=['PUT'])
@admin_required
def admin_update_user(uid):
    data=request.get_json(); conn=get_db()
    try:
        with conn.cursor() as cur:
            fields,params=[],[]
            if data.get('password'): fields.append("password=%s"); params.append(sha256(data['password']))
            if data.get('role') in ('user','admin'): fields.append("role=%s"); params.append(data['role'])
            if 'is_active' in data: fields.append("is_active=%s"); params.append(int(data['is_active']))
            if not fields: return jsonify({'error':'无修改内容'}),400
            params.append(uid)
            cur.execute(f"UPDATE users SET {','.join(fields)} WHERE user_id=%s",params)
        conn.commit(); return jsonify({'ok':True})
    finally:
        conn.close()

@app.route('/api/admin/users/<int:uid>', methods=['DELETE'])
@admin_required
def admin_delete_user(uid):
    if uid==session.get('user_id'): return jsonify({'error':'不能删除自己'}),400
    conn=get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM users WHERE user_id=%s",(uid,))
        conn.commit(); return jsonify({'ok':True})
    finally:
        conn.close()

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
