# 基于 BiLSTM-CRF 与 BERT-最短路径的实体消歧系统

## 项目结构

```
ner_system/
├── app.py                  # Flask 主应用（页面路由 + API 接口）
├── entity_system.py        # 核心系统（模型推理 + 数据库写入）
├── requirements.txt        # Python 依赖
├── templates/
│   ├── index.html          # 主页（输入界面）
│   ├── result.html         # 结果可视化页
│   └── history.html        # 历史记录页
└── BiLSTM_CRF/             # 模型文件（复制过来）
    ├── model.py
    ├── data_processor.py
    └── model.bin
```

## 快速启动

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 导入数据库
```bash
mysql -u root -p < merged_entitydisambiguation.sql
```

### 3. 修改数据库配置
编辑 `app.py` 和 `entity_system.py` 中的 `DB_CONFIG`：
```python
DB_CONFIG = {
    'host': '127.0.0.1',
    'port': 3306,
    'user': 'root',
    'password': '你的密码',
    'database': 'entitydisambiguation',
    ...
}
```

### 4. 设置模型路径（环境变量或直接修改代码）
```bash
# 方式一：环境变量
export MODEL_PATH=BiLSTM_CRF/model.bin
export VOCAB_PATH=data/cluener_public/vocab.pkl
export LABEL_MAP_PATH=data/cluener_public/label_map.json
export BERT_PATH=bert-base-chinese

# 方式二：直接修改 app.py 中的路径
```

### 5. 启动应用
```bash
python app.py
```
访问 http://localhost:5000

---

## API 接口说明

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/analyze` | POST | 分析句子，写入数据库，返回 sentence_id |
| `/api/sentence/<id>` | GET | 获取句子基本信息 |
| `/api/embeddings/<id>` | GET | 获取字嵌入向量 |
| `/api/bilstm/<id>` | GET | 获取 BiLSTM 门值 + 发射分数 |
| `/api/crf_bio/<id>` | GET | 获取 CRF BIO 标签序列 |
| `/api/crf_loss/<id>` | GET | 获取 CRF 损失函数计算结果 |
| `/api/entities/<id>` | GET | 获取识别出的实体列表 |
| `/api/disambiguation/<id>` | GET | 获取消歧结果 |
| `/api/history` | GET | 获取历史记录列表 |

---

## 数据库写入对应关系

| 计算步骤 | 写入的表 |
|---------|---------|
| 输入句子 | `sentences` |
| Embedding 层 | `char_embeddings` |
| BiLSTM 前/后向门值 | `bilstm_outputs` |
| CRF Viterbi 解码 | `crf_bio_sequences` |
| CRF 损失函数 | `crf_loss` |
| 实体提取 | `identified_entities` |
| jieba 分词 | `text_segmentation` |
| HowNet 义原 | `hownet_queries` |
| 语义网络图 | `network_nodes`, `network_edges` |
| 最短路径消歧 | `shortest_path` |
