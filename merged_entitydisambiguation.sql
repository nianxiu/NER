-- ============================================================
-- 合并数据库：基于BiLSTM-CRF模型与BERT-最短路径算法的实体消歧系统
-- 数据库名：entitydisambiguation
-- 合并来源：shiyan.sql (ner_visualization) + 113.sql (entitydisambiguation)
-- 修改说明：
--   1. texts 表 → 输入句子表，字段统一使用 sentence_id，新增 sentence_length
--   2. word_embeddings 表 → 字嵌入表，明确包含字符、位置索引、嵌入向量
--   3. bilstm_outputs 表 → 将 text_id 改为 sentence_id
--   4. 保留 113.sql 中的消歧相关表并统一外键引用
-- ============================================================

/*!40101 SET @OLD_CHARACTER_SET_CLIENT=@@CHARACTER_SET_CLIENT */;
/*!40101 SET NAMES utf8 */;
/*!50503 SET NAMES utf8mb4 */;
/*!40103 SET @OLD_TIME_ZONE=@@TIME_ZONE */;
/*!40103 SET TIME_ZONE='+00:00' */;
/*!40014 SET @OLD_FOREIGN_KEY_CHECKS=@@FOREIGN_KEY_CHECKS, FOREIGN_KEY_CHECKS=0 */;
/*!40101 SET @OLD_SQL_MODE=@@SQL_MODE, SQL_MODE='NO_AUTO_VALUE_ON_ZERO' */;
/*!40111 SET @OLD_SQL_NOTES=@@SQL_NOTES, SQL_NOTES=0 */;

-- ============================================================
-- 1. 输入句子表（原 texts 表，合并后统一命名 sentences）
--    sentence_id：句子唯一标识
--    sentence：句子内容
--    sentence_length：句子字符数
-- ============================================================
DROP TABLE IF EXISTS `sentences`;
CREATE TABLE IF NOT EXISTS `sentences` (
  `sentence_id`     INT          NOT NULL AUTO_INCREMENT COMMENT '句子ID',
  `sentence`        VARCHAR(512) NOT NULL                COMMENT '原始输入句子内容',
  `sentence_length` INT          DEFAULT NULL            COMMENT '句子字符数（字级别长度）',
  PRIMARY KEY (`sentence_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
  COMMENT='输入句子表：存储待处理的原始句子';


-- ============================================================
-- 2. 字嵌入表
--    embedding_id：主键
--    sentence_id：所属句子（外键 → sentences）
--    position_index：字符在句中的位置（从0开始）
--    character：当前字符
--    vocab_id：字符在词表中的ID
--    char_embedding：字嵌入向量（128维，JSON存储）
-- ============================================================
DROP TABLE IF EXISTS `char_embeddings`;
CREATE TABLE IF NOT EXISTS `char_embeddings` (
  `embedding_id`   INT          NOT NULL AUTO_INCREMENT COMMENT '字嵌入ID',
  `sentence_id`    INT          NOT NULL                COMMENT '所属句子ID',
  `position_index` INT          NOT NULL                COMMENT '字符在句中的位置索引（从0开始）',
  `character`      VARCHAR(10)  NOT NULL                COMMENT '字符本身',
  `vocab_id`       INT          DEFAULT NULL            COMMENT '字符在词表（vocab）中的ID',
  `char_embedding` JSON         NOT NULL                COMMENT '字嵌入向量（128维浮点数列表）',
  PRIMARY KEY (`embedding_id`),
  KEY `idx_sentence_position` (`sentence_id`, `position_index`),
  CONSTRAINT `fk_char_embeddings_sentences`
    FOREIGN KEY (`sentence_id`) REFERENCES `sentences` (`sentence_id`) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
  COMMENT='字嵌入表：存储每个字符的嵌入向量（对应Embedding层输出）';


-- ============================================================
-- 3. BiLSTM输出表
--    bilstm_id：主键
--    sentence_id：所属句子（外键，原 text_id 改为 sentence_id）
--    time_step：时间步（对应字符位置索引）
--    character：当前字符
--    前/后向四个门的均值（标量，便于可视化）
--    前/后向细胞状态、隐藏状态（JSON向量）
--    拼接后的双向隐藏状态（JSON向量）
--    emission_scores：发射分数（JSON：{标签: 分数}）
-- ============================================================
DROP TABLE IF EXISTS `bilstm_outputs`;
CREATE TABLE IF NOT EXISTS `bilstm_outputs` (
  `bilstm_id`              INT         NOT NULL AUTO_INCREMENT COMMENT 'BiLSTM输出ID',
  `sentence_id`            INT         NOT NULL                COMMENT '所属句子ID',
  `time_step`              INT         NOT NULL                COMMENT '时间步（对应字符位置，从0开始）',
  `character`              VARCHAR(10) NOT NULL                COMMENT '当前时间步对应字符',
  -- 前向LSTM各门均值（标量，用于可视化）
  `input_gate_forward`     FLOAT       DEFAULT NULL            COMMENT '前向输入门均值 i_t',
  `forget_gate_forward`    FLOAT       DEFAULT NULL            COMMENT '前向遗忘门均值 f_t',
  `cell_gate_forward`      FLOAT       DEFAULT NULL            COMMENT '前向候选记忆门均值 g_t',
  `output_gate_forward`    FLOAT       DEFAULT NULL            COMMENT '前向输出门均值 o_t',
  -- 后向LSTM各门均值（标量）
  `input_gate_backward`    FLOAT       DEFAULT NULL            COMMENT '后向输入门均值',
  `forget_gate_backward`   FLOAT       DEFAULT NULL            COMMENT '后向遗忘门均值',
  `cell_gate_backward`     FLOAT       DEFAULT NULL            COMMENT '后向候选记忆门均值',
  `output_gate_backward`   FLOAT       DEFAULT NULL            COMMENT '后向输出门均值',
  -- 前向向量（JSON存储完整向量）
  `cell_state_forward`     JSON        DEFAULT NULL            COMMENT '前向细胞状态 C_t（向量）',
  `hidden_state_forward`   JSON        DEFAULT NULL            COMMENT '前向隐藏状态 h_t（向量）',
  -- 后向向量
  `cell_state_backward`    JSON        DEFAULT NULL            COMMENT '后向细胞状态（向量）',
  `hidden_state_backward`  JSON        DEFAULT NULL            COMMENT '后向隐藏状态（向量）',
  -- 双向拼接
  `concatenated_hidden`    JSON        DEFAULT NULL            COMMENT '前向+后向拼接的隐藏状态（向量）',
  -- CRF发射分数
  `emission_scores`        JSON        NOT NULL                COMMENT '所有BIO标签的发射分数 {标签: 分数}',
  PRIMARY KEY (`bilstm_id`),
  KEY `idx_sentence_timestep` (`sentence_id`, `time_step`),
  CONSTRAINT `fk_bilstm_outputs_sentences`
    FOREIGN KEY (`sentence_id`) REFERENCES `sentences` (`sentence_id`) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
  COMMENT='BiLSTM输出表：存储每个时间步的BiLSTM计算结果（对应论文公式1-6）';


-- ============================================================
-- 4. CRF BIO序列表（每字符的BIO标签预测结果）
-- ============================================================
DROP TABLE IF EXISTS `crf_bio_sequences`;
CREATE TABLE IF NOT EXISTS `crf_bio_sequences` (
  `bio_seq_id`  INT         NOT NULL AUTO_INCREMENT COMMENT 'BIO序列记录ID',
  `sentence_id` INT         NOT NULL                COMMENT '所属句子ID',
  `char_index`  INT         NOT NULL                COMMENT '字符在句中的位置索引（从0开始）',
  `character`   VARCHAR(10) NOT NULL                COMMENT '字符本身',
  `bio_label`   VARCHAR(20) NOT NULL                COMMENT 'CRF预测的BIO标签（如B-name, I-name, O）',
  `label_id`    INT         DEFAULT NULL            COMMENT '标签在label_map中的ID',
  `confidence`  FLOAT       DEFAULT NULL            COMMENT '该标签的置信度（来自发射分数归一化）',
  PRIMARY KEY (`bio_seq_id`),
  KEY `idx_sentence_char` (`sentence_id`, `char_index`),
  CONSTRAINT `fk_crf_bio_sentences`
    FOREIGN KEY (`sentence_id`) REFERENCES `sentences` (`sentence_id`) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
  COMMENT='CRF BIO序列表：存储每个字符经Viterbi解码后的BIO标签';


-- ============================================================
-- 5. CRF Viterbi解码过程表
-- ============================================================
DROP TABLE IF EXISTS `crf_computations`;
CREATE TABLE IF NOT EXISTS `crf_computations` (
  `crf_comp_id`         INT         NOT NULL AUTO_INCREMENT COMMENT 'CRF计算记录ID',
  `sentence_id`         INT         NOT NULL                COMMENT '所属句子ID',
  `time_step`           INT         NOT NULL                COMMENT '时间步',
  `character`           VARCHAR(10) NOT NULL                COMMENT '当前字符',
  `viterbi_scores`      JSON        NOT NULL                COMMENT '各标签的Viterbi累计分数 {标签: 分数}',
  `best_previous_tags`  JSON        NOT NULL                COMMENT '各标签的最优前驱标签 {标签: 前驱标签}',
  `transition_scores`   JSON        DEFAULT NULL            COMMENT '转移分数矩阵 {from_tag: {to_tag: score}}',
  `predicted_tag`       VARCHAR(20) DEFAULT NULL            COMMENT '该位置Viterbi预测的标签',
  `predicted_tag_id`    INT         DEFAULT NULL            COMMENT '预测标签ID',
  PRIMARY KEY (`crf_comp_id`),
  KEY `idx_crf_sentence_time` (`sentence_id`, `time_step`),
  CONSTRAINT `fk_crf_comp_sentences`
    FOREIGN KEY (`sentence_id`) REFERENCES `sentences` (`sentence_id`) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
  COMMENT='CRF Viterbi计算过程表：存储每时间步的动态规划计算（对应论文公式7）';


-- ============================================================
-- 6. CRF损失函数表
-- ============================================================
DROP TABLE IF EXISTS `crf_loss`;
CREATE TABLE IF NOT EXISTS `crf_loss` (
  `loss_id`                INT  NOT NULL AUTO_INCREMENT COMMENT '损失记录ID',
  `sentence_id`            INT  NOT NULL                COMMENT '所属句子ID',
  `gold_score`             FLOAT DEFAULT NULL           COMMENT '真实路径得分 score(X,y)',
  `partition_function`     FLOAT DEFAULT NULL           COMMENT '配分函数（所有路径log_sum_exp）',
  `negative_log_likelihood` FLOAT DEFAULT NULL          COMMENT 'NLL损失 = partition_function - gold_score',
  `sequence_length`        INT  DEFAULT NULL            COMMENT '序列长度',
  `gold_labels`            JSON DEFAULT NULL            COMMENT '真实BIO标签序列',
  `predicted_labels`       JSON DEFAULT NULL            COMMENT 'Viterbi预测BIO标签序列',
  PRIMARY KEY (`loss_id`),
  UNIQUE KEY `uk_sentence` (`sentence_id`),
  CONSTRAINT `fk_crf_loss_sentences`
    FOREIGN KEY (`sentence_id`) REFERENCES `sentences` (`sentence_id`) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
  COMMENT='CRF损失函数表：存储损失函数计算结果（对应论文LossFunction公式）';


-- ============================================================
-- 7. 实体识别结果表（从BIO标签中抽取的实体）
-- ============================================================
DROP TABLE IF EXISTS `identified_entities`;
CREATE TABLE IF NOT EXISTS `identified_entities` (
  `entity_id`      INT          NOT NULL AUTO_INCREMENT COMMENT '实体ID',
  `sentence_id`    INT          NOT NULL                COMMENT '所属句子ID',
  `entity_text`    VARCHAR(255) NOT NULL                COMMENT '实体文本内容',
  `entity_label`   VARCHAR(50)  NOT NULL                COMMENT '实体类型（如name, company, address等）',
  `start_position` INT          NOT NULL                COMMENT '实体在句中的起始字符位置',
  `end_position`   INT          NOT NULL                COMMENT '实体在句中的结束字符位置',
  `is_ambiguous`   TINYINT(1)   DEFAULT 0               COMMENT '是否为歧义实体（0=非歧义, 1=歧义）',
  PRIMARY KEY (`entity_id`),
  KEY `idx_entity_sentence_label` (`sentence_id`, `entity_label`),
  CONSTRAINT `fk_entities_sentences`
    FOREIGN KEY (`sentence_id`) REFERENCES `sentences` (`sentence_id`) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
  COMMENT='实体识别结果表：存储从BIO标签序列中提取的实体';


-- ============================================================
-- 8. 文本分词表（jieba分词结果，用于消歧上下文）
-- ============================================================
DROP TABLE IF EXISTS `text_segmentation`;
CREATE TABLE IF NOT EXISTS `text_segmentation` (
  `segment_id`   INT         NOT NULL AUTO_INCREMENT COMMENT '分词记录ID',
  `sentence_id`  INT         DEFAULT NULL            COMMENT '所属句子ID',
  `method`       VARCHAR(50) DEFAULT NULL            COMMENT '分词方法（如jieba精确模式）',
  `word_index`   INT         DEFAULT NULL            COMMENT '分词结果中的词序号',
  `segment`      VARCHAR(50) DEFAULT NULL            COMMENT '分词单个结果（词项）',
  PRIMARY KEY (`segment_id`),
  KEY `idx_seg_sentence` (`sentence_id`),
  CONSTRAINT `fk_text_seg_sentences`
    FOREIGN KEY (`sentence_id`) REFERENCES `sentences` (`sentence_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
  COMMENT='文本分词表：存储jieba对原始句子的分词结果（用于消歧步骤）';


-- ============================================================
-- 9. 歧义词项表
-- ============================================================
DROP TABLE IF EXISTS `ambiguous`;
CREATE TABLE IF NOT EXISTS `ambiguous` (
  `ambiguous_id` INT         NOT NULL AUTO_INCREMENT COMMENT '歧义词项ID',
  `segment_id`   INT         NOT NULL DEFAULT 0      COMMENT '关联分词ID',
  `sentence_id`  INT         DEFAULT NULL            COMMENT '所属句子ID',
  `method`       VARCHAR(50) DEFAULT NULL            COMMENT '分词方法',
  `segment`      VARCHAR(50) DEFAULT NULL            COMMENT '歧义词项内容',
  PRIMARY KEY (`ambiguous_id`) USING BTREE,
  KEY `fk_ambiguous_sentences` (`sentence_id`),
  CONSTRAINT `fk_ambiguous_sentences`
    FOREIGN KEY (`sentence_id`) REFERENCES `sentences` (`sentence_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
  COMMENT='歧义词项表：存储从实体中检测出的歧义词';


-- ============================================================
-- 10. 参考词项表（消歧的上下文参考词）
-- ============================================================
DROP TABLE IF EXISTS `reference`;
CREATE TABLE IF NOT EXISTS `reference` (
  `reference_id` INT         NOT NULL AUTO_INCREMENT COMMENT '参考词项ID',
  `segment_id`   INT         NOT NULL DEFAULT 0      COMMENT '关联分词ID',
  `sentence_id`  INT         DEFAULT NULL            COMMENT '所属句子ID',
  `segment`      VARCHAR(50) DEFAULT NULL            COMMENT '参考词项内容',
  PRIMARY KEY (`reference_id`),
  KEY `fk_reference_sentences` (`sentence_id`),
  CONSTRAINT `fk_reference_sentences`
    FOREIGN KEY (`sentence_id`) REFERENCES `sentences` (`sentence_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
  COMMENT='参考词项表：存储消歧时使用的上下文参考词';


-- ============================================================
-- 11. HowNet义原查询表
-- ============================================================
DROP TABLE IF EXISTS `hownet_queries`;
CREATE TABLE IF NOT EXISTS `hownet_queries` (
  `query_id`    INT          NOT NULL AUTO_INCREMENT COMMENT 'HowNet查询记录ID',
  `entity_id`   INT          NOT NULL                COMMENT '关联实体ID',
  `word`        VARCHAR(100) NOT NULL                COMMENT '查询词',
  `word_index`  INT          DEFAULT NULL            COMMENT '词在实体中的位置索引',
  `has_result`  TINYINT(1)   DEFAULT NULL            COMMENT '是否在HowNet中找到义项（0=否, 1=是）',
  `sense_count` INT          DEFAULT NULL            COMMENT '义项数量',
  `all_sememes` JSON         DEFAULT NULL            COMMENT '所有义项的义原列表 [[义原集合1], [义原集合2], ...]',
  `senses_detail` JSON       DEFAULT NULL            COMMENT '详细义项信息 [{word, sememes, definition, en_grammar, zh_grammar}, ...]',
  PRIMARY KEY (`query_id`),
  KEY `idx_entity_word` (`entity_id`, `word_index`),
  CONSTRAINT `fk_hownet_entities`
    FOREIGN KEY (`entity_id`) REFERENCES `identified_entities` (`entity_id`) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
  COMMENT='HowNet义原查询表：存储对每个实体/词项在HowNet中的义原查询结果';


-- ============================================================
-- 12. 义原信息表
-- ============================================================
DROP TABLE IF EXISTS `meanings`;
CREATE TABLE IF NOT EXISTS `meanings` (
  `mean_id`    INT  NOT NULL COMMENT '义原记录ID',
  `segment_id` INT  DEFAULT NULL COMMENT '关联分词ID',
  `sememe`     JSON DEFAULT NULL COMMENT '义原列表（JSON数组）',
  PRIMARY KEY (`mean_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
  COMMENT='义原信息表：存储词项的HowNet义原集合';


-- ============================================================
-- 13. 语义相似度得分表
-- ============================================================
DROP TABLE IF EXISTS `segment_score`;
CREATE TABLE IF NOT EXISTS `segment_score` (
  `score_id`     INT         NOT NULL AUTO_INCREMENT COMMENT '相似度得分记录ID',
  `sentence_id`  INT         NOT NULL DEFAULT 0      COMMENT '所属句子ID',
  `reference_id` INT         DEFAULT NULL            COMMENT '参考词项ID',
  `ambiguous_id` INT         DEFAULT NULL            COMMENT '歧义词项ID',
  `method`       VARCHAR(50) DEFAULT NULL            COMMENT '相似度计算方法（如BERT余弦相似度）',
  `sim_score`    DOUBLE      DEFAULT NULL            COMMENT '参考词项与歧义词项之间的语义相似度',
  `isMax`        CHAR(1)     DEFAULT NULL            COMMENT '是否为该句子中最大相似度（Y/N）',
  PRIMARY KEY (`score_id`),
  KEY `fk_score_reference` (`reference_id`),
  KEY `fk_score_ambiguous` (`ambiguous_id`),
  KEY `fk_score_sentences` (`sentence_id`),
  CONSTRAINT `fk_score_ambiguous`
    FOREIGN KEY (`ambiguous_id`) REFERENCES `ambiguous` (`ambiguous_id`),
  CONSTRAINT `fk_score_sentences`
    FOREIGN KEY (`sentence_id`) REFERENCES `sentences` (`sentence_id`),
  CONSTRAINT `fk_score_reference`
    FOREIGN KEY (`reference_id`) REFERENCES `reference` (`reference_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
  COMMENT='语义相似度得分表：存储义原间BERT余弦相似度（对应论文sim公式）';


-- ============================================================
-- 14. 语义网络节点表（最短路径图节点，即词义节点）
-- ============================================================
DROP TABLE IF EXISTS `network_nodes`;
CREATE TABLE IF NOT EXISTS `network_nodes` (
  `node_id`      INT         NOT NULL AUTO_INCREMENT COMMENT '节点ID',
  `sentence_id`  INT         DEFAULT NULL            COMMENT '所属句子ID',
  `word_index`   INT         DEFAULT NULL            COMMENT '词项在分词结果中的索引',
  `node_index`   INT         DEFAULT NULL            COMMENT '词义索引（该词的第几个义项）',
  `node_value`   VARCHAR(50) DEFAULT NULL            COMMENT '义原内容（用于标识该节点）',
  PRIMARY KEY (`node_id`) USING BTREE,
  KEY `fk_nodes_sentences` (`sentence_id`),
  CONSTRAINT `fk_nodes_sentences`
    FOREIGN KEY (`sentence_id`) REFERENCES `sentences` (`sentence_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
  COMMENT='语义网络节点表：消歧图的节点（每个词义对应一个节点）';


-- ============================================================
-- 15. 语义网络边表（节点间加权边，权重=1-相似度）
-- ============================================================
DROP TABLE IF EXISTS `network_edges`;
CREATE TABLE IF NOT EXISTS `network_edges` (
  `edge_id`      INT    NOT NULL AUTO_INCREMENT COMMENT '边ID',
  `sentence_id`  INT    DEFAULT NULL            COMMENT '所属句子ID',
  `from_node_id` INT    DEFAULT NULL            COMMENT '起始节点ID',
  `to_node_id`   INT    DEFAULT NULL            COMMENT '目标节点ID',
  `weight_value` DOUBLE DEFAULT NULL            COMMENT '边权重（= 1 - 语义相似度）',
  PRIMARY KEY (`edge_id`),
  KEY `fk_edges_sentence` (`sentence_id`),
  CONSTRAINT `fk_edges_sentence`
    FOREIGN KEY (`sentence_id`) REFERENCES `sentences` (`sentence_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
  COMMENT='语义网络边表：存储消歧图中的边及其权重（用于Dijkstra最短路径）';


-- ============================================================
-- 16. 最短路径结果表（消歧结果）
-- ============================================================
DROP TABLE IF EXISTS `shortest_path`;
CREATE TABLE IF NOT EXISTS `shortest_path` (
  `path_id`             INT         NOT NULL AUTO_INCREMENT COMMENT '路径记录ID',
  `sentence_id`         INT         DEFAULT NULL            COMMENT '所属句子ID',
  `word_index`          INT         DEFAULT NULL            COMMENT '对应词项的位置索引',
  `segment`             VARCHAR(50) DEFAULT NULL            COMMENT '词项内容',
  `shortest_path_length` DOUBLE     DEFAULT NULL            COMMENT '到该词义节点的最短路径长度',
  `node_index`          INT         DEFAULT NULL            COMMENT '消歧选定的义项索引',
  PRIMARY KEY (`path_id`),
  KEY `fk_path_sentences` (`sentence_id`),
  CONSTRAINT `fk_path_sentences`
    FOREIGN KEY (`sentence_id`) REFERENCES `sentences` (`sentence_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
  COMMENT='最短路径结果表：存储Dijkstra算法的消歧结果（对应论文最短路径消歧公式）';


-- ============================================================
-- 17. BERT输入向量表（Token Embedding + Position + Segment）
-- ============================================================
DROP TABLE IF EXISTS `input_vector`;
CREATE TABLE IF NOT EXISTS `input_vector` (
  `input_vec_id`       INT  NOT NULL AUTO_INCREMENT COMMENT '输入向量ID',
  `token_id`           INT  DEFAULT NULL            COMMENT '关联的网络节点ID（词义节点）',
  `token_embedding`    BLOB                         COMMENT 'Token嵌入向量（二进制）',
  `position_embedding` BLOB                         COMMENT 'Position嵌入向量（二进制）',
  `segment_embedding`  BLOB                         COMMENT 'Segment嵌入向量（二进制）',
  `embedding_vector`   BLOB                         COMMENT 'BERT最终输入向量（三者相加）',
  `embed_dim`          INT  DEFAULT NULL            COMMENT '嵌入维度（768）',
  PRIMARY KEY (`input_vec_id`) USING BTREE,
  KEY `fk_input_vec_nodes` (`token_id`),
  CONSTRAINT `fk_input_vec_nodes`
    FOREIGN KEY (`token_id`) REFERENCES `network_nodes` (`node_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
  COMMENT='BERT输入向量表：存储BERT的输入层三种嵌入（用于消歧模块）';


-- ============================================================
-- 18. 注意力头信息表
-- ============================================================
DROP TABLE IF EXISTS `attention_heads`;
CREATE TABLE IF NOT EXISTS `attention_heads` (
  `head_id`     INT NOT NULL AUTO_INCREMENT COMMENT '注意力头ID',
  `layer_index` INT DEFAULT NULL            COMMENT 'Transformer层索引',
  `head_index`  INT DEFAULT NULL            COMMENT '该层中的头索引',
  `head_size`   INT DEFAULT NULL            COMMENT '每个头的维度（768/12=64）',
  `total_heads` INT DEFAULT NULL            COMMENT '该层总头数（12）',
  PRIMARY KEY (`head_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
  COMMENT='注意力头信息表：存储BERT多头注意力的头配置信息';


-- ============================================================
-- 19. 单头注意力输出表（Q/K/V及单头输出）
-- ============================================================
DROP TABLE IF EXISTS `singlehead_attention_outputs`;
CREATE TABLE IF NOT EXISTS `singlehead_attention_outputs` (
  `single_output_id`   INT    NOT NULL AUTO_INCREMENT COMMENT '单头注意力输出ID',
  `token_id`           INT    DEFAULT NULL            COMMENT '关联网络节点ID',
  `layer_index`        INT    DEFAULT NULL            COMMENT 'Transformer层索引',
  `head_index`         INT    DEFAULT NULL            COMMENT '注意力头索引',
  `vector_dim`         INT    DEFAULT NULL            COMMENT '向量维度（64）',
  `query_vector`       BLOB                           COMMENT 'Query向量 Q',
  `key_vector`         BLOB                           COMMENT 'Key向量 K',
  `att_score`          DOUBLE DEFAULT NULL            COMMENT '注意力分数（QK^T/√d_k 的softmax结果）',
  `value_vector`       BLOB                           COMMENT 'Value向量 V',
  `embedding_vector`   BLOB                           COMMENT '单头注意力输出（Attention(Q,K,V)）',
  PRIMARY KEY (`single_output_id`) USING BTREE,
  KEY `fk_single_att_nodes` (`token_id`),
  CONSTRAINT `fk_single_att_nodes`
    FOREIGN KEY (`token_id`) REFERENCES `network_nodes` (`node_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
  COMMENT='单头注意力输出表：存储每个头的QKV计算过程';


-- ============================================================
-- 20. 多头注意力输出表（拼接结果）
-- ============================================================
DROP TABLE IF EXISTS `multihead_attention_outputs`;
CREATE TABLE IF NOT EXISTS `multihead_attention_outputs` (
  `multi_output_id`  INT  NOT NULL AUTO_INCREMENT COMMENT '多头注意力输出ID',
  `token_id`         INT  DEFAULT NULL            COMMENT '关联网络节点ID',
  `layer_index`      INT  DEFAULT NULL            COMMENT 'Transformer层索引',
  `vector_dim`       INT  DEFAULT NULL            COMMENT '拼接后向量维度（768）',
  `embedding_vector` BLOB                         COMMENT '多头拼接后的最终输出向量',
  `total_heads`      INT  DEFAULT NULL            COMMENT '总头数（12）',
  PRIMARY KEY (`multi_output_id`) USING BTREE,
  KEY `fk_multi_att_nodes` (`token_id`),
  CONSTRAINT `fk_multi_att_nodes`
    FOREIGN KEY (`token_id`) REFERENCES `network_nodes` (`node_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
  COMMENT='多头注意力输出表：存储多头注意力拼接后的输出（对应BERT Self-Attention）';


-- ============================================================
-- 21. BERT输出向量表
-- ============================================================
DROP TABLE IF EXISTS `output_vector`;
CREATE TABLE IF NOT EXISTS `output_vector` (
  `output_vec_id`   INT  NOT NULL AUTO_INCREMENT COMMENT '输出向量ID',
  `token_id`        INT  DEFAULT NULL            COMMENT '关联网络节点ID',
  `embedding_dim`   INT  DEFAULT NULL            COMMENT '输出向量维度（768）',
  `embedding_vector` BLOB                        COMMENT 'BERT最终输出向量（[CLS]用于语义相似度计算）',
  PRIMARY KEY (`output_vec_id`) USING BTREE,
  KEY `fk_output_vec_nodes` (`token_id`),
  CONSTRAINT `fk_output_vec_nodes`
    FOREIGN KEY (`token_id`) REFERENCES `network_nodes` (`node_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
  COMMENT='BERT输出向量表：存储BERT编码后的语义向量（用于余弦相似度计算）';


-- ============================================================
-- 最优分词表（对应 best_segmentation）
-- ============================================================
DROP TABLE IF EXISTS `best_segmentation`;
CREATE TABLE IF NOT EXISTS `best_segmentation` (
  `segment_id`  INT         NOT NULL AUTO_INCREMENT COMMENT '最优分词记录ID',
  `sentence_id` INT         DEFAULT NULL            COMMENT '所属句子ID',
  `word_index`  INT         DEFAULT NULL            COMMENT '词在分词结果中的序号',
  `segment`     VARCHAR(50) DEFAULT NULL            COMMENT '分词结果（词项）',
  PRIMARY KEY (`segment_id`) USING BTREE,
  KEY `fk_best_seg_sentences` (`sentence_id`),
  CONSTRAINT `fk_best_seg_sentences`
    FOREIGN KEY (`sentence_id`) REFERENCES `sentences` (`sentence_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
  COMMENT='最优分词表：存储经歧义消解后确定的最优分词方案';


/*!40103 SET TIME_ZONE=IFNULL(@OLD_TIME_ZONE, 'system') */;
/*!40101 SET SQL_MODE=IFNULL(@OLD_SQL_MODE, '') */;
/*!40014 SET FOREIGN_KEY_CHECKS=IFNULL(@OLD_FOREIGN_KEY_CHECKS, 1) */;
/*!40101 SET CHARACTER_SET_CLIENT=@OLD_CHARACTER_SET_CLIENT */;
/*!40111 SET SQL_NOTES=IFNULL(@OLD_SQL_NOTES, 1) */;
