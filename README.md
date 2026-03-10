# 基于 BiLSTM-CRF 与 BERT-最短路径的实体消歧系统

## 项目结构

```
ner_system/
├── app.py                      # Flask 主应用（路由 + API + 权限控制）
├── entity_system.py            # 核心推理系统（模型 + 数据库写入）
├── add_users_table.sql         # 用户表 SQL（首次部署时执行）
├── requirements.txt
├── templates/
│   ├── login.html              # 登录页（用户/管理员双入口）
│   ├── index.html              # 用户端主页（提交句子）
│   ├── result.html             # 用户端结果可视化页
│   ├── history.html            # 用户端历史记录页
│   └── admin.html              # 管理端后台（完整 CRUD）
└── BiLSTM_CRF/                 # 模型文件目录
```

---

## 快速启动

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 导入数据库
```bash
# 主数据库（如尚未导入）
mysql -u root -p < merged_entitydisambiguation.sql

# 用户表（首次部署必须执行！）
mysql -u root -p < add_users_table.sql
```

### 3. 修改 DB_CONFIG 密码
`app.py` 和 `entity_system.py` 中各有一处：
```python
DB_CONFIG = {
    ...
    'password': '你的MySQL密码',
    ...
}
```

### 4. 启动
```bash
python app.py
# 访问 http://localhost:5000
```

---

## 账号说明

| 账号   | 密码       | 角色      | 入口                    |
|--------|-----------|-----------|------------------------|
| admin  | admin123  | 管理员    | 登录页 → 管理员登录 tab  |
| user1  | user123   | 普通用户  | 登录页 → 用户登录 tab    |

> 管理端入口：http://localhost:5000/admin

---

## 权限设计

| 功能                  | 普通用户 | 管理员 |
|----------------------|---------|-------|
| 提交句子、分析         | ✅      | ✅    |
| 查看自己的分析结果      | ✅      | ✅    |
| 历史记录              | ✅      | ✅    |
| 句子记录增删改查        | ❌      | ✅    |
| 实体识别结果增删改查    | ❌      | ✅    |
| 消歧结果增删改查        | ❌      | ✅    |
| 用户账号管理           | ❌      | ✅    |
| 数据仪表盘             | ❌      | ✅    |

---

## API 接口一览

### 认证
| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/login` | POST | 登录，返回角色 |
| `/api/logout` | POST | 退出登录 |
| `/api/me` | GET | 获取当前登录用户信息 |

### 用户端（需登录）
| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/analyze` | POST | 提交句子分析 |
| `/api/sentence/<id>` | GET | 查询句子信息 |
| `/api/bilstm/<id>` | GET | BiLSTM 门值 |
| `/api/crf_bio/<id>` | GET | BIO 标签序列 |
| `/api/crf_loss/<id>` | GET | CRF 损失 |
| `/api/entities/<id>` | GET | 实体列表 |
| `/api/disambiguation/<id>` | GET | 消歧结果 |
| `/api/history` | GET | 历史记录 |

### 管理端（需 admin 角色）
| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/admin/stats` | GET | 统计数据 |
| `/api/admin/sentences` | GET | 分页查询句子 |
| `/api/admin/sentences/<id>` | PUT/DELETE | 修改/删除句子 |
| `/api/admin/entities` | GET | 分页查询实体 |
| `/api/admin/entities/<id>` | PUT/DELETE | 修改/删除实体 |
| `/api/admin/disambig` | GET | 分页查询消歧结果 |
| `/api/admin/disambig/<id>` | PUT/DELETE | 修改/删除消歧结果 |
| `/api/admin/users` | GET/POST | 查询/新建用户 |
| `/api/admin/users/<id>` | PUT/DELETE | 修改/删除用户 |
