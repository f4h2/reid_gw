# Service Reid-Qdrant Gateway

Service quản lý Re-identification (Reid) sử dụng Qdrant làm vector database.

## Tính năng

### 1. Quản lý Camera Group
- Tạo nhóm camera (camera group) cho Reid
- Thêm/xóa camera vào/khỏi group
- Xóa camera group
- Liệt kê các camera group

### 2. Đăng ký User
- Đăng ký user với embedding và camera_code
- ID được đánh số tuần tự từ 1 -> N
- User được lưu trong collection của camera group tương ứng

### 3. Truy vấn (Query)
- **Sync Query**: Truy vấn đồng bộ
- **Async Query**: Truy vấn bất đồng bộ với callback
- **Batch Query**: Truy vấn nhiều embedding cùng lúc
- Kết quả được sắp xếp theo prob giảm dần

### 4. Danh sách (List)
- Liệt kê các camera group
- Liệt kê các ID trong camera group
- Lấy thông tin chi tiết của các ID

## Cấu hình

### Environment Variables

| Variable | Default | Mô tả |
|----------|---------|-------|
| VECTOR_DB_HOST | localhost | Qdrant host |
| VECTOR_DB_PORT | 6333 | Qdrant port |
| DIMENSION | 512 | Chiều của embedding vector |
| DISTANCE_METRIC | COSINE | Độ đo khoảng cách (COSINE/DOT/EUCLID) |
| SERVICE_PORT | 7804 | Port của service |
| REDIS_HOST | localhost | Redis host |
| REDIS_PORT | 6379 | Redis port |

## API Documentation

### Camera Group APIs

#### POST /groups/create
Tạo camera group mới
```json
{
    "cameras": ["cam1", "cam2", "cam3"],
    "group_name": "Group A",
    "description": "Nhóm camera khu vực A"
}
```
Response:
```json
{
    "message": "REID-00000000",
    "object": {
        "group_id": 1,
        "cameras": ["cam1", "cam2", "cam3"],
        "collection_name": "REID_GROUP_1",
        "msg": "created"
    }
}
```

#### POST /groups/add_camera
Thêm camera vào group
```json
{
    "group_id": 1,
    "camera_code": "cam4"
}
```

#### POST /groups/remove_camera
Xóa camera khỏi group
```json
{
    "group_id": 1,
    "camera_code": "cam2"
}
```

#### POST /groups/delete
Xóa camera group
```json
{
    "group_id": 1
}
```

#### GET /groups/list
Liệt kê tất cả camera groups

#### POST /groups/info
Lấy thông tin chi tiết của group
```json
{
    "group_id": 1
}
```

---

### User APIs

#### POST /users/register
Đăng ký user mới
```json
{
    "embedding": "<base64_encoded_embedding>",
    "camera_code": "cam1",
    "extra_info": {
        "name": "User Name",
        "other_data": "..."
    }
}
```
Response:
```json
{
    "message": "REID-00000000",
    "object": {
        "user_id": 1,
        "group_id": 1,
        "camera_code": "cam1",
        "msg": "registered"
    }
}
```

#### POST /users/delete
Xóa user
```json
{
    "group_id": 1,
    "user_ids": [1, 2, 3]
}
```

#### POST /users/info
Lấy thông tin user
```json
{
    "group_id": 1,
    "user_ids": [1, 2, 3]
}
```

---

### Query APIs

#### POST /query/sync
Truy vấn đồng bộ
```json
{
    "embedding": "<base64_encoded_embedding>",
    "camera_code": "cam1",
    "top_k": 10,
    "id_track": "track_123",
    "threshold": 0.5
}
```
Response:
```json
{
    "message": "REID-00000000",
    "object": {
        "id_track": "track_123",
        "group_id": 1,
        "results": [
            {
                "user_id": 5,
                "id_track": "track_123",
                "prob": 0.95,
                "extra_info": {...},
                "camera_code": "cam1",
                "group_id": 1
            }
        ],
        "total": 1,
        "msg": "success"
    }
}
```

#### POST /query/async
Truy vấn bất đồng bộ
```json
{
    "embedding": "<base64_encoded_embedding>",
    "camera_code": "cam1",
    "top_k": 10,
    "id_track": "track_123",
    "threshold": 0.5,
    "callback_url": "http://your-server.com/callback"
}
```
Response:
```json
{
    "message": "REID-00000000",
    "object": {
        "task_id": "uuid-xxx-xxx",
        "status": "queued",
        "msg": "Task queued for processing"
    }
}
```

#### GET /query/result/{task_id}
Lấy kết quả của async query

#### POST /query/batch
Truy vấn nhiều embedding cùng lúc
```json
{
    "embeddings": [
        "<base64_embedding_1>",
        "<base64_embedding_2>",
        "<base64_embedding_3>"
    ],
    "camera_code": "cam1",
    "top_k": 10,
    "id_track": "track_123",
    "threshold": 0.5
}
```

---

### List APIs

#### GET /list/groups
Liệt kê tất cả camera groups

#### POST /list/ids
Liệt kê các user ID trong group
```json
{
    "group_id": 1,
    "limit": 100,
    "offset": 0
}
```

#### POST /list/ids/info
Lấy thông tin chi tiết của các user ID
```json
{
    "group_id": 1,
    "user_ids": [1, 2, 3, 4, 5]
}
```

#### GET /list/cameras
Liệt kê tất cả camera và group mapping

#### GET /list/stats
Lấy thống kê hệ thống

---

### Health Check APIs

#### GET /health
Kiểm tra tình trạng service

#### GET /ready
Kiểm tra kết nối Qdrant và Redis

---

## Chạy Service

### Cài đặt môi trường với Conda

```bash
# Tạo môi trường mới
conda create -n reid_gw python=3.10 -y

# Kích hoạt môi trường
conda activate reid_gw

# Cài đặt các thư viện cần thiết
cd src
pip install -r requirements.txt
```

### Local Development

```bash
cd src
python main.py
```

### Docker

```bash
cd docker
docker-compose up -d
```

sudo docker build -f docker/Dockerfile -t icr-g2.icenter.ai/smartvision/prod/reid_qdrant_gw:0.0.12 .
