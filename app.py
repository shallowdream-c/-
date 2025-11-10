# app.py（离线 embedding + 本地权重）
import os, io, base64, glob, numpy as np
from flask import Flask, request, jsonify, send_from_directory
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image
import torch
import pymysql
import config

app = Flask(__name__, static_folder='static', template_folder='templates')

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# -----------------------------
# 初始化 MTCNN
# -----------------------------
detector = MTCNN(keep_all=False, device=DEVICE)

# -----------------------------
# 加载本地 Facenet 权重
# -----------------------------
WEIGHTS_PATH = 'models\\20180402-114759-vggface2.pt'
state_dict = torch.load(WEIGHTS_PATH, map_location=DEVICE)
state_dict = {k: v for k, v in state_dict.items() if not k.startswith('logits.')}

model = InceptionResnetV1(pretrained=None).eval().to(DEVICE)
model.load_state_dict(state_dict, strict=False)
print("✅ Facenet loaded from local weights")

# -----------------------------
# 离线加载 embeddings
# -----------------------------
EMBED_DIR = config.EMBED_DIR  # embeddings 文件夹
emb_db = {}  # 内存缓存 {student_no: embedding_vector}

for f in glob.glob(os.path.join(EMBED_DIR, '*.npy')):
    student_no = os.path.splitext(os.path.basename(f))[0]
    v = np.load(f).astype(np.float32)
    v = v / np.linalg.norm(v)
    emb_db[student_no] = v
print(f"Loaded {len(emb_db)} embeddings from {EMBED_DIR}")

# -----------------------------
# 工具函数
# -----------------------------
def get_embedding_from_pil(img_pil):
    crop = detector(img_pil)
    if crop is None:
        print("⚠️ No face detected!")
        return None
    print("✅ Face detected, crop shape:", crop.shape)
    with torch.no_grad():
        emb = model(crop.unsqueeze(0).to(DEVICE)).cpu().numpy().reshape(-1)
    emb = emb / np.linalg.norm(emb)
    print("Embedding min/max:", emb.min(), emb.max())
    return emb.astype(np.float32)

def find_match(emb, threshold=0.55):
    best, best_score = None, -1.0
    for student_no, vec in emb_db.items():
        score = float(np.dot(emb, vec))  # cosine similarity
        if score > best_score:
            best, best_score = student_no, score
    if best_score >= threshold:
        return best, best_score
    return None, best_score

def insert_attendance(student_no, confidence, device_id='unknown', status='present'):
    conn = pymysql.connect(**config.DB)
    cur = conn.cursor()
    # 获取 student_id，如果不存在则插入
    cur.execute("SELECT id FROM students WHERE student_no=%s", (student_no,))
    r = cur.fetchone()
    if not r:
        cur.execute("INSERT INTO students (student_no, name) VALUES (%s,%s)", (student_no, student_no))
        conn.commit()
        cur.execute("SELECT id FROM students WHERE student_no=%s", (student_no,))
        r = cur.fetchone()
    student_id = r[0]
    cur.execute("INSERT INTO attendance_records (student_id, status, device_id, confidence) VALUES (%s,%s,%s,%s)",
                (student_id, status, device_id, float(confidence)))
    conn.commit()
    cur.close()
    conn.close()

# -----------------------------
# 路由
# -----------------------------
@app.route('/')
def index():
    return send_from_directory('static', 'recognize_client.html')

@app.route('/recognize', methods=['POST'])
def recognize():
    data = request.json
    img_b64 = data.get('image')
    device_id = data.get('device_id', 'unknown')
    if not img_b64:
        return jsonify({'error':'no image'}), 400
    img_bytes = base64.b64decode(img_b64.split(',')[-1])
    img_pil = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    emb = get_embedding_from_pil(img_pil)
    if emb is None:
        return jsonify({'error':'no face detected'}), 400
    student_no, score = find_match(emb, threshold=0.55)
    if student_no:
        insert_attendance(student_no, score, device_id=device_id)
        return jsonify({'student_no': student_no, 'score': float(score), 'status':'ok'})
    else:
        return jsonify({'student_no': None, 'score': float(score), 'status':'unknown'})

@app.route('/reload_embeddings', methods=['POST'])
def reload_embeddings():
    global emb_db
    emb_db = {}
    for f in glob.glob(os.path.join(EMBED_DIR, '*.npy')):
        student_no = os.path.splitext(os.path.basename(f))[0]
        v = np.load(f).astype(np.float32)
        v = v / np.linalg.norm(v)
        emb_db[student_no] = v
    return {'status':'reloaded', 'count': len(emb_db)}

# -----------------------------
# 启动
# -----------------------------
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
