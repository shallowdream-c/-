# train_embeddings_mtcnn.py
import os, glob, numpy as np, torch
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image
import config
import pymysql

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# -----------------------------
# 使用本地权重加载 Facenet
# -----------------------------
WEIGHTS_PATH = 'models\\20180402-114759-vggface2.pt'
state_dict = torch.load(WEIGHTS_PATH, map_location=DEVICE)
state_dict = {k: v for k, v in state_dict.items() if not k.startswith('logits.')}
model = InceptionResnetV1(pretrained=None).eval().to(DEVICE)
model.load_state_dict(state_dict, strict=False)

# -----------------------------
# 初始化 MTCNN
# -----------------------------
detector = MTCNN(keep_all=False, device=DEVICE)

# -----------------------------
# 工具函数
# -----------------------------
def compute_embedding(img_path):
    img = Image.open(img_path).convert('RGB')
    crop = detector(img)
    if crop is None:
        print(f"⚠️ No face detected in {img_path}, skipped")
        return None
    with torch.no_grad():
        emb = model(crop.unsqueeze(0).to(DEVICE)).cpu().numpy().reshape(-1)
    emb = emb / np.linalg.norm(emb)
    return emb.astype(np.float32)

def save_embedding_npy(student_no, emb, out_dir='embeddings'):
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    np.save(os.path.join(out_dir, f"{student_no}.npy"), emb)

def save_embedding_db(student_no, emb):
    conn = pymysql.connect(**config.DB)
    cur = conn.cursor()
    # 确保 student 存在
    cur.execute("SELECT id FROM students WHERE student_no=%s", (student_no,))
    r = cur.fetchone()
    if r is None:
        cur.execute("INSERT INTO students (student_no, name) VALUES (%s,%s)", (student_no, student_no))
        conn.commit()
        cur.execute("SELECT id FROM students WHERE student_no=%s", (student_no,))
        r = cur.fetchone()
    student_id = r[0]
    emb_blob = emb.tobytes()
    cur.execute("INSERT INTO face_embeddings (student_id, embedding) VALUES (%s,%s)", (student_id, emb_blob))
    conn.commit()
    cur.close()
    conn.close()

def process_all(dataset_root='dataset'):
    persons = [d for d in os.listdir(dataset_root) if os.path.isdir(os.path.join(dataset_root,d))]
    for p in persons:
        imgs = glob.glob(os.path.join(dataset_root, p, '*.jpg'))
        if not imgs:
            continue
        embs = []
        for im in imgs:
            e = compute_embedding(im)
            if e is not None:
                embs.append(e)
        if not embs:
            print(f"No valid faces for {p}, skipped")
            continue
        embs = np.stack(embs, axis=0)
        mean_emb = embs.mean(axis=0)
        mean_emb = mean_emb / np.linalg.norm(mean_emb)
        save_embedding_npy(p, mean_emb)
        save_embedding_db(p, mean_emb)
        print(f"Processed {p}: {len(embs)} valid images -> embeddings/{p}.npy and DB")

# -----------------------------
# 主函数
# -----------------------------
if __name__ == '__main__':
    process_all()
