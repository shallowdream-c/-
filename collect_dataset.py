# collect_dataset.py
import os, cv2, argparse, numpy as np
from mtcnn import MTCNN

detector = MTCNN()

def ensure_dir(p):
    if not os.path.exists(p):
        os.makedirs(p)

def extract_face(img, box, margin=10):
    x,y,w,h = box
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(img.shape[1], x + w + margin)
    y2 = min(img.shape[0], y + h + margin)
    return img[y1:y2, x1:x2]

def main(student_no, name, samples=40, output_root='dataset'):
    outdir = os.path.join(output_root, student_no)
    ensure_dir(outdir)
    cap = cv2.VideoCapture(0)
    count = len([f for f in os.listdir(outdir) if f.lower().endswith('.jpg')])
    print("按 空格 保存一张样本；按 q 退出；目标样本数:", samples)
    while True:
        ret, frame = cap.read()
        if not ret:
            print("无法读取摄像头。")
            break
        display = frame.copy()
        results = detector.detect_faces(frame)
        if results:
            x,y,w,h = results[0]['box']
            cv2.rectangle(display, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(display, f"{student_no} {name} Count:{count}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.imshow("collect", display)
        k = cv2.waitKey(1) & 0xFF
        if k == ord(' '):
            if results:
                face = extract_face(frame, results[0]['box'])
                face = cv2.resize(face, (160,160))
                fname = os.path.join(outdir, f"{count+1}.jpg")
                cv2.imwrite(fname, face)
                print("Saved:", fname)
                count += 1
            else:
                print("未检测到人脸，请调整姿势或光照。")
        elif k == ord('q'):
            break
        if count >= samples:
            print("采集完成。")
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--student_no', required=True)
    parser.add_argument('--name', default='')
    parser.add_argument('--samples', type=int, default=40)
    args = parser.parse_args()
    main(args.student_no, args.name, args.samples)
