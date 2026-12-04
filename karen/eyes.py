"""Mắt nhanh của Karen: YOLO11n (80 loại vật COCO) chạy bằng ONNX Runtime trên CPU.

Vì sao CPU + ONNX (đo 3/12/2026, xem README):
  - Không cần nạp PyTorch (PyTorch + CUDA tốn thêm 1-2 GB RAM, máy không còn chỗ).
  - GPU để dành cho Qwen. Cả tiến trình YOLO chỉ ~140 MB RAM.
  - Cỡ 480, 3 luồng CPU: ~70-80 ms/khung, đủ cho HUD ~5 khung/giây.

Model ONNX xuất từ models/yolo11n.pt (chỉ làm 1 lần, cần ultralytics):
    cd models && python -c "from ultralytics import YOLO; YOLO('yolo11n.pt').export(format='onnx', imgsz=480, simplify=True, opset=17)"
    (rồi đổi tên yolo11n.onnx -> yolo11n_480.onnx)

Chạy thử:
    python karen/eyes.py data/oxford-iiit-pet/images/Abyssinian_170.jpg
"""
import argparse
import io
import os
import threading
import time

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

ort.set_default_logger_severity(3)   # tắt cảnh báo "GPU device discovery failed" (vô hại)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 80 lớp COCO theo đúng thứ tự của YOLO, kèm loại từ ("con", "cái"...) để đếm cho tự nhiên: "2 con mèo".
TEN_VN = [
    "người", "chiếc xe đạp", "chiếc ô tô", "chiếc xe máy", "chiếc máy bay", "chiếc xe buýt", "đoàn tàu",
    "chiếc xe tải", "chiếc thuyền", "đèn giao thông", "trụ cứu hoả", "biển dừng", "đồng hồ đỗ xe",
    "ghế băng", "con chim", "con mèo", "con chó", "con ngựa", "con cừu", "con bò", "con voi", "con gấu",
    "con ngựa vằn", "con hươu cao cổ", "ba lô", "cái ô", "túi xách", "cà vạt", "va li", "đĩa ném",
    "ván trượt tuyết", "ván trượt tuyết đơn", "quả bóng", "con diều", "gậy bóng chày", "găng bóng chày",
    "ván trượt", "ván lướt sóng", "vợt tennis", "cái chai", "ly rượu", "cái cốc", "cái nĩa", "con dao",
    "cái thìa", "cái bát", "quả chuối", "quả táo", "bánh mì kẹp", "quả cam", "súp lơ xanh", "củ cà rốt",
    "bánh mì xúc xích", "bánh pizza", "bánh donut", "bánh ngọt", "cái ghế", "ghế sofa", "chậu cây",
    "cái giường", "cái bàn", "bồn cầu", "ti vi", "laptop", "chuột máy tính", "điều khiển", "bàn phím",
    "điện thoại", "lò vi sóng", "lò nướng", "máy nướng bánh mì", "bồn rửa", "tủ lạnh", "quyển sách",
    "đồng hồ", "lọ hoa", "cái kéo", "gấu bông", "máy sấy tóc", "bàn chải đánh răng",
]
LOAI_TU = ("con ", "chiếc ", "cái ", "quả ", "củ ", "đoàn ", "quyển ")


def ten_ngan(ten):
    """'con mèo' -> 'mèo' (nhãn ngắn để vẽ trên HUD)."""
    for lt in LOAI_TU:
        if ten.startswith(lt):
            return ten[len(lt):]
    return ten


def nms(boxes, scores, iou_max):
    """Non-Maximum Suppression: trong các khung chồng lên nhau (IoU > iou_max), chỉ giữ khung điểm cao nhất.

    IoU = diện tích phần giao / diện tích phần hợp của 2 khung (0 = rời nhau, 1 = trùng khít).
    """
    x1, y1, x2, y2 = boxes.T
    area = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        giao = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = giao / (area[i] + area[order[1:]] - giao + 1e-9)
        order = order[1:][iou <= iou_max]
    return keep


class Mat:
    def __init__(self, size=480, threads=3, conf=0.4, iou=0.5):
        path = os.path.join(ROOT, f"models/yolo11n_{size}.onnx")
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads     # chừa CPU cho PhoWhisper và Piper
        self.sess = ort.InferenceSession(path, opt, providers=["CPUExecutionProvider"])
        self.size, self.conf, self.iou = size, conf, iou
        self.khoa = threading.Lock()

    def _letterbox(self, img):
        """Thu nhỏ giữ nguyên tỉ lệ rồi đệm viền xám cho vuông size×size (như lúc YOLO được train)."""
        W, H = img.size
        s = self.size / max(W, H)
        w, h = round(W * s), round(H * s)
        nen = Image.new("RGB", (self.size, self.size), (114, 114, 114))
        dx, dy = (self.size - w) // 2, (self.size - h) // 2
        nen.paste(img.resize((w, h), Image.BILINEAR), (dx, dy))
        x = np.asarray(nen, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0   # (1, 3, size, size)
        return x, s, dx, dy

    def nhin(self, anh):
        """anh: ảnh PIL, bytes JPEG hoặc đường dẫn -> (danh sách vật, ms).

        Mỗi vật: {"ten": "con mèo", "nhan": "mèo", "conf": 0.87, "box": [x1, y1, x2, y2]} với toạ độ
        tỉ lệ 0..1 của ảnh gốc (giống toạ độ vùng chọn trên web).
        """
        t0 = time.time()
        if not isinstance(anh, Image.Image):
            anh = Image.open(io.BytesIO(anh) if isinstance(anh, (bytes, bytearray)) else anh)
            anh = ImageOps.exif_transpose(anh)
        anh = anh.convert("RGB")
        W, H = anh.size
        x, s, dx, dy = self._letterbox(anh)
        with self.khoa:
            out = self.sess.run(None, {"images": x})[0][0].T     # (N ô dự đoán, 4 toạ độ + 80 điểm lớp)

        diem = out[:, 4:]
        lop = diem.argmax(1)
        conf = diem[np.arange(len(lop)), lop]
        giu = conf > self.conf
        out, lop, conf = out[giu], lop[giu], conf[giu]
        cx, cy, w, h = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)

        vat = []
        for c in np.unique(lop):                                   # NMS riêng cho từng lớp
            idx = np.where(lop == c)[0]
            for i in np.array(idx)[nms(boxes[idx], conf[idx], self.iou)]:
                x1, y1, x2, y2 = boxes[i]
                # bỏ phần đệm, chia lại tỉ lệ -> toạ độ trên ảnh gốc -> chia W, H thành 0..1
                b = [(x1 - dx) / s / W, (y1 - dy) / s / H, (x2 - dx) / s / W, (y2 - dy) / s / H]
                b = [round(float(min(max(v, 0.0), 1.0)), 4) for v in b]
                ten = TEN_VN[int(c)]
                vat.append({"ten": ten, "nhan": ten_ngan(ten), "conf": round(float(conf[i]), 2), "box": b})
        vat.sort(key=lambda v: -v["conf"])
        return vat, round((time.time() - t0) * 1000)


def tom_tat(vat):
    """Danh sách vật -> 1 câu tiếng Việt cho Qwen, vd '1 con mèo ở giữa, 2 người (bên trái, ở giữa)'."""
    if not vat:
        return ""

    def vi_tri(b):
        cx = (b[0] + b[2]) / 2
        return "bên trái" if cx < 0.33 else "bên phải" if cx > 0.67 else "ở giữa"

    nhom = {}
    for v in sorted(vat, key=lambda v: v["box"][0] + v["box"][2]):      # liệt kê từ trái sang phải
        nhom.setdefault(v["ten"], []).append(vi_tri(v["box"]))
    phan = []
    for ten, ds in nhom.items():
        if len(ds) == 1:
            phan.append(f"1 {ten} {ds[0]}")
        else:
            phan.append(f"{len(ds)} {ten} ({', '.join(ds)})")
    return ", ".join(phan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--size", type=int, default=480)
    args = ap.parse_args()
    mat = Mat(args.size)
    mat.nhin(args.image)                       # chạy nháp
    vat, ms = mat.nhin(args.image)
    for v in vat:
        print(v)
    print(f"{ms} ms | tóm tắt: {tom_tat(vat)}")


if __name__ == "__main__":
    main()
