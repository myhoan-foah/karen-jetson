"""Bộ não của Karen: nhận (câu hỏi, ảnh) -> trả lời bằng tiếng Việt.

Karen dùng Qwen3.5 (qua Ollama), một model vừa nhìn ảnh vừa hiểu chữ (VLM).
Hàm chính là `hoi_karen(...)`. Nó KHÔNG quan tâm ảnh đến từ đâu (cam laptop, IMX219,
file trên đĩa) hay câu hỏi đến từ đâu (bàn phím hay Whisper sau này).

3 mẹo cho nhanh (đã giải thích khi lên kế hoạch):
  1. think=False      : tắt đoạn "suy nghĩ" dài mà Qwen hay viết trước khi trả lời.
  2. thu nhỏ ảnh      : số token của ảnh tỉ lệ với số pixel -> ảnh nhỏ thì nhanh.
  3. cắt vùng (crop)  : muốn hỏi về một vật thì cắt đúng vật đó từ ảnh GỐC,
                        vừa ít pixel (nhanh) vừa giữ nguyên độ nét (rõ).

Chạy thử:
    python karen/brain.py samples/meo.jpg "Đây là con gì?"
    python karen/brain.py samples/meo.jpg "Mắt nó màu gì?" --crop 0.2,0.1,0.8,0.5
"""
import argparse
import base64
import io
import json
import time

import requests
from PIL import Image, ImageOps

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3.5:4b"
MAX_SIDE = 768          # cạnh dài nhất của ảnh gửi cho Qwen (pixel); xem bench_brain.py
HISTORY_TURNS = 4       # nhớ bao nhiêu lượt hỏi-đáp gần nhất (chỉ nhớ chữ, không nhớ ảnh)

SYSTEM_PROMPT = """Bạn là Karen, trợ lý AI có camera, nói tiếng Việt.
- Khi có ảnh từ camera: trả lời dựa trên những gì THẬT SỰ thấy trong ảnh.
- Khi không có ảnh: trả lời như một trợ lý bình thường bằng hiểu biết của bạn.
- Trả lời ngắn gọn, tự nhiên như nói chuyện: 1-3 câu. Không dùng markdown, không gạch đầu dòng.
- Chỉ dùng tiếng Việt, không chèn từ tiếng Anh (câu trả lời sẽ được đọc to bằng giọng tiếng Việt).
- Không chắc thì nói là không chắc, đừng bịa.
- Nếu ảnh là một vùng được cắt ra, người dùng đang hỏi về đúng vật trong vùng đó."""


# ---------------------------------------------------------------- xử lý ảnh
def mo_anh(nguon):
    """Mở ảnh từ đường dẫn file hoặc từ bytes (ảnh trình duyệt gửi lên) -> ảnh RGB."""
    if isinstance(nguon, (bytes, bytearray)):
        nguon = io.BytesIO(nguon)
    img = Image.open(nguon)
    img = ImageOps.exif_transpose(img)   # xoay đúng chiều nếu ảnh chụp điện thoại có EXIF
    return img.convert("RGB")


def cat_vung(img, box):
    """Cắt vùng box = (x1, y1, x2, y2) với toạ độ TỈ LỆ 0..1 (không phụ thuộc cỡ ảnh).

    Thêm 10% viền mỗi phía để Qwen thấy cả ngữ cảnh xung quanh vật.
    """
    W, H = img.size
    x1, y1, x2, y2 = box
    vx, vy = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
    x1, x2 = max(0.0, x1 - vx), min(1.0, x2 + vx)
    y1, y2 = max(0.0, y1 - vy), min(1.0, y2 + vy)
    return img.crop((int(x1 * W), int(y1 * H), int(x2 * W), int(y2 * H)))


def chuan_bi_anh(img, max_side=MAX_SIDE, box=None):
    """(cắt nếu có box) -> thu nhỏ nếu còn to hơn max_side -> JPEG base64 để gửi Ollama.

    Chỉ THU NHỎ, không bao giờ phóng to: phóng to không thêm chi tiết mà chỉ thêm token.
    """
    if box is not None:
        img = cat_vung(img, box)
    if max_side and max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side), Image.LANCZOS)   # giữ nguyên tỉ lệ khung
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode(), img.size


# ---------------------------------------------------------------- bộ não
class Karen:
    """Giữ lịch sử hội thoại để hỏi nối tiếp được ("còn cái bên trái thì sao?")."""

    def __init__(self, model=MODEL, max_side=MAX_SIDE, think=False, num_predict=300):
        self.model = model
        self.max_side = max_side
        self.think = think
        self.num_predict = num_predict   # trả lời tối đa bao nhiêu token (kể cả phần "suy nghĩ")
        self.lich_su = []     # [{"role": "user"/"assistant", "content": "..."}]

    def _tin_nhan(self, cau_hoi, anh_b64, da_cat, tu_giong_noi=False, yolo=None):
        noi_dung = cau_hoi
        if yolo:
            noi_dung = f"(Máy dò vật thể thấy: {yolo}. Có thể thiếu hoặc sai.) " + noi_dung
        if tu_giong_noi:
            # Không nhắc tên "Karen" ở đây: thử rồi, bản 2B bị lạc đề quay ra tự giới thiệu.
            noi_dung = "(Câu hỏi do máy nghe giọng nói chép lại, có thể sai vài chữ.) " + noi_dung
        if da_cat:
            noi_dung = "(Ảnh dưới đây là vùng tôi vừa chọn.) " + noi_dung
        tin_moi = {"role": "user", "content": noi_dung}
        if anh_b64:
            tin_moi["images"] = [anh_b64]
        return ([{"role": "system", "content": SYSTEM_PROMPT}]
                + self.lich_su[-2 * HISTORY_TURNS:]
                + [tin_moi])

    def hoi_stream(self, cau_hoi, anh=None, box=None, tu_giong_noi=False, yolo=None):
        """Hỏi Karen, trả lời từng mẩu chữ ngay khi Qwen viết ra (đỡ phải chờ).

        anh: đường dẫn / bytes / ảnh PIL, hoặc None nếu chỉ hỏi bằng chữ.
        box: (x1, y1, x2, y2) tỉ lệ 0..1 nếu muốn hỏi về một vùng.
        tu_giong_noi: True nếu câu hỏi do PhoWhisper chép từ giọng nói (có thể sai chữ).
        yolo: câu tóm tắt của eyes.tom_tat (vd "1 con mèo ở giữa"), đưa thêm dữ kiện cho Qwen.
        Sinh ra các dict: {"text": "..."} nhiều lần, cuối cùng {"done": True, "stats": {...}}.
        """
        t0 = time.time()
        anh_b64, co_anh = None, None
        if anh is not None:
            img = anh if isinstance(anh, Image.Image) else mo_anh(anh)
            anh_b64, co_anh = chuan_bi_anh(img, self.max_side, box)

        r = requests.post(OLLAMA_URL, stream=True, timeout=600, json={
            "model": self.model,
            "messages": self._tin_nhan(cau_hoi, anh_b64, box is not None, tu_giong_noi, yolo),
            "think": self.think,
            "stream": True,          # nhận từng mẩu chữ
            "keep_alive": "30m",     # giữ model trong RAM 30 phút -> lần sau khỏi nạp lại
            "options": {
                "num_ctx": 4096,     # độ dài ngữ cảnh tối đa -> bộ nhớ KV cache nhỏ
                "num_predict": self.num_predict,
                "temperature": 0.7, "top_p": 0.8, "top_k": 20,   # Qwen khuyên dùng khi tắt think
            },
        })
        r.raise_for_status()

        tra_loi, t_chu_dau = [], None
        for dong in r.iter_lines():
            if not dong:
                continue
            goi = json.loads(dong)
            if "error" in goi:
                raise RuntimeError(goi["error"])
            manh = goi.get("message", {}).get("content", "")
            if manh:
                if t_chu_dau is None:
                    t_chu_dau = time.time() - t0
                tra_loi.append(manh)
                yield {"text": manh}
            if goi.get("done"):
                stats = {
                    "model": self.model,
                    "yolo": yolo,
                    "anh_gui_di": co_anh,                                   # (rộng, cao) sau khi cắt/thu nhỏ
                    "token_vao": goi.get("prompt_eval_count"),               # câu hỏi + ảnh + lịch sử
                    "token_ra": goi.get("eval_count"),
                    "giay_nap_model": round(goi.get("load_duration", 0) / 1e9, 2),
                    "giay_doc_vao": round(goi.get("prompt_eval_duration", 0) / 1e9, 2),
                    "giay_viet_ra": round(goi.get("eval_duration", 0) / 1e9, 2),
                    "giay_chu_dau_tien": round(t_chu_dau or 0, 2),
                    "giay_tong": round(time.time() - t0, 2),
                }

        cau_tra_loi = "".join(tra_loi).strip()
        self.lich_su += [{"role": "user", "content": cau_hoi},
                         {"role": "assistant", "content": cau_tra_loi}]
        yield {"done": True, "answer": cau_tra_loi, "stats": stats}

    def hoi(self, cau_hoi, anh=None, box=None):
        """Như hoi_stream nhưng đợi xong mới trả về (cau_tra_loi, stats)."""
        for goi in self.hoi_stream(cau_hoi, anh, box):
            if goi.get("done"):
                return goi["answer"], goi["stats"]


def main():
    ap = argparse.ArgumentParser(description="Hỏi Karen về một ảnh")
    ap.add_argument("image", help="đường dẫn ảnh")
    ap.add_argument("question", nargs="?", default="Trước mặt tôi có gì?")
    ap.add_argument("--crop", help="vùng hỏi x1,y1,x2,y2 (tỉ lệ 0..1), ví dụ 0.2,0.1,0.8,0.5")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--max-side", type=int, default=MAX_SIDE)
    args = ap.parse_args()

    karen = Karen(model=args.model, max_side=args.max_side)
    box = tuple(float(v) for v in args.crop.split(",")) if args.crop else None
    for goi in karen.hoi_stream(args.question, args.image, box):
        if "text" in goi:
            print(goi["text"], end="", flush=True)
        else:
            print("\n\n" + json.dumps(goi["stats"], ensure_ascii=False))


if __name__ == "__main__":
    main()
