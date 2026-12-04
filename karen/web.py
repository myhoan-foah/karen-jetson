"""Web Karen, cổng 5002: dùng cam của laptop (qua trình duyệt) + ô chat.

Trên Jetson:
    python karen/web.py

Trên laptop (để trình duyệt cho dùng cam, trang phải mở bằng localhost):
    ssh -N -L 5002:localhost:5002 <tài-khoản>@<địa-chỉ-Jetson>
    rồi mở http://localhost:5002

Web chỉ nghe ở 127.0.0.1 (chính Jetson), nên máy khác trong mạng không xem được
hình cam của bạn; chỉ ai có SSH vào Jetson mới mở được.

Luồng: trình duyệt chụp 1 khung hình (độ phân giải gốc của cam) + câu hỏi
(+ vùng đã chọn) -> POST /api/ask -> brain.Karen -> trả từng mẩu chữ về (NDJSON).
Mỗi khi đủ 1 câu, trình duyệt gửi câu đó tới POST /api/tts -> voice.GiongNoi (Piper) -> WAV
-> phát ra loa laptop. Nhờ vậy Karen bắt đầu nói khi còn đang viết các câu sau.
Nút "Nói": trình duyệt ghi âm mic laptop, tự dừng khi bạn im lặng 1 giây -> POST /api/stt
-> ears.Tai (PhoWhisper) -> chữ -> gửi như câu hỏi gõ tay.
HUD: trình duyệt gửi khung hình nhỏ ~5 lần/giây -> POST /api/detect -> eyes.Mat (YOLO11n)
-> các khung + nhãn, vẽ đè lên hình cam. Bấm vào 1 khung = chọn vật đó để hỏi.
Gọi tên: trình duyệt gửi mic liên tục (PCM 16 kHz, mỗi mẩu 200 ms) -> POST /api/wake -> wake.NgheTen
(model nhỏ chỉ dò chữ "Karen") -> nghe thấy thì trình duyệt tự ghi câu hỏi tiếp theo -> /api/stt như nút Nói.
"""
import argparse
import json
import logging
import os
import sys
import threading

import numpy as np
from flask import Flask, Response, jsonify, render_template, request, stream_with_context

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brain import Karen  # noqa: E402

# Web mặc định dùng bản 2B, vì phải chạy chung với PhoWhisper + Piper trong 7,4 GB RAM (đo 3/12/2026):
#   4B (~5,8 GB): RAM cạn, Ollama đẩy 30% model sang CPU -> nói xong 8-10 s Karen mới bắt đầu trả lời.
#   2B (~4,1 GB): 100% GPU, còn trống ~1 GB -> 3-4 s. Đổi lại 2B hay bịa khi hỏi kiến thức.
# Muốn Karen thông minh hơn mà không cần mic: python karen/web.py --model qwen3.5:4b --no-ears
WEB_MODEL = "qwen3.5:2b"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024   # ảnh gửi lên tối đa 15 MB

karen = None
giong = None              # voice.GiongNoi, hoặc None nếu chạy với --no-voice
tai = None                # ears.Tai, hoặc None nếu chạy với --no-ears
mat = None                # eyes.Mat (YOLO), hoặc None nếu chạy với --no-eyes
nghe_ten = None           # wake.NgheTen, hoặc None nếu chạy với --no-wake / --no-ears
khoa = threading.Lock()   # mỗi lúc chỉ trả lời 1 câu (Jetson chỉ chạy nổi 1 model một lúc)


@app.route("/")
def index():
    return render_template("karen.html", model=karen.model, co_giong=giong is not None,
                           co_tai=tai is not None, co_mat=mat is not None, co_ten=nghe_ten is not None)


@app.post("/api/detect")
def detect():
    """HUD: trường `image` (khung hình nhỏ ~640 px) -> {"vat": [...], "ms": ...} toạ độ tỉ lệ 0..1."""
    if mat is None:
        return jsonify(error="Web đang chạy với --no-eyes"), 400
    try:
        vat, ms = mat.nhin(request.files["image"].read())
    except Exception as e:
        return jsonify(error=f"Không đọc được ảnh: {e}"), 400
    return jsonify(vat=vat, ms=ms)


@app.post("/api/stt")
def stt():
    """Trường `audio` = đoạn ghi âm từ mic laptop -> {"text": "...", "stats": {...}}."""
    if tai is None:
        return jsonify(error="Web đang chạy với --no-ears"), 400
    if "audio" not in request.files:
        return jsonify(error="Thiếu âm thanh"), 400
    try:
        chu, stats = tai.nghe(request.files["audio"].read())
    except Exception as e:   # file hỏng, định dạng lạ...
        return jsonify(error=f"Không đọc được âm thanh: {e}"), 400
    print(f"[nghe] {chu!r} {stats}", flush=True)
    return jsonify(text=chu, stats=stats)


@app.post("/api/wake")
def wake():
    """Thân = PCM int16 16 kHz (~200 ms). Tham số: id (tab), pos (mẫu đầu tiên là mẫu thứ mấy),
    nhay (độ nhạy 1-3), moi=1 (vừa nghỉ nghe -> stream mới). Trả {"hit": null | {"tu", "mau", "ms"}}."""
    if nghe_ten is None:
        return jsonify(error="Web đang chạy với --no-wake"), 400
    a = request.args
    try:
        du_lieu = request.get_data()
        pcm = np.frombuffer(du_lieu[:len(du_lieu) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768
        kq = nghe_ten.nghe(a.get("id", "")[:64], pcm, int(a.get("pos", 0)), int(a.get("nhay", 3)), a.get("moi") == "1")
    except Exception as e:
        return jsonify(error=f"Không đọc được âm thanh: {e}"), 400
    if kq:
        print(f"[gọi tên] {kq}", flush=True)
    return jsonify(hit=kq)


@app.post("/api/tts")
def tts():
    """{"text": "một câu"} -> file WAV. 204 = không có gì để đọc."""
    text = ((request.get_json(silent=True) or {}).get("text") or "")[:1000]
    wav = giong.doc(text) if giong else None
    if not wav:
        return "", 204
    return Response(wav, mimetype="audio/wav")


@app.post("/api/ask")
def ask():
    cau_hoi = (request.form.get("question") or "").strip()
    if not cau_hoi:
        return jsonify(error="Chưa có câu hỏi"), 400
    anh = request.files["image"].read() if "image" in request.files else None
    box = json.loads(request.form["box"]) if request.form.get("box") else None
    tu_giong_noi = request.form.get("from_voice") == "1"
    yolo = None
    if mat is not None and anh is not None and box is None:
        # Hỏi về cả khung hình: cho YOLO nhìn đúng ảnh Qwen sắp nhìn, gửi kèm câu tóm tắt.
        # (Hỏi về 1 vùng đã chọn thì không cần, vì câu hỏi chỉ về vật trong vùng đó.)
        from eyes import tom_tat
        try:
            yolo = tom_tat(mat.nhin(anh)[0]) or None
        except Exception:
            yolo = None

    def tra_tung_manh():
        if not khoa.acquire(timeout=1):
            yield json.dumps({"error": "Karen đang trả lời câu trước, đợi chút nhé."}) + "\n"
            return
        try:
            for goi in karen.hoi_stream(cau_hoi, anh, box, tu_giong_noi, yolo):
                if goi.get("done"):
                    print(f"[hỏi] {cau_hoi!r} box={box} -> {goi['stats']}", flush=True)
                yield json.dumps(goi, ensure_ascii=False) + "\n"
        except Exception as e:   # Ollama tắt, hết RAM...
            yield json.dumps({"error": str(e)}, ensure_ascii=False) + "\n"
        finally:
            khoa.release()

    return Response(stream_with_context(tra_tung_manh()), mimetype="application/x-ndjson")


@app.post("/api/reset")
def reset():
    karen.lich_su.clear()
    return jsonify(ok=True)


def main():
    global karen, giong, tai, mat, nghe_ten
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=WEB_MODEL)
    ap.add_argument("--port", type=int, default=5002)
    ap.add_argument("--speed", type=float, default=1.0, help="tốc độ nói, vd 1.15 = nhanh hơn 15%%")
    ap.add_argument("--no-voice", action="store_true", help="không nạp giọng nói (chỉ chữ)")
    ap.add_argument("--no-ears", action="store_true", help="không nạp PhoWhisper (không nghe mic)")
    ap.add_argument("--no-eyes", action="store_true", help="không nạp YOLO (không có HUD)")
    ap.add_argument("--no-wake", action="store_true", help="không nghe gọi tên 'Karen'")
    ap.add_argument("--yolo-size", type=int, default=480, choices=[320, 480, 640],
                    help="cỡ ảnh YOLO: 640 thấy vật xa tốt hơn nhưng tốn CPU gấp đôi")
    args = ap.parse_args()

    if not args.no_eyes:
        from eyes import Mat
        mat = Mat(size=args.yolo_size)
        print(f"Đã nạp YOLO11n ({args.yolo_size} px, CPU).", flush=True)
    if not args.no_ears:
        from ears import Tai
        tai = Tai()
        print("Đã nạp PhoWhisper (nghe tiếng Việt).", flush=True)
        if not args.no_wake:   # gọi tên xong vẫn cần PhoWhisper chép câu hỏi -> chỉ bật khi có tai
            from wake import NgheTen
            nghe_ten = NgheTen()
            print("Đã nạp model nghe tên 'Karen'.", flush=True)
    if not args.no_voice:
        from voice import GiongNoi
        giong = GiongNoi(speed=args.speed)
        giong.doc("Chào.")              # chạy nháp cho "nóng máy"
        print("Đã nạp giọng nói Piper.", flush=True)

    karen = Karen(model=args.model)
    print("Nạp model vào RAM (lần đầu ~15 giây)...", flush=True)
    karen.hoi("Chào Karen")
    karen.lich_su.clear()
    print(f"Sẵn sàng: http://localhost:{args.port}  (model {args.model})", flush=True)
    # HUD và nghe tên gọi API 5-10 lần/giây: không ghi các dòng đó vào log cho đỡ rối
    logging.getLogger("werkzeug").addFilter(
        lambda r: "/api/detect" not in r.getMessage() and "/api/wake" not in r.getMessage())
    app.run(host="127.0.0.1", port=args.port, threaded=True)


if __name__ == "__main__":
    main()
