"""Giọng nói của Karen: chữ -> âm thanh WAV, bằng Piper (chạy trên CPU, không cần mạng).

Piper đổi chữ thành "âm vị" (espeak-ng, tiếng Việt), rồi một mạng nơ-ron nhỏ (VITS, file .onnx)
biến dãy âm vị thành sóng âm. File WAV trả về được trình duyệt phát ra loa laptop.

Chạy thử (tạo file outputs/karen_giong.wav để nghe):
    python karen/voice.py
    python karen/voice.py "Xin chào, mình là Karen." --speed 1.15
"""
import argparse
import io
import os
import re
import threading
import time
import wave

import onnxruntime

onnxruntime.set_default_logger_severity(3)   # tắt cảnh báo "GPU device discovery failed" (vô hại)
from piper import PiperVoice, SynthesisConfig  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOICE_DIR = os.path.join(ROOT, "models/piper")
VOICE = "vi_VN-vais1000-medium"
# Chỉ dùng giọng này: nó được train với Piper bản mới nên hiểu ký hiệu 6 thanh điệu (2, 4, 5, 6, ɜ...).
# Hai giọng cũ vi_VN-25hours_single-low và vi_VN-vivos-x_low (Piper 0.2) không có các ký hiệu đó
# trong bảng âm vị -> đọc mất dấu, nên đã bỏ.


def lam_sach(text):
    """Bỏ ký tự đọc lên nghe kỳ (markdown, emoji...), giữ chữ, số và dấu câu."""
    text = re.sub(r"[*_#`>|~\[\]{}]", " ", text)
    text = re.sub(r"[^\w\s.,!?;:%()\"'/-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


class GiongNoi:
    def __init__(self, voice=VOICE, speed=1.0):
        self.voice = PiperVoice.load(os.path.join(VOICE_DIR, voice + ".onnx"))
        self.cfg = SynthesisConfig(length_scale=1.0 / speed)   # length_scale nhỏ = nói nhanh
        self.khoa = threading.Lock()                         # mỗi lúc đọc 1 câu

    def doc(self, text):
        """Chữ -> bytes của file WAV. Trả None nếu không còn gì để đọc."""
        text = lam_sach(text)
        if not re.search(r"\w", text):
            return None
        buf = io.BytesIO()
        with self.khoa, wave.open(buf, "wb") as wav:
            self.voice.synthesize_wav(text, wav, syn_config=self.cfg)
        return buf.getvalue()


def do_dai_giay(wav_bytes):
    with wave.open(io.BytesIO(wav_bytes)) as w:
        return w.getnframes() / w.getframerate()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?", default=(
        "Chào bạn, mình là Karen. Trước mặt bạn có một con mèo màu xám đang đứng trên hàng rào gỗ, "
        "phía sau là chiếc xe đạp màu cam. Hôm nay là ngày 3 tháng 12, có 2 người trong phòng."))
    ap.add_argument("--voice", default=VOICE)
    ap.add_argument("--speed", type=float, default=1.0)
    args = ap.parse_args()

    os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
    t0 = time.time()
    g = GiongNoi(args.voice, args.speed)
    t_nap = time.time() - t0
    g.doc("Chào.")                                    # chạy nháp 1 lần cho "nóng máy"
    t0 = time.time()
    wav = g.doc(args.text)
    t_doc = time.time() - t0
    out = os.path.join(ROOT, "outputs/karen_giong.wav")
    with open(out, "wb") as f:
        f.write(wav)
    dai = do_dai_giay(wav)
    print(f"{args.voice}: nạp {t_nap:.1f}s | tạo {dai:.1f}s âm thanh mất {t_doc:.2f}s "
          f"(nhanh gấp {dai / t_doc:.1f} lần thời gian thật) -> {out}")


if __name__ == "__main__":
    main()
