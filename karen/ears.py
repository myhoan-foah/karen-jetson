"""Tai của Karen: âm thanh -> chữ tiếng Việt, bằng PhoWhisper-base (VinAI) chạy trên CPU.

Vì sao chạy trên CPU chứ không phải GPU (đo ngày 3/12/2026, xem README):
  - Qwen3.5-4B đã chiếm ~5,7 GB trong 7,4 GB RAM (Jetson dùng chung RAM cho CPU và GPU).
  - PhoWhisper chạy GPU bằng PyTorch tốn thêm ~2,1 GB -> không đủ chỗ.
  - Chạy CPU bằng faster-whisper (CTranslate2, trọng số 8 bit) chỉ tốn ~200 MB, câu ngắn ~1,1 s.

Model đã được chuyển sẵn sang dạng CTranslate2 8 bit (chỉ làm 1 lần):
    ct2-transformers-converter --model vinai/PhoWhisper-base --output_dir models/phowhisper-base-ct2 \
        --quantization int8 --copy_files tokenizer.json preprocessor_config.json

Chạy thử:
    python karen/ears.py outputs/karen_giong.wav
"""
import argparse
import io
import os
import threading
import time

import onnxruntime

onnxruntime.set_default_logger_severity(3)    # tắt cảnh báo GPU vô hại của bộ lọc VAD (chạy ONNX)
from faster_whisper import WhisperModel, decode_audio  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STT_MODEL = os.path.join(ROOT, "models/phowhisper-base-ct2")


class Tai:
    def __init__(self, model_dir=STT_MODEL, threads=6):
        self.model = WhisperModel(model_dir, device="cpu", compute_type="int8", cpu_threads=threads)
        self.khoa = threading.Lock()

    def nghe(self, am_thanh):
        """am_thanh: đường dẫn file hoặc bytes (webm/ogg/mp4/wav do trình duyệt ghi) -> (chữ, stats).

        Trả về chữ rỗng nếu không có tiếng người.
        """
        t0 = time.time()
        if isinstance(am_thanh, (bytes, bytearray)):
            am_thanh = io.BytesIO(am_thanh)
        audio = decode_audio(am_thanh, sampling_rate=16000)   # PyAV giải mã mọi định dạng -> 16 kHz mono
        with self.khoa:
            segs, _ = self.model.transcribe(
                audio,
                language="vi",
                beam_size=1,                       # tham lam (greedy): nhanh hơn beam 5 khoảng 3 lần
                vad_filter=True,                   # bỏ đoạn không có tiếng người. Không có bước này,
                                                   # Whisper "nghe" im lặng thành câu bịa!
                without_timestamps=True,
                condition_on_previous_text=False,
            )
            chu = " ".join(s.text.strip() for s in segs).strip()
        return chu, {"giay_am_thanh": round(len(audio) / 16000, 1),
                     "giay_nghe": round(time.time() - t0, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", help="file âm thanh (wav, webm, mp3...)")
    args = ap.parse_args()
    tai = Tai()
    chu, stats = tai.nghe(args.audio)
    print(repr(chu), stats)


if __name__ == "__main__":
    main()
