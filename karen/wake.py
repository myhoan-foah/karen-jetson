"""Nghe tên: biết khi có người gọi "Karen" để tự bật mic (wake word / keyword spotting).

Khác với ears.py (PhoWhisper chép cả câu, ~1 s CPU mỗi câu), ở đây là một model rất nhỏ
(zipformer 3,3 triệu tham số, ~5 MB, Apache-2.0) chỉ làm 1 việc: trong dòng âm thanh liên tục,
có từ khoá nào trong danh sách không. Chạy liên tục mà gần như không tốn CPU.

Model học tiếng Anh (GigaSpeech), nên phải gọi "Karen" kiểu tiếng Anh như trong phim
(hoặc "Hey Karen"). Đã thử: đọc kiểu Việt "Ca ren", "Ke rừn" thì model không bắt;
PhoWhisper cũng không thay được vì mỗi lần chép tên một kiểu ("ta sen", "te dừn"...).

Từ khoá được viết thành các mẩu BPE của model (vd KAREN -> ▁K AR EN). Mỗi từ khoá có
ngưỡng (#): xác suất model phải chắc tối thiểu mới báo -> ngưỡng thấp = nhạy hơn nhưng dễ nhầm.

Trình duyệt gửi mic dạng PCM 16 kHz từng mẩu ~200 ms tới /api/wake; mỗi tab là một "phiên"
có stream riêng (model nhớ ngữ cảnh âm thanh trước đó trong stream).

Câu hỏi bắt đầu ở đâu? Model xử lý theo từng khối ~0,32 s nên báo tên trễ 0,14-0,44 s sau khi
tên dứt (đo 3/12/2026). Mốc thời gian (timestamps) model trả về thì không dùng được: sau khoảng
lặng dài hơn ~2 s nó bị đếm lại từ đầu. Vì vậy ở đây chỉ trả về "đã nghe tới mẫu thứ mấy thì bắt
được tên" (đưa model từng mẩu 40 ms cho chính xác); trình duyệt tự tìm chỗ yên nhất ngay trước đó
(khoảng nghỉ giữa "Karen" và câu hỏi) để cắt.

Chạy thử với file âm thanh:
    python karen/wake.py ghi_am.wav
"""
import os
import threading
import time

import numpy as np
import sentencepiece as spm
import sherpa_onnx

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(GOC, "models", "kws", "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01")
SR = 16000
TU_KHOA = ["KAREN", "HEY KAREN"]
# Độ nhạy -> (ngưỡng, điểm thưởng). Ngưỡng: xác suất trung bình của các mẩu BPE trong tên phải vượt
# mức này mới báo (thấp = nhạy hơn, dễ nhầm hơn). Điểm thưởng: cộng thêm cho đường giải mã đang đi
# đúng tên, giúp bắt được khi có tiếng ồn. Chọn theo phép thử ghi trong README.
NGUONG = {1: (0.5, 1.0), 2: (0.25, 1.0), 3: (0.1, 2.0)}
BUOC = 640     # đưa model từng mẩu 40 ms -> biết chỗ bắt được tên chính xác tới 40 ms
HET_HAN = 60   # giây: phiên (tab) không gửi gì quá lâu thì xoá stream


def _file(ten):
    return os.path.join(MODEL_DIR, f"{ten}-epoch-12-avg-2-chunk-16-left-64.int8.onnx")


class NgheTen:
    def __init__(self, tu_khoa=TU_KHOA, threads=1):
        sp = spm.SentencePieceProcessor(model_file=os.path.join(MODEL_DIR, "bpe.model"))
        # [(mẩu BPE, tên hiển thị)], vd ("▁K AR EN", "KAREN")
        self.tu_khoa = [(" ".join(sp.encode(w, out_type=str)), w) for w in tu_khoa]
        self.file_tu_khoa = os.path.join(MODEL_DIR, "karen_keywords.txt")
        with open(self.file_tu_khoa, "w") as f:
            f.write("".join(f"{t} @{w.replace(' ', '_')}\n" for t, w in self.tu_khoa))
        self.threads = threads
        self.kws = {}                 # độ nhạy -> KeywordSpotter (tạo khi cần, mỗi cái vài MB)
        self.phien = {}               # id tab -> {"st", "nhay", "luc"}
        self.khoa = threading.Lock()  # dùng chung cho mọi tab -> giải mã lần lượt
        self._kws(2)                  # nạp sẵn mức mặc định

    def _kws(self, nhay):
        # Ngưỡng phải đặt lúc tạo KeywordSpotter: ghi "#ngưỡng" vào từng stream thì
        # sherpa-onnx 2.0.3 bỏ qua (đã thử 3/12/2026).
        if nhay not in self.kws:
            nguong, diem = NGUONG[nhay]
            self.kws[nhay] = sherpa_onnx.KeywordSpotter(
                tokens=os.path.join(MODEL_DIR, "tokens.txt"),
                encoder=_file("encoder"), decoder=_file("decoder"), joiner=_file("joiner"),
                keywords_file=self.file_tu_khoa, num_threads=self.threads,
                keywords_threshold=nguong, keywords_score=diem,
                num_trailing_blanks=0,   # báo ngay khi nghe xong tên (~0,1 s) thay vì đợi thêm khoảng lặng (~0,5 s)
            )
        return self.kws[nhay]

    def nghe(self, phien_id, pcm, vi_tri, nhay=2, lam_moi=False):
        """Đưa thêm 1 mẩu âm thanh của tab `phien_id`.

        pcm: float32 16 kHz mono. vi_tri: mẫu đầu tiên của mẩu này là mẫu thứ mấy (trình duyệt tự đếm).
        lam_moi: True khi trình duyệt vừa nghỉ nghe một lúc (Karen đang nói...) -> bắt đầu stream mới.
        Trả về None, hoặc {"tu": "KAREN", "mau": nghe tới mẫu thứ mấy thì bắt được tên, "ms": thời gian xử lý}.
        Tên đã dứt khoảng 0,14-0,44 s trước "mau".
        """
        t0 = time.perf_counter()
        nhay = nhay if nhay in NGUONG else 2
        with self.khoa:
            now = time.time()
            for k in [k for k, p in self.phien.items() if now - p["luc"] > HET_HAN]:
                del self.phien[k]
            p = self.phien.get(phien_id)
            if p is None or lam_moi or p["nhay"] != nhay:
                p = self.phien[phien_id] = {"st": self._kws(nhay).create_stream(), "nhay": nhay}
            p["luc"] = now
            kws, st = self._kws(nhay), p["st"]
            for i in range(0, len(pcm), BUOC):
                st.accept_waveform(SR, pcm[i:i + BUOC])
                while kws.is_ready(st):
                    kws.decode_stream(st)
                    tu = kws.get_result(st)
                    if tu:
                        del self.phien[phien_id]   # trình duyệt chuyển sang ghi câu hỏi; lần sau nghe lại từ stream mới
                        return {"tu": tu.replace("_", " "), "mau": vi_tri + min(i + BUOC, len(pcm)),
                                "ms": round((time.perf_counter() - t0) * 1000, 1)}
        return None


def main():
    import argparse
    from faster_whisper.audio import decode_audio
    ap = argparse.ArgumentParser(description="Tìm tiếng gọi 'Karen' trong 1 file âm thanh")
    ap.add_argument("audio")
    ap.add_argument("--nhay", type=int, default=2, choices=[1, 2, 3], help="độ nhạy: 1 ít nhầm, 3 dễ bắt")
    args = ap.parse_args()
    a = decode_audio(args.audio, sampling_rate=SR)
    tai = NgheTen()
    t0, i = time.perf_counter(), 0
    for i in range(0, a.size, 3200):              # giả lập trình duyệt: mỗi mẩu 200 ms
        kq = tai.nghe("cli", a[i:i + 3200], i, args.nhay)
        if kq:
            print(f"Nghe thấy '{kq['tu']}' khi nghe tới giây {kq['mau'] / SR:.2f}")
    giay = a.size / SR
    print(f"{giay:.1f} s âm thanh, xử lý mất {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    main()
