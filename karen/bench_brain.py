"""Đo tốc độ bộ não Karen: model 4B hay 2B, bật/tắt "suy nghĩ", cỡ ảnh gửi đi.

    python karen/bench_brain.py
    python karen/bench_brain.py --image samples/meo.jpg --models qwen3.5:4b

Mỗi model: hỏi 1 câu chữ để nạp model vào RAM (không tính), rồi chạy từng cấu hình.
Kết quả in ra bảng và lưu outputs/karen_bench.json.
"""
import argparse
import json
import os
import sys

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brain import OLLAMA_URL, Karen  # noqa: E402

CAU_HOI = "Mô tả ngắn gọn trong ảnh có gì."

# (tên, think, max_side). max_side=None = gửi ảnh gốc.
CAU_HINH = [
    ("suy nghĩ + ảnh gốc", True, None),
    ("ảnh gốc", False, None),
    ("ảnh 1024", False, 1024),
    ("ảnh 768", False, 768),
    ("ảnh 512", False, 512),
    ("chỉ chữ, không ảnh", False, "no_image"),
]


def go_model(model):
    """keep_alive=0 -> Ollama bỏ model khỏi RAM, để model sau có chỗ."""
    requests.post(OLLAMA_URL, json={"model": model, "messages": [], "keep_alive": 0}, timeout=60)


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=os.path.join(root, "data/oxford-iiit-pet/images/Abyssinian_170.jpg"))
    ap.add_argument("--models", default="qwen3.5:4b,qwen3.5:2b")
    args = ap.parse_args()

    ket_qua = []
    for model in args.models.split(","):
        print(f"\n=== {model}: nạp model...", flush=True)
        Karen(model=model).hoi("Chào Karen")            # nạp vào RAM, không tính giờ
        for ten, think, max_side in CAU_HINH:
            karen = Karen(model=model, think=think,
                          max_side=None if max_side == "no_image" else max_side,
                          num_predict=2048 if think else 300)
            anh = None if max_side == "no_image" else args.image
            cau_hoi = "Kể ngắn gọn về loài mèo Abyssinian." if anh is None else CAU_HOI
            tra_loi, s = karen.hoi(cau_hoi, anh)
            s.update(cau_hinh=ten, tra_loi=tra_loi)
            ket_qua.append(s)
            print(f"{ten:20s} ảnh={str(s['anh_gui_di']):12s} token vào={s['token_vao']:5d} "
                  f"ra={s['token_ra']:5d}  đọc={s['giay_doc_vao']:5.1f}s  viết={s['giay_viet_ra']:5.1f}s  "
                  f"chữ đầu={s['giay_chu_dau_tien']:5.1f}s  TỔNG={s['giay_tong']:5.1f}s", flush=True)
            print(f"{'':20s} -> {tra_loi[:150]}", flush=True)
        go_model(model)

    os.makedirs(os.path.join(root, "outputs"), exist_ok=True)
    out = os.path.join(root, "outputs/karen_bench.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(ket_qua, f, ensure_ascii=False, indent=2)
    print(f"\nĐã lưu {out}")


if __name__ == "__main__":
    main()
