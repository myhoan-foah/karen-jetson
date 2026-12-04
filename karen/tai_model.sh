#!/usr/bin/env bash
# Tải và chuẩn bị các model Karen cần vào thư mục models/ (cạnh thư mục karen/).
# Chỉ làm 1 lần. Chạy lại thì cái nào đã có sẽ được bỏ qua.
#
#   bash karen/tai_model.sh
#
# Bước 3 (PhoWhisper) và 4 (YOLO) phải chuyển đổi model nên cần thêm công cụ.
# Các công cụ này chỉ dùng lúc chuẩn bị, Karen chạy thì không cần:
#   venv/bin/pip install transformers torch ultralytics
#
# Model bộ não (Qwen3.5) do Ollama quản lý, tải riêng: ollama pull qwen3.5:2b
set -euo pipefail

GOC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
M="$GOC/models"
PY="${PY:-$GOC/venv/bin/python}"    # python của venv (đổi bằng biến PY nếu venv nằm chỗ khác)
mkdir -p "$M"

thieu() {
    echo "  Thiếu $1. Cài thêm rồi chạy lại:  $(dirname "$PY")/pip install transformers torch ultralytics" >&2
    exit 1
}

# 1. Nghe gọi tên: sherpa-onnx KWS, Apache-2.0, ~20 MB
KWS=sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01
if [ -f "$M/kws/$KWS/tokens.txt" ]; then
    echo "[1/4] Model gọi tên: đã có"
else
    echo "[1/4] Tải model gọi tên (sherpa-onnx, ~20 MB)"
    mkdir -p "$M/kws"
    curl -fL "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/$KWS.tar.bz2" | tar xj -C "$M/kws"
fi

# 2. Giọng nói: Piper vi_VN-vais1000-medium, ~63 MB (dữ liệu VAIS-1000, CC BY 4.0)
P=vi_VN-vais1000-medium
URL=https://huggingface.co/rhasspy/piper-voices/resolve/main/vi/vi_VN/vais1000/medium
if [ -f "$M/piper/$P.onnx" ] && [ -f "$M/piper/$P.onnx.json" ]; then
    echo "[2/4] Giọng nói Piper: đã có"
else
    echo "[2/4] Tải giọng nói Piper (~63 MB)"
    mkdir -p "$M/piper"
    curl -fL -o "$M/piper/$P.onnx.json" "$URL/$P.onnx.json"
    curl -fL -o "$M/piper/$P.onnx.part" "$URL/$P.onnx" && mv "$M/piper/$P.onnx.part" "$M/piper/$P.onnx"
fi

# 3. Tai: PhoWhisper-base (VinAI, BSD-3-Clause) đổi sang CTranslate2 8 bit, ~76 MB
if [ -f "$M/phowhisper-base-ct2/model.bin" ]; then
    echo "[3/4] PhoWhisper: đã có"
else
    echo "[3/4] Tải PhoWhisper-base từ Hugging Face rồi đổi sang CTranslate2 8 bit"
    "$PY" -c "import transformers, torch" 2>/dev/null || thieu "transformers/torch"
    rm -rf "$M/phowhisper-base-ct2.tmp"
    "$(dirname "$PY")/ct2-transformers-converter" --model vinai/PhoWhisper-base \
        --output_dir "$M/phowhisper-base-ct2.tmp" --quantization int8 \
        --copy_files tokenizer.json preprocessor_config.json
    mv "$M/phowhisper-base-ct2.tmp" "$M/phowhisper-base-ct2"
fi

# 4. Mắt: YOLO11n (Ultralytics, AGPL-3.0) xuất sang ONNX ở 3 cỡ ảnh, ~11 MB mỗi file
for S in 480 320 640; do
    if [ -f "$M/yolo11n_$S.onnx" ]; then
        echo "[4/4] YOLO11n $S: đã có"
        continue
    fi
    echo "[4/4] Xuất YOLO11n sang ONNX, cỡ $S"
    "$PY" -c "import ultralytics" 2>/dev/null || thieu "ultralytics"
    (cd "$M" && "$PY" -c "from ultralytics import YOLO; YOLO('yolo11n.pt').export(format='onnx', imgsz=$S, simplify=True, opset=17)" \
        && mv yolo11n.onnx "yolo11n_$S.onnx")
done

echo "Xong. Các model nằm trong $M"
