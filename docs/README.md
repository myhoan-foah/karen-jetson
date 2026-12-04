# Karen: trợ lý AI nhìn, nghe và nói tiếng Việt trên Jetson Orin Nano

Karen nhìn qua camera của laptop, nghe câu hỏi tiếng Việt, rồi trả lời bằng chữ và giọng nói.
Mọi phần AI chạy trên Jetson, không gửi hình hay tiếng ra ngoài. Laptop chỉ mở một trang web để lấy
camera, mic và phát loa.

Báo cáo đầy đủ (cách hoạt động, đo tốc độ, kết quả thử, hạn chế): [bao_cao_karen.html](bao_cao_karen.html).
GitHub không hiện được file HTML, nên hãy tải về rồi mở bằng trình duyệt.

## Các phần của Karen

```
karen/
├── web.py            trang web, cổng 5002 (giao diện: templates/karen.html)
├── brain.py          bộ não: Qwen3.5 qua Ollama, vừa nhìn ảnh vừa hiểu chữ (GPU)
├── ears.py           tai: PhoWhisper-base, giọng nói -> chữ tiếng Việt (CPU)
├── voice.py          giọng nói: Piper vais1000, chữ -> âm thanh (CPU)
├── eyes.py           mắt nhanh: YOLO11n, vẽ khung vật thể lên hình (HUD) (CPU)
├── wake.py           nghe gọi tên "Karen" để tự bật mic (sherpa-onnx) (CPU)
├── bench_brain.py    đo tốc độ Qwen với các cỡ ảnh
├── requirements.txt  thư viện Python
└── tai_model.sh      tải và chuẩn bị các model vào models/
docs/
├── README.md         hướng dẫn này
└── bao_cao_karen.html
models/               không có trong repo; tai_model.sh tạo ra (~200 MB)
```

## Cần có

- Jetson Orin Nano 8 GB, JetPack 6, Python 3.10. Đã thử trên L4T R36.5, CUDA 12.6.
- [Ollama](https://ollama.com) trên Jetson (đã thử bản 0.17.7).
- Laptop có Chrome hoặc Edge, camera, mic, loa, và SSH được vào Jetson.
- Khoảng 3 GB ổ đĩa: Qwen3.5-2B 2,7 GB, các model còn lại ~200 MB.
- RAM: chạy đủ mọi phần thì Jetson chỉ còn trống ~0,9 GB, nên hãy tắt các chương trình nặng khác trước.

## Cài đặt (làm 1 lần, trên Jetson)

```bash
git clone <địa-chỉ-repo> karen && cd karen
sudo apt install python3.10-venv        # nếu bước sau báo "ensurepip is not available"
python3 -m venv venv
venv/bin/pip install -r karen/requirements.txt
```

Tải model. PhoWhisper và YOLO phải được chuyển đổi định dạng nên cần cài thêm công cụ.
Các công cụ này khá nặng (~2 GB) và chỉ dùng ở bước này: chạy xong có thể gỡ đi, Karen vẫn chạy bình thường.

```bash
venv/bin/pip install transformers torch ultralytics
bash karen/tai_model.sh
```

Bộ não Qwen do Ollama quản lý:

```bash
curl -fsSL https://ollama.com/install.sh | sh     # nếu chưa có Ollama
ollama pull qwen3.5:2b
```

## Chạy

**1. Trên Jetson:**

```bash
venv/bin/python karen/web.py
```

Đợi dòng `Sẵn sàng: http://localhost:5002` (lần đầu ~15 giây để nạp model vào RAM).

**2. Trên laptop**, mở PowerShell hoặc Terminal mới và giữ cửa sổ này mở:

```bash
ssh -N -L 5002:localhost:5002 <tài-khoản>@<địa-chỉ-Jetson>
```

**3.** Trên laptop, mở **http://localhost:5002** rồi cho phép trình duyệt dùng camera và mic.

Vì sao phải qua SSH? Web chỉ nghe ở `127.0.0.1` của Jetson, nên máy khác trong mạng không xem được hình camera của bạn.
Trình duyệt cũng chỉ cho dùng camera và mic khi trang mở bằng `localhost` hoặc `https`.
Lưu ý: lệnh `ssh -L` phải chạy **trên laptop**, không chạy trong cửa sổ đã SSH vào Jetson.

## Dùng trang web

| Muốn | Làm |
|---|---|
| Hỏi về những gì camera thấy | Gõ vào ô chat rồi Enter, hoặc bấm câu hỏi gợi ý |
| Hỏi bằng giọng nói | Gọi **"Karen"** hoặc **"Hey Karen"** (đọc kiểu tiếng Anh), nghe tiếng bíp rồi hỏi. Hoặc bấm **🎤 Nói** / phím Space |
| Hỏi về một vật | Bấm vào khung xanh của vật, hoặc kéo chuột khoanh vùng. Esc để bỏ chọn |
| Bắt Karen thôi nói | Bấm **Im lặng** |
| Bắt đầu chủ đề mới | Bấm **Xoá hội thoại** (Karen nhớ 4 lượt hỏi gần nhất) |
| Hình bị ngược trái/phải | Bật/tắt **Lật gương**. Ảnh gửi cho Karen được lật theo, nên "bên trái" của Karen khớp với màn hình |
| Karen không nghe khi gọi tên / hay bị gọi nhầm | Đổi ô **nhạy** (cao / vừa / thấp) |

Chấm tròn cạnh ô **Gọi "Karen"**: xanh nhấp nháy là đang chờ gọi tên, xám là tạm nghỉ (lúc Karen đang trả lời),
đỏ là đang ghi câu hỏi.

## Tuỳ chọn khi chạy `web.py`

| Lệnh | Tác dụng |
|---|---|
| `--model qwen3.5:4b --no-ears` | Dùng model 4B thông minh hơn, nhưng phải bỏ phần nghe để đủ RAM (cần `ollama pull qwen3.5:4b`) |
| `--no-voice` / `--no-ears` / `--no-eyes` / `--no-wake` | Tắt giọng nói / phần nghe / HUD / phần nghe gọi tên |
| `--yolo-size 640` | HUD thấy vật ở xa tốt hơn, nhưng tốn CPU gấp đôi (mặc định 480) |
| `--speed 1.15` | Karen nói nhanh hơn 15% |
| `--port 5003` | Đổi cổng (nhớ đổi cả trong lệnh `ssh -L`) |

## Thử từng phần, không cần web

```bash
venv/bin/python karen/brain.py anh.jpg "Đây là con gì?"                      # hỏi về 1 ảnh
venv/bin/python karen/brain.py anh.jpg "Nó màu gì?" --crop 0.2,0.1,0.8,0.5  # hỏi về 1 vùng (toạ độ 0..1)
venv/bin/python karen/voice.py "Xin chào, mình là Karen."                   # tạo outputs/karen_giong.wav
venv/bin/python karen/ears.py outputs/karen_giong.wav                       # nghe 1 file âm thanh
venv/bin/python karen/eyes.py anh.jpg                                       # YOLO trên 1 ảnh
venv/bin/python karen/wake.py ghi_am.wav                                    # tìm tiếng gọi "Karen" trong 1 file
venv/bin/python karen/bench_brain.py --image anh.jpg                        # đo tốc độ Qwen
```

## Model và giấy phép

| Phần | Model | Giấy phép |
|---|---|---|
| Bộ não | Qwen3.5-2B (Alibaba) qua Ollama | Apache-2.0 |
| Tai | PhoWhisper-base (VinAI), đổi sang CTranslate2 8 bit | BSD-3-Clause |
| Giọng nói | Thư viện `piper-tts` 1.8 + giọng `vi_VN-vais1000-medium` | Thư viện: GPL-3.0. Giọng: train trên dữ liệu VAIS-1000, CC BY 4.0 (phải ghi nguồn) |
| Mắt | YOLO11n (Ultralytics) | AGPL-3.0 |
| Nghe gọi tên | sherpa-onnx KWS zipformer-gigaspeech-3.3M (k2-fsa) | Apache-2.0 |

Dùng nội bộ để thử nghiệm thì không sao. Nếu đưa vào sản phẩm phát hành ra ngoài, cần xem lại YOLO11n (AGPL-3.0)
và `piper-tts` (GPL-3.0): mua giấy phép, hoặc thay bằng model/thư viện có giấy phép dễ hơn.

## Hạn chế đã biết

- Phải gọi "Karen" kiểu tiếng Anh: model nghe tên học bằng tiếng Anh, đọc kiểu Việt "Ca ren" thì nó không bắt.
- Qwen3.5-2B tả ảnh tốt nhưng hay bịa khi hỏi kiến thức. Bản 4B tốt hơn nhưng chậm gấp 2–3 lần và không đủ RAM để chạy cùng phần nghe.
- Phần lớn phép thử dùng giọng tổng hợp và camera giả. Mới thử ít với giọng người thật.
- Web chạy bằng server thử nghiệm của Flask, dành cho một người dùng qua SSH, không dùng để mở ra mạng ngoài.
