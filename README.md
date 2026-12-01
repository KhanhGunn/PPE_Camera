# PPE Camera — Kiểm tra đồng phục nhân viên bếp

Hệ thống kiểm tra tuân thủ đồng phục nhân viên bếp (11 camera) chạy **100% offline trên GPU cục bộ** theo kiến trúc 2 giai đoạn:
`Video (.mp4) -> YOLO + ByteTrack (khoanh & theo dõi người) -> Cắt crop -> Classifier 4 đầu ra (ONNX) -> Luật vi phạm >= 3 giây -> Video (H.264) + CSV 9 cột + Ảnh bằng chứng`

---

## Cấu trúc dự án

```text
PPE_Camera/
├── config/
│   ├── project_config.yaml      # Cấu hình 11 camera, crop, tiền xử lý, nhãn & luật 3 giây
│   └── label_studio_view.xml    # Giao diện gắn nhãn 4 món trong Label Studio
├── docs/
│   └── PREPROCESSING_SPEC.md    # Spec tiền xử lý & tích hợp ONNX (Mục 11.2)
├── scripts/
│   └── start_label_studio.ps1   # Khởi chạy Label Studio local đọc ảnh trực tiếp từ data/
├── src/
│   ├── filebrowser_client.py    # Tải video song song từ File Browser LAN (FB_URL/USER/PASS)
│   ├── survey.py                # Khảo sát thông số video & ghép lưới ảnh 24h (Mục 2.2)
│   ├── crop_utils.py            # Tiện ích nới box 8%/5% & letterbox 256x128 RGB pad 114
│   ├── cropper.py               # Cắt ảnh crop theo keyframe + lọc đen trắng + chọn rải đều
│   ├── vlm_labeler.py           # Gắn nhãn gợi ý bằng Ollama VLM local + xuất Label Studio JSON
│   ├── prepare_labels.py        # Trích xuất nhãn sạch (CSV) & đo tỉ lệ VLM sai (Mục 4.3)
│   ├── dataset.py               # Dataset, augmentation không đổi màu & tách train/val theo video
│   ├── model.py                 # Kiến trúc MobileNetV3-Large 4 đầu ra (chuẩn hóa RGB trong model)
│   ├── train.py                 # Train baseline, đo Accuracy/Precision/Recall & xuất ONNX
│   ├── active_learning.py       # Chấm điểm kho crop chưa gắn nhãn, lọc ca khó/thiếu găng (Mục 8)
│   ├── violation_rules.py       # Luật báo vi phạm liên tục >= 3 giây (không tính khung na)
│   ├── pipeline.py              # Pipeline offline một lệnh -> Video H.264 + CSV + Snapshot
│   ├── eval_tracks.py           # Đánh giá theo track người & tạo ảnh lưới 1 crop/giây (Mục 9)
│   └── golden_set.py            # Tạo & kiểm chứng Golden Set ~50 ảnh cho tích hợp ONNX
├── data/                        # Dữ liệu cục bộ (tuyệt đối KHÔNG đưa lên Git/cloud)
├── results/                     # Kết quả khảo sát, checkpoint train, pipeline & golden set
├── weights/yolo/                # Model YOLOv8s pretrained khoanh người
├── .env.example                 # Mẫu biến môi trường (KHÔNG lưu mật khẩu thật vào Git)
├── .gitignore
└── requirements.txt
```

---

## Cài đặt môi trường (Windows / PowerShell)

1. Tạo môi trường Python 3.11 (`.venv`) và cài PyTorch CUDA + thư viện:
   ```powershell
   uv venv --python 3.11 .venv
   uv pip install --python .\.venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124
   uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
   ```
2. Cài sẵn `ffmpeg` và `ffprobe` (trên Windows: `winget install Gyan.FFmpeg`).
3. *(Tùy chọn cho bước gắn nhãn)* Tạo `.venv-label` riêng cho Label Studio và cài Ollama (`qwen3-vl:2b-instruct`).

---

## Quy trình chạy từng bước

### Bước 1: Tải video từ máy chủ File Browser LAN
Tạo file `.env` từ `.env.example` (không commit `.env`) rồi tải video ngày `20261116` (train/val):
```powershell
.\.venv\Scripts\python.exe src\filebrowser_client.py ls --path /
.\.venv\Scripts\python.exe src\filebrowser_client.py download --date 20261116 --one-per-hour --limit-per-cam 0 --workers 4
```
*(Chú ý: chỉ tải và dùng ngày `20261117` cho Bước 9 sau khi đã chốt model).*

### Bước 2: Khảo sát 11 camera (Tuần 1)
```powershell
.\.venv\Scripts\python.exe src\survey.py --videos-root data\videos\20261116 --out-dir results\survey
```

### Bước 3: Cắt ảnh crop người & chọn mẫu rải đều
```powershell
.\.venv\Scripts\python.exe src\cropper.py extract --videos-root data\videos\20261116 --crops-root data\crops --interval 6.0
.\.venv\Scripts\python.exe src\cropper.py sample --crops-root data\crops --per-cam 130 --out-name round1_selected
```

### Bước 4: Gắn nhãn gợi ý bằng VLM & kiểm tra trong Label Studio
Bật Ollama khóa đúng GPU NVIDIA CUDA rồi chạy gợi ý:
```powershell
$env:OLLAMA_VULKAN = '0'; $env:CUDA_VISIBLE_DEVICES = '0'; ollama serve
# Terminal khác:
.\.venv\Scripts\python.exe src\vlm_labeler.py --model qwen3-vl:2b-instruct --limit 0
```
Mở Label Studio local tại `http://localhost:8080`, dán cấu hình `config\label_studio_view.xml`, thêm Source Local Files trỏ vào `...\data\crops` (không Sync), rồi Import `data\crops\label_studio_tasks.json`:
```powershell
.\scripts\start_label_studio.ps1
```

### Bước 5: Xuất nhãn sạch & đo tỉ lệ VLM gắn sai
```powershell
.\.venv\Scripts\python.exe src\prepare_labels.py
```
*(Hoặc truyền `--input-json <file_export.json>` nếu vừa Export từ Label Studio).*

### Bước 6: Train MobileNetV3-Large 4 đầu ra & xuất ONNX
```powershell
.\.venv\Scripts\python.exe src\train.py --run-name baseline_v2 --epochs 25
```
Checkpoint tốt nhất, file `uniform.onnx` và bảng tổng hợp được lưu tại `results\train\<run_name>\` và `results\train\experiments.csv`.

### Bước 7: Active Learning lọc ca khó / thiếu găng (khuyên dùng để tăng chất lượng nhanh)
```powershell
.\.venv\Scripts\python.exe src\active_learning.py --onnx results\train\baseline_v2\uniform.onnx --limit 300
```
Import `results\active_learning\label_studio_active.json` vào Label Studio duyệt thêm rồi chạy lại Bước 5 & 6.

### Bước 8: Chạy Pipeline offline trên video
Chạy một file video hoặc cả thư mục video để xuất **Video H.264 có vẽ khung + CSV 9 cột + Ảnh bằng chứng**:
```powershell
.\.venv\Scripts\python.exe src\pipeline.py `
  --video data\videos\20261116\FE01-1F-KIT-01\020251.mp4 `
  --onnx results\train\baseline_v2\uniform.onnx `
  --out-dir results\pipeline
```

### Bước 9: Tạo Golden Set 50 ảnh & Đánh giá tập test ngày 17/11 theo người
1. Tạo & kiểm chứng Golden Set theo `docs\PREPROCESSING_SPEC.md`:
   ```powershell
   .\.venv\Scripts\python.exe src\golden_set.py --onnx results\train\baseline_v2\uniform.onnx
   .\.venv\Scripts\python.exe src\golden_set.py --verify --onnx results\train\baseline_v2\uniform.onnx
   ```
2. Đánh giá theo từng `track` trên 11 đoạn 10 phút ngày `20261117` (chỉ làm sau khi chốt model):
   ```powershell
   # 1. Tạo ảnh lưới 1 crop/giây cho từng track & file track_labels.csv
   .\.venv\Scripts\python.exe src\eval_tracks.py --mode prepare --videos data\videos\20261117 --onnx results\train\baseline_v2\uniform.onnx

   # 2. Sau khi điền cột gt_cap, gt_shirt, gt_pants, gt_gloves (dat / vi pham / khong thay), chấm Precision/Recall:
   .\.venv\Scripts\python.exe src\eval_tracks.py --mode score --track-csv results\eval_tracks\track_labels.csv
   ```
