# Spec Tiền Xử Lý & Tích Hợp ONNX (`uniform.onnx`)

Tài liệu kỹ thuật dành cho người tích hợp hệ thống (theo Mục 11.2 của Hướng dẫn kỹ thuật). Mọi sai lệch nhỏ về thứ tự kênh màu, khoảng giá trị pixel, hoặc cách đệm viền đều làm giảm độ chính xác mà không báo lỗi.

## 1. Bảng Spec Đầu Vào / Đầu Ra

| Mục | Giá trị chuẩn |
|---|---|
| Tên, shape & layout input | `input`, `[N, 3, 256, 128]`, `NCHW`, `float32` |
| Thứ tự kênh màu | `RGB` *(ảnh đọc từ OpenCV `BGR` bắt buộc phải chuyển `cv2.COLOR_BGR2RGB`)* |
| Khoảng giá trị pixel | `0.0 .. 255.0` *(KHÔNG chia `255` trước khi đưa vào model)* |
| Chuẩn hóa ImageNet | Nằm sẵn bên trong `uniform.onnx` (`mean=[0.485, 0.456, 0.406]*255`, `std=[0.229, 0.224, 0.225]*255`) |
| Cách resize crop người | Giữ đúng tỷ lệ khung hình, nội suy `bilinear` (`cv2.INTER_LINEAR`) |
| Phần đệm (letterbox) | Đệm giá trị cố định `114` ở cả 3 kênh, đặt ảnh **nằm giữa** khung `256×128` |
| Cách cắt crop từ box YOLO | Detector `yolov8s.pt` lớp `0` (`person`, `conf >= 0.35`, `imgsz=640`), bỏ người cao `< 80 px`; nới box `8%` mỗi bên chiều ngang, `5%` mỗi bên chiều dọc, cắt trong biên ảnh |
| Các đầu ra (Output) | `cap [N, 4]`, `shirt [N, 3]`, `pants [N, 3]`, `gloves [N, 3]` *(đã qua `softmax`)* |
| Thứ tự nhãn từng đầu | • `cap`: `["blue", "other", "none", "na"]` (vi phạm: `other`, `none`)<br>• `shirt`: `["black", "other", "na"]` (vi phạm: `other`)<br>• `pants`: `["black", "other", "na"]` (vi phạm: `other`)<br>• `gloves`: `["yes", "no", "na"]` (vi phạm: `no`) |
| Ngưỡng suy luận & luật thời gian | Dùng `argmax` từng đầu; lọc khung đen trắng (`mean_saturation < 5.0` → gán `na`); báo vi phạm khi chuỗi liên tục `>= 3.0 giây` (khung `na` không làm ngắt chuỗi và không được tính vào thời lượng chuỗi; khung đạt ngắt chuỗi) |

## 2. Kiểm Chứng Trên Hệ Thống Tích Hợp (Golden Set)

Chạy script dưới đây trên máy đích để xác nhận code tiền xử lý và `onnxruntime` cho ra xác suất trùng khớp với file mẫu (`results/golden_set/golden_outputs.json`):

```powershell
python src/golden_set.py --verify --onnx <duong_dan_toi_uniform.onnx> --golden-dir results/golden_set
```
