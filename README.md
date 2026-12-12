# Orbit Dashcam

Ứng dụng web cục bộ để xem và phân tích video dashcam từ tệp video hoặc camera trực tiếp. Orbit tô vùng mặt đường, vẽ vạch làn, đánh dấu phương tiện/người đi bộ/vật cản và nhận diện biển báo giao thông Việt Nam trực tiếp trên video.

- **Mặt đường**: tô phủ vùng mặt đường theo mask phân lớp (có thể bật/tắt bằng **Hiện vùng mặt đường** trong bảng **Chi tiết**).
- **Làn đường**: chọn và tô xanh ngọc vùng giữa hai vạch gần tâm camera ở phần dưới khung hình. Nếu các vạch chỉ nằm về một phía, Orbit chọn cặp gần nhất ở phía đó. Các vạch lân cận hiện màu xanh lam; vạch tạm mất dấu hiện nét đứt tối đa 1,2 giây.
- **Phương tiện & vật cản**: vẽ khung cho xe (`vehicle`), xe hai bánh (`two_wheeler`), người đi bộ (`person`) và vật cản (`obstacle`), ưu tiên làm nổi bật mục tiêu đang ở trong làn đã chọn.
- **Biển báo giao thông Việt Nam**: phát hiện biển báo và hiển thị nhãn tiếng Việt theo 82 lớp từ `models/yolo-vn-traffic-sign/classid.csv` (có thể bật/tắt bằng **Hiện biển báo** và xem tổng số lượng trong bảng **Chi tiết**).

## Chạy cục bộ

Yêu cầu Python 3.11 trở lên. GPU CUDA giúp chạy các model PyTorch và ONNX nhanh hơn.

```powershell
python -m pip install uv==0.11.23
uv sync --locked --extra ml
uv run python -m app.main
```

Đặt các checkpoint bên dưới trước khi chạy, rồi mở [Orbit Dashcam](http://127.0.0.1:8000/). Chọn tệp video (MP4/WebM/MKV/AVI) hoặc mở camera để bắt đầu phân tích. Trên Windows, sau khi cài môi trường, có thể mở `start.bat`.

### Checkpoint

| Tính năng | Tệp tải về | Nơi đặt |
| --- | --- | --- |
| Mặt đường (bắt buộc) | [SegFormer-B0 Cityscapes](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024) (`config.json`, `preprocessor_config.json`, `pytorch_model.bin`) | `models/nvidia/segformer-b0-finetuned-cityscapes-1024-1024/` |
| Vạch làn (tùy chọn) | [CLRNet DLA-34 CULane ONNX](https://github.com/Mr-Nothing-L/clrnet-lane-detection/releases/tag/v1.0.0) | `models/clrnet-culane/culane_dla34.onnx` |
| Phương tiện và người (tùy chọn) | [YOLO11n COCO](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) | `models/yolo11n-coco/yolo11n.pt` |
| Biển báo giao thông VN (tùy chọn) | Checkpoint YOLO11 biển báo VN (`best.pt`) | `models/yolo-vn-traffic-sign/best.pt` |

- **Mặt đường**: SegFormer-B0 là checkpoint mặc định trong `app/settings/models.yaml` để chạy phân tích thật. Bạn cũng có thể dùng [SegFormer-B2 Cityscapes](https://huggingface.co/nvidia/segformer-b2-finetuned-cityscapes-1024-1024/resolve/d633b2072669ca68d8f8e309de9b52bfdbf6bf72/pytorch_model.bin) tại `models/nvidia/segformer-b2-finetuned-cityscapes-1024-1024/pytorch_model.bin` bằng cách cập nhật `segmentation.weights_path` trong `app/settings/models.yaml`.
- **Vạch làn**: Nếu thiếu CLRNet và có `models/ufld-culane/culane_18.onnx`, Orbit tự dùng UFLD (hoặc đặt `ORBIT_LANE_MODEL=ufld` trong `.env`). Để thử CLRNet TuSimple R18, tải [bản ONNX của X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling/releases/download/v0.2.0/clrnet_tusimple_r18.onnx) vào `models/clrnet-tusimple/clrnet_tusimple_r18.onnx` và đặt `ORBIT_LANE_MODEL=clrnet-tusimple`.
- **Phương tiện và người**: Nếu thiếu `models/yolo11n-coco/yolo11n.pt`, Orbit tự lùi về [RT-DETRv2-S](https://huggingface.co/PekingU/rtdetr_v2_r18vd/blob/main/model.safetensors) tại `models/pekingu-rtdetrv2-s/model.safetensors`; nếu thiếu cả hai, Orbit tạo khung từ vùng phân lớp của SegFormer.
- **Biển báo giao thông VN**: Tệp ánh xạ 82 nhãn tiếng Việt `models/yolo-vn-traffic-sign/classid.csv` đã có sẵn trong repo; chỉ cần đặt thêm `best.pt` vào cùng thư mục để bật nhận diện biển báo.

### Cấu hình và hiệu năng

- Chép `.env.example` thành `.env` để chỉnh `SERVER_HOST`, `SERVER_PORT`, `LOG_LEVEL`, `ORBIT_LANE_MODEL` (`auto`, `clrnet`, `clrnet-tusimple`, `ufld`) hoặc bật chế độ giả lập bằng `USE_MOCK_SEGMENTATION=true`.
- Chỉnh tham số khung hình (`web_analysis_max_width: 512`, `web_jpeg_quality: 0.72`) trong `app/settings/app.yaml` và thiết bị, kích thước đầu vào, ngưỡng tin cậy của từng model trong `app/settings/models.yaml`.
- Để giảm độ trễ khi phát video, khung hình đầu tiên của mỗi nguồn/độ phân giải chạy toàn bộ các model đang bật; các khung hình tiếp theo xen kẽ phân lớp mặt đường, phát hiện vạch làn (trên luồng riêng), phát hiện phương tiện và nhận diện biển báo theo chu kỳ 3 khung hình trong khi trình phát giữ độ phân giải gốc.

### API

- `GET /api/health` — trả về trạng thái tải model, chế độ (`real`/`demo`), các model đang hoạt động (`segmentation_model`, `dashcam_detector`, `dashcam_traffic_sign_detector`, `dashcam_lane_model`) và cấu hình thu nhỏ khung hình.
- `POST /api/dashcam/analyze` — nhận ảnh (`image/jpeg`, `image/png`, `image/webp`) qua trường multipart `file`, dùng tiêu đề `X-Navigation-Session` và tham số `source_id` để tách lịch sử giữa các nguồn; trả về overlay mặt đường, danh sách `objects`, `traffic_signs`, `focus_index`, `ego_lane` và thời gian suy luận.
- `GET /api/metrics` — báo số yêu cầu, số lần từ chối do hàng đợi đầy, số phiên đang hoạt động và độ trễ.

> Các overlay có thể bỏ sót hoặc nhận nhầm và chỉ phù hợp để xem lại video khi xe đã đỗ.

## Kiểm tra

```powershell
uv sync --locked --all-extras
uv run ruff check app
uv run pytest
```

## [DEMO](https://drive.google.com/file/d/1_Y1tQpR-8n6hswte-4p5EW5qwWbLTR4x/view?usp=sharing)
