# Orbit Dashcam

Ứng dụng web cục bộ để xem và phân tích video dashcam từ tệp hoặc camera. Orbit tô mặt đường, vẽ vạch làn và vẽ khung quanh phương tiện trực tiếp trên video.

Orbit chọn và tô xanh ngọc vùng giữa hai vạch gần tâm camera ở phần dưới khung hình. Nếu các vạch chỉ nằm về một phía, Orbit chọn cặp gần nhất ở phía đó. Khung xe được ưu tiên theo làn đã chọn. Các vạch lân cận hiện màu xanh lam. Vạch tạm mất dấu hiện nét đứt tối đa 1,2 giây.

## Chạy cục bộ

Yêu cầu Python 3.11 trở lên. GPU CUDA giúp chạy các model PyTorch nhanh hơn.

```powershell
python -m pip install uv==0.11.23
uv sync --locked --extra ml
uv run python -m app.main
```

Đặt các checkpoint bên dưới trước khi chạy, rồi mở [Orbit Dashcam](http://127.0.0.1:8000/). Chọn tệp video hoặc mở camera để bắt đầu phân tích. Trên Windows, sau khi cài môi trường, có thể mở `start.bat`.

### Checkpoint

| Tính năng | Tệp tải về | Nơi đặt |
| --- | --- | --- |
| Mặt đường | [SegFormer-B2 Cityscapes](https://huggingface.co/nvidia/segformer-b2-finetuned-cityscapes-1024-1024/resolve/d633b2072669ca68d8f8e309de9b52bfdbf6bf72/pytorch_model.bin) | `models/nvidia/segformer-b2-finetuned-cityscapes-1024-1024/pytorch_model.bin` |
| Vạch làn | [CLRNet DLA-34 CULane ONNX](https://github.com/Mr-Nothing-L/clrnet-lane-detection/releases/tag/v1.0.0) | `models/clrnet-culane/culane_dla34.onnx` |
| Khung xe và người | [RT-DETRv2-S](https://huggingface.co/PekingU/rtdetr_v2_r18vd/blob/main/model.safetensors) | `models/pekingu-rtdetrv2-s/model.safetensors` |
| Độ sâu tương đối | [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/blob/5426e4f0f36572d16453bbda7a8389317b1bef99/model.safetensors) | `models/depth-anything-v2-small/model.safetensors` |

SegFormer-B2 là checkpoint cần để phân tích thật. Ba checkpoint còn lại là tùy chọn. Nếu thiếu RT-DETR, Orbit tạo khung từ các vùng phân lớp của SegFormer. Nếu có `models/ufld-culane/culane_18.onnx`, Orbit dùng UFLD khi thiếu CLRNet. Đặt `ORBIT_LANE_MODEL=ufld` trong `.env` để chọn UFLD. Chép `.env.example` thành `.env` để chỉnh cổng máy chủ hoặc bật chế độ giả lập bằng `USE_MOCK_SEGMENTATION=true`.

Thử CLRNet TuSimple R18 bằng cách tải [bản ONNX của X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling/releases/download/v0.2.0/clrnet_tusimple_r18.onnx) vào `models/clrnet-tusimple/clrnet_tusimple_r18.onnx` và đặt `ORBIT_LANE_MODEL=clrnet-tusimple`.

### API

- `GET /api/health` trả về trạng thái và các model đang hoạt động.
- `POST /api/dashcam/analyze` nhận ảnh qua trường multipart `file`. Trình duyệt dùng tiêu đề `X-Navigation-Session` và tham số `source_id` để tách lịch sử giữa các nguồn.
- `GET /api/metrics` báo số yêu cầu, số lần hàng đợi đầy và độ trễ.

Ứng dụng phân tích các khung hình đã thu nhỏ trong khi trình phát giữ độ phân giải gốc. Các overlay có thể bỏ sót hoặc nhận nhầm và phù hợp để xem lại video khi xe đã đỗ.

## Kiểm tra

```powershell
uv sync --locked --all-extras
uv run ruff check app
uv run pytest
```
