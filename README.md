# NIMO — Local Robot Assistant

NIMO là dự án trợ lý robot chạy cục bộ, kết hợp mô hình ngôn ngữ nhỏ tự phát
triển, nhận dạng giọng nói, thị giác máy tính, điều hướng và các công cụ Rust.
Mục tiêu là xử lý lệnh trên phần cứng hạn chế, đồng thời giữ các module độc lập
để kiểm tra và đo hiệu năng.

**Trạng thái:** Ear + SLM + CV đã được triển khai và đo trên Raspberry Pi 5
16GB. Luồng tìm vật → tiếp cận → gắp → mang về đang ở mức prototype mô phỏng;
robot chưa tự tìm và mang một vật thật về.

## Kiến trúc

```mermaid
flowchart LR
    A[Microphone trên laptop] --> B[SSH / PCM16 WAV]
    B --> C[Ear: streaming ASR]
    C --> D[Parser rút gọn và kiểm tra lệnh]
    D --> E[SLM + Decision đã nạp sẵn]
    E --> F[Rust Skills / Tools]
    F --> G[Kết quả kế hoạch và âm thanh cảm xúc]
    H[Camera ROS trên Pi] --> I[CV: detector và bounding box]
    J[Runtime coordinator] -. điều phối tải .-> C
    J -. điều phối tải .-> I
```

- **Ear:** backend streaming Zipformer INT8 cho tiếng Anh; Whisper.cpp vẫn là
  lựa chọn riêng. Transcript được gửi về trước khi SLM xử lý xong.
- **Brain:** SLM tự phát triển cùng Decision Model, tổng ngân sách hiện tại
  **4.959.656 tham số**. ASR, CV và RL được tính riêng.
- **Eye:** detector YOLO mixed INT8, giữ nhận diện lớp và bounding box.
- **Navigation:** waypoint → PF/OA/Coordinator → MPC → giới hạn lệnh motor.
  Bộ A* mới tạo đường vòng trên bản đồ metric đã biết.
- **Arm/fetch:** FK/IK vị trí, quỹ đạo khớp và state machine nhiệm vụ đang được
  kiểm tra trên mô hình tay giả định 5 khớp định vị + kẹp.
- **Mouth:** âm thanh cảm xúc không lời; không dùng TTS.

SLM được nạp **trước khi runtime báo ready** và giữ trong RAM suốt phiên.
Trong lúc Ear nhận dạng, SLM chờ; parser chấp nhận lệnh thì SLM suy luận ngay.
CV 640px tiếp tục chạy song song, lượt 960px chờ đến khi phiên xử lý giọng nói
đã rảnh một giây. Mặc định client chỉ lập kế hoạch, không kết nối motor.

## Trạng thái và kết quả đo

Kết quả ngày **12/12/2026**, trên Pi 5 16GB, với 92 lượt gửi file WAV có sẵn
qua SSH; không tính thời gian thu microphone:

| Chỉ số | Kết quả |
| --- | ---: |
| Thời gian có transcript — trung vị / p95 / tối đa | 1,51s / 2,51s / 2,73s |
| Phản hồi đầy đủ gồm SLM — p95 / tối đa | 3,37s / 3,68s |
| Tốc độ suy luận CV | 3,94 lượt/giây |
| PSS các tiến trình trong một mẫu đo cuối | khoảng 900MiB |
| Swap tại mẫu đo đó | 0 |
| Khởi động toàn phiên, gồm model và camera | khoảng 15s, một lần mỗi phiên |

Cả 92 transcript giữ nguyên so với chạy riêng. Đây là kiểm tra độ ổn định khi
chịu tải, **không phải đánh giá độ chính xác 100%** hay bằng chứng vượt Whisper
Small trong mọi hội thoại. PSS ở bảng là một mẫu đo, không phải đỉnh RAM.

Các giới hạn hiện tại:

- Độ trễ quan sát camera p95 khoảng **465ms**, chưa đạt ngưỡng 250ms của dự án.
- Chưa đo toàn bộ Ear + SLM + CV + RL/MPC cùng hoạt động khi robot di chuyển.
- Prototype fetch dùng vị trí vật thể từ cảnh giả lập; xác nhận gắp/đặt là mock
  chỉ khi bật rõ. Chế độ mặc định dừng chờ backend tay được xác minh.
- Số DOF, kích thước và giới hạn tay thật chưa được xác nhận. Chưa điều khiển
  servo, xác minh gắp vật thật hoặc train RL cho tay trong phần phát triển này.

Chi tiết: [báo cáo runtime](ear/runs/runtime_integration_20261212/REPORT.md),
[báo cáo fetch](navigation/runs/fetch_v1/REPORT.md).

## Bắt đầu

### Clone và chuẩn bị dữ liệu

```bash
git clone https://github.com/vhnamdev/local_llm_assistant.git
cd local_llm_assistant
```

Repo chứa mã nguồn, test, cấu hình nguồn và tài liệu. **Dataset, checkpoint,
model tải về, bản build, SDK native và phần lớn kết quả thực nghiệm không nằm
trong Git.** Clone repo chưa đủ để chạy các lệnh cần model.

Chuẩn bị hoặc huấn luyện weights theo từng module, cùng manifest/bundle mà
pipeline tương ứng yêu cầu. Một số cấu hình thực nghiệm lưu đường dẫn cục bộ;
cần kiểm tra lại đường dẫn và danh tính checkpoint khi đổi máy. Không sao chép
binary x86 sang Pi ARM64.

Xem hướng dẫn thành phần thay vì coi đây là một bộ cài tự động cho mọi robot:

- [Triển khai Pi](deployment/README.md)
- [Streaming Ear và model/SDK](ear/ZIPFORMER.md)
- [Whisper.cpp](ear/README.md)
- [Eye và detector](eye/README.md)
- [Brain/inference](brain/inference/README.md)
- [Navigation](navigation/README.md)

### Dùng audio trên Pi đã triển khai

Cần Python, OpenSSH trên laptop và Pi đã có launcher `~/nimo/audio`, model,
SDK cùng camera ROS MentorPi. Từ PowerShell tại thư mục repo:

```powershell
py -m pip install numpy sounddevice
py ear/laptop_audio.py --host pi@raspberrypi.local --robot
```

Giữ phiên mở, nhấn Enter để thu âm. Model được giữ sẵn giữa các yêu cầu.
Backend robot hiện hỗ trợ tiếng Anh. Để thử file thay cho microphone:

```powershell
py ear/laptop_audio.py --host pi@raspberrypi.local --robot --wav command.wav --save-response response01.wav
```

Input là WAV PCM16 mono 16kHz, tối đa 500KB. Chọn tên output mới.
Xem [hướng dẫn Windows/audio](ear/WINDOWS_AUDIO.md) về cài đặt và giao thức.

### Kiểm tra planner, FK/IK và mission trên PC

Ví dụ môi trường Linux cho các test cơ bản không cần checkpoint:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy
python -m pip install -r navigation/requirements-simulation.txt
python -m unittest navigation.test_fetch -q
```

Demo sau cần thêm môi trường Torch, checkpoint/bundle navigation đã chuẩn bị
và Rust toolchain hỗ trợ edition 2024:

```bash
cargo build --manifest-path skills/Cargo.toml --bin nimo_skill_bridge
PYTHONPATH=brain python -m navigation.fetch_demo --report /tmp/fetch_guarded01.json
```

Mặc định demo tới vị trí tiếp cận và chờ backend tay. Dùng
`--mock-manipulation` chỉ để kiểm tra chu trình giả lập đi–về; nó không mô phỏng
tiếp xúc gắp và không chứng minh gắp thành công. Chọn report path mới mỗi lần.
Xem [hướng dẫn phát triển fetch/tay](navigation/FETCH_DEVELOPMENT.md).

## Cấu trúc repo

| Thư mục | Nội dung |
| --- | --- |
| `brain/` | Model, tokenizer, chuẩn bị dữ liệu, training, Decision và inference |
| `ear/` | Adapter ASR, client audio và runtime SSH |
| `eye/` | Detector, camera bridge và runtime CV |
| `mouth/` | Âm thanh cảm xúc và player |
| `navigation/` | RL/MPC, planner, mô phỏng và prototype fetch/tay |
| `skills/` | Rust Skills và dispatcher |
| `tools/` | Các primitive/tool Rust |
| `deployment/` | Launcher và hướng dẫn triển khai Pi |

Đọc [GOAL.md](GOAL.md) để nắm mục tiêu và ràng buộc;
[PROJECT_STATUS.md](PROJECT_STATUS.md) ghi bằng chứng, tiến độ và việc còn thiếu.
Các mục lịch sử trong tài liệu không thay thế trạng thái mới nhất.
