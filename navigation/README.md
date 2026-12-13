# NIMO multi-policy navigation

**2026-12-12 — phát triển fetch/tay:** thêm A* cho bản đồ metric đã biết, state machine tìm→tiếp cận→gắp→về→đặt và FK/IK vị trí từ tay concept5 khớp+kẹp. Demo chạy Rust waypoint thật cùng frozen RL+MPC; gắp/đặt chỉ là xác nhận mock khi bật rõ. Mặc định dừng chờ backend tay. Chưa sửa schema SLM hay bật tay thật; chưa train RL cho tay. Xem [FETCH_DEVELOPMENT.md](FETCH_DEVELOPMENT.md). Các mục bên dưới là lịch sử.

**Hiện tại — terminal điều khiển MuJoCo3D:** nhập `/route` để chạy9 waypoint
giữa10 vật cản; `/wp 3` để chọn điểm; lệnh tiếng Anh qua SLM và Rust. Có đường
xe→đích, tuyến waypoint, vệt xe và log PF/OA/Coordinator/MPC/motor. Tuyến vòng
hoàn thành9/9 trong69s, không va chạm; ca dày đặc timeout vẫn giữ riêng.
Xem [MUJOCO_CONSOLE.md](MUJOCO_CONSOLE.md) để chạy và nhập lệnh.

**Mới nhất — MuJoCo3D có cánh tay:** đã chạy trực tiếp SLM → Rust Skills →
RL+MPC → actuator/vật lý MuJoCo, kèm tay6 servo giữ tư thế. Ca né vật cản với
tay hoàn thành9,6s sau hiệu chỉnh servo theo khối lượng; hai lần timeout trước
đó được giữ lại.87 test Python qua. Đây là đế holonomic phẳng với bánh minh
họa; chưa có vật lý con lăn Mecanum, va chạm tay hay IK/gắp đồ.
Xem [MUJOCO_REPORT.md](MUJOCO_REPORT.md) để mở3D hoặc xem GIF đã xuất.

**Mới nhất — đã nối qua Rust Skills/Tools thật:** luồng mặc định SLM → Rust
dispatcher → skill → metric tool → RL+MPC trong Python → Safety motor → mô phỏng.
Không còn tự chuyển lệnh SLM thành mục tiêu trong Python khi bỏ qua Rust.
Thiếu/lỗi/treo executable sẽ từ chối lệnh; STOP có đường độc lập.
Hai cấu hình vẫn42/42 ca kiểm tra,26/26 chuyển động,0 va chạm;79 test Python,
6 test Rust và Clippy qua. Xem [báo cáo Rust](RUST_SKILLS_INTEGRATION_REPORT.md)
và [build/chạy](../brain/inference/README.md). Chưa nối motor thật/đo trên Pi.

**Lịch sử — nối Python ban đầu:** SLM sinh lệnh có cấu trúc,
adapter kiểm tra rồi chuyển thành mục tiêu di chuyển/quay. Cả SLM thường và
SLM+Decision cố định qua42/42 ca kiểm tra tích hợp, gồm26/26 ca chuyển động,
không va chạm;73 test tự động qua. Đây là bộ hồi quy có chủ đích, chưa chứng
minh99% trên lệnh mới. Đoạn cuối/quay tại chỗ dùng điều khiển tư thế, Safety
vẫn chỉ kiểm tra motor. Rust Skills và motor thật chưa được nối.
Xem [SLM_INTEGRATION_REPORT.md](SLM_INTEGRATION_REPORT.md) và
[cách chạy](../brain/inference/README.md).

**Lịch sử — thử bỏ MPC khỏi đúng policy train với MPC:** trên1.000 ca mới,
policy đó chạy một mình873 thành công/125 va chạm/2 timeout (**87,3%**); giữ
MPC1000/0/0; MPC-only1000/0/0. Policy trước fine-tune chạy riêng939/58/3.
Không được hiểu pipeline100% là RL đã học tự chạy100%. Model hiện phụ thuộc
MPC; xem [MPC_REMOVAL_REPORT.md](MPC_REMOVAL_REPORT.md). Không train lại/đổi
checkpoint, Safety vẫn motor-only, chưa chạy xe thật.

**Lịch sử — control campaign hoàn tất:** cùng1.000 tình huống mới, RL thuần
936 thành công/61 va chạm/3 timeout; RL+PID941/57/2; RL+MPC trực tiếp và bản
train với MPC đều1000/0/0. Goal-only MPC cũng1000/0/0, nên đây là hiệu quả của
control trong benchmark, không phải accuracy99% của riêng RL. OA hồi phục,
phân quyền nguyên lệnh và reward mới đã thử; các bản không thắng development
được giữ làm đối chứng, không ghi đè model cũ.56 test qua; chưa chạy xe thật.
Xem [CONTROL_CAMPAIGN_REPORT.md](CONTROL_CAMPAIGN_REPORT.md) và
[CONTROL_PIPELINE.md](CONTROL_PIPELINE.md) cho toàn bộ6 bước, cấu hình và giới hạn.
`--fusion axis|whole`, `--mpc` và profile `motor_progress_recovery_v4` là lựa chọn
rõ ràng; default vẫn tương thích model cũ. Driver motor/ROS2 chưa tích hợp.

Lịch sử trước control: OA/Coordinator fine-tune với reward riêng `motor_anticipatory_v3`.
Trên256 ca mới cùng nhau, bộ cũ234 thành công/22 va chạm/0 timeout; bộ mới
242/14/0 (**94,53%**). OA mới chạy riêng240/3/13: Coordinator vẫn đánh đổi
va chạm lấy tiến độ. Chưa99%, chưa dùng motor thật.49 test qua; xem
[AVOIDANCE_AUTHORITY_REPORT.md](AVOIDANCE_AUTHORITY_REPORT.md).
Profile v3 phải chọn rõ; default CLI vẫn giữ motor_arbitration_v1 để tương thích.

**Vai trò mới theo yêu cầu chủ dự án:** Safety mặc định là `motor_only`, một
bộ kiểm tra giới hạn lệnh motor không có RL và không nhận dữ liệu vật cản.
`motor_limits(command,current_velocity,config)` kiểm tra finite, giới hạn vận
tốc/gia tốc; cancel/E-stop/deadline/watchdog vẫn phải có. OA và Coordinator chịu
trách nhiệm tránh va chạm. Simulator vẫn phát hiện collision và kết thúc episode
để tính penalty, không dừng hộ policy bằng collision shield.

State Coordinator hiện47 chiều. Thí nghiệm lịch sử giữ PF/OA cố định, cùng số lượt
cập nhật qua3 seed chọn bản full47 seed7 bằng development; trên128 ca mới đạt
117 thành công/9 va chạm/2 timeout, so với đối chứng109/17/2. Chưa đạt99%,
chưa dùng motor thật. Xem [STATE_ABLATION_REPORT.md](STATE_ABLATION_REPORT.md).

Profile mới `motor_arbitration_v1` giữ reward PF/OA riêng; Coordinator giữ
reward nhiệm vụ/va chạm nguồn và thêm penalty mềm bám OA khi có rủi ro, bám PF
khi đường thoáng. Không thay hành động hoặc authority ở inference. Chế độ
`predictive` chỉ còn để tái lập kết quả cũ và phải chọn rõ bằng `--safety-mode
predictive`. Những đoạn mô tả collision guard/kết quả shielded bên dưới là
lịch sử, không phải hành vi mặc định mới. Thông số body twist chưa thay thế
được kiểm tra RPM/current/temperature thực của wheel driver chưa tích hợp.

Reward vẫn **riêng từng policy**: `usv_policy_v1` là bản port USV trước đó;
default mới `motor_arbitration_v1` bổ sung mục tiêu phân quyền Coordinator.
Xem [REWARDS.md](REWARDS.md) cho công thức, hệ số, scale/gating và telemetry.
Checkpoint cũ campaign v1 là reward giản lược `legacy_shared_v1`; để tái lập
evaluation cũ phải truyền `--reward-profile legacy_shared_v1`. Không trộn expert
legacy vào Coordinator train với reward mới. Các chỉ số cũ không phải kết quả
reward riêng. User yêu cầu port reward được thực hiện sau campaign ban đầu.

Port kiến trúc từ `../usv_multi_policy_rl`: **PF SAC + OA SAC → Coordinator SAC
→ Safety → vận tốc thân robot**. Không có policy disturbance, residual hoặc
residual gate. Repo USV, checkpoint cũ, SLM và Rust Skills/Tools được giữ nguyên.

Đây là controller/simulator Python nằm trong dự án NIMO, không phải Rust runtime
mới. NIMO chưa được nối ROS2/motor bởi thay đổi này. Checkpoint USV không tương
thích động học, observation hoặc action của NIMO; các policy phải train lại.

```mermaid
flowchart LR
  S[Skills: route + cancel] --> N[NavigationController]
  O[Odometry + metric obstacles + freshness] --> P[PF SAC: 9 → 3]
  O --> A[OA SAC: 24 → 3]
  P --> C[Coordinator SAC: 47 → 9]
  A --> C
  O --> C
  C --> F[PF / OA / STOP: axis or whole command]
  F --> K[Optional Control: body PID / shooting MPC]
  O --> K
  N --> K
  K --> G[Motor-only Safety]
  N --> G
  G --> V[Validated body vx / vy / wz]
  V -. adapter chưa triển khai .-> R[Rust Tools / ROS2]
  E[E-stop / cancel / watchdog] --> G
```

## Hợp đồng

- Pose/velocity: `[x, y, yaw, vx_body, vy_body, wz]` trong world frame chung
  cho pose/waypoints/obstacles. Đơn vị m, s, rad. `vx` tiến, `vy` trái, `wz`
  quay ngược chiều kim đồng hồ. Body velocity phải chuyển từ odometry đúng frame.
- Waypoints: Nx2 hữu hạn, đúng thứ tự bắt buộc; không bỏ qua waypoint chưa đến.
- Obstacles: Nx5 `[x, y, radius, vx_world, vy_world]`, bán kính dương, metric.
  Snapshot cảm biến phải đầy đủ theo phạm vi an toàn: `[]` nghĩa là đã quan sát
  không có vật cản, không phải cảm biến mất dữ liệu. Bounding box YOLO không
  tự cung cấp khoảng cách metric; cần sensor/ước lượng đã kiểm chứng.
- PF observation9: goal-body xy/range, signed CTE, sin/cos heading error,
  normalized body vx/vy/wz, waypoint progress. PF đề xuất normalized body twist3.
- OA observation24: PF9 + ba circle gần nhất, mỗi circle gồm body dx/dy/range,
  relative body vx/vy/max_speed, radius/range. Empty slots có sentinel range1.
  Simulator kiểm tra collision với tất cả circle; Safety motor_only không xét vật cản.
- Coordinator observation47: OA24 + PF3 + OA3 + environment17 (chi tiết tại
  [COORDINATOR_STATE.md](COORDINATOR_STATE.md)); action9 gồm ba nhóm logits
  `[PF, OA, STOP]` cho vx, vy, wz. Softmax beta3 theo từng trục. STOP là zero
  advice, không phải expert thứ ba; E-stop thực sự bypass mọi policy/blend.
  Mode `whole` lấy expert có điểm trung bình cao nhất rồi chọn nguyên PF/OA/STOP.
- Execution contract tách biệt Config vật lý: fusion + control. Checkpoint mới
  ghi rõ execution; loader từ chối sai mode/control. Xem CONTROL_PIPELINE.md.
- Neural SAC: Gaussian tanh actor, twin critics/targets, replay, entropy tuning,
  soft target update. Actor/Critic được copy nguyên từ nguồn PF USV; SAC update
  theo cùng phương trình. Model có hidden64, chạy CPU, không cần Gymnasium.
- Time-limit truncation vẫn bootstrap Bellman; chỉ collision/goal terminal
  cắt target. PF/OA dùng observation riêng, reward progress/path/clearance;
  coordinator train trong cùng world với hai expert inference-only đóng băng.

Actor parameters: PF5,190 + OA6,150 + Coordinator8,402 = **19,742**. Đây là
controller chuyên biệt, báo riêng với ngân sách <5M SLM+Decision. Checkpoint
train còn chứa critics; kích thước/latency thực tế trên Pi chưa được đo.

## Simulator và Safety trước thay đổi vai trò (lịch sử)

Phần swept-circle collision gate trong mục này chỉ còn dùng ở mode predictive
để tái lập kết quả cũ; motor_only không gọi bộ kiểm tra vật cản này.

`core.Config` có giá trị **chưa hiệu chuẩn**: dt.1s, max linear norm.3m/s,
yaw.8rad/s, acceleration.4m/s², yaw acceleration1.6rad/s², radius.2m,
margin.08m, waypoint radius.12m, perception timeout.25s, route timeout30s.
Đây là body-velocity kinematics có giới hạn gia tốc, không có mô hình lực đẩy
USV, dòng chảy/gió/disturbance, wheel slip hoặc motor dynamics.

Safety dùng footprint tròn và relative swept-circle check trong horizon gồm
dt, sensor timeout và thời gian phanh ước lượng. Camera/odometry cũ, tương lai,
NaN, policy lỗi, quá thời gian tính toán, task timeout, E-stop/cancel đều trả0.
Mặc định `perception_valid=False`; thiếu dữ liệu không được hiểu là đường trống.
E-stop latch phải được clear rõ ràng và cấp lại route; không tự resume route cũ.
Nếu hủy task/đổi route trong lúc tính policy, kết quả đang tính bị loại.

Đây không phải chứng nhận tránh va chạm: vật thể lao vào robot đứng yên vẫn có
thể va chạm; braking/footprint chưa đo, sensor có thể thiếu vật cản. Guard có
thể dừng bảo thủ và tạo timeout/local minimum. Hardware watchdog và đường E-stop
độc lập phải thực thi dưới lớp Python. Race giữa tính lệnh và gửi actuator cần
được adapter thực tế xử lý; hiện controller không gửi lệnh actuator nào.

## Train lần lượt

Từ root NIMO, dùng môi trường `local_llm` đã có numpy/torch. Không cần dependency
mới. Mỗi lệnh yêu cầu run-dir mới; không ghi đè checkpoint. Ví dụ cho các run
mới (chưa chạy campaign đầy đủ):

```bash
python -m navigation.train --stage pf --episodes 100 --run-dir navigation/runs/pf_v1
python -m navigation.train --stage oa --episodes 100 --run-dir navigation/runs/oa_v1
python -m navigation.train --stage coordinator --episodes 100 \
  --pf navigation/runs/pf_v1/final.pt --oa navigation/runs/oa_v1/final.pt \
  --run-dir navigation/runs/coordinator_v1
python -m navigation.evaluate \
  --pf navigation/runs/pf_v1/final.pt --oa navigation/runs/oa_v1/final.pt \
  --coordinator navigation/runs/coordinator_v1/final.pt \
  --episodes 20 --seed 10001 --report-dir navigation/runs/eval_v1
```

Final checkpoints, không chọn best theo final evaluation. Save có contract,
stage, config, network weights và metadata; đây **không phải optimizer/replay
resume**. Không đổi giới hạn config hoặc lén dùng checkpoint USV khi load.
Logs ghi source hashes, training seed, reward, collision/success/timeout và
expert hashes. Evaluation so sánh PF-only, OA-only, equal fusion, learned
coordinator trên cùng seed/route/obstacle/horizon, cùng Safety; xuất traces.
Mọi mode đều giữ Safety; collision0 không tự chứng minh policy giỏi.

## Giao diện cho Rust Skills/Tools sau này

```python
from navigation.controller import NavigationController
from navigation.sac import SAC
from navigation.core import Config
from dataclasses import asdict

cfg = Config()
pf = SAC.load('navigation/runs/pf_v1/final.pt', 'pf', asdict(cfg))
oa = SAC.load('navigation/runs/oa_v1/final.pt', 'oa', asdict(cfg))
central = SAC.load('navigation/runs/coordinator_v1/final.pt', 'coordinator', asdict(cfg))
controller = NavigationController(pf.act, oa.act, central.act, cfg)
controller.set_route([[1.0, 0.0], [1.0, 1.0]], start=[0.0, 0.0])
# state/circles/stamp phải đến từ adapter metric đã kiểm chứng, cùng clock/frame.
body_velocity, telemetry = controller.command(
    state, circles, stamp=stamp, perception_valid=perception_valid)
# Chưa có actuator publisher; không gửi body_velocity lên robot trước hiệu chuẩn.
controller.cancel()  # caller phải gửi lệnh halt ngay qua đường stop độc lập
```

Skills quản lý task/route, preconditions và kết quả; Tools nối odometry,
perception, ROS2 và drive controller. Không sửa JSON skill schema của SLM và
không biến WP policy thành skill mới tự động. Adapter phải xác nhận stop/cancel,
stale frames, watchdog, liveness và giới hạn bánh xe trên robot thật.

## Kiểm chứng

Thí nghiệm tăng tỷ lệ thành công: `python -m navigation.improve_coordinator`.
Lệnh đã được chạy trong `runs/coordinator_improvement_v1/` và từ chối ghi đè.
Giữ nguyên PF/OA và reward/Safety, train3 seed Coordinator x300 episode, chọn
bằng64 development cases rồi đóng băng trước128 final cases khác. Không diễn
giải train success hoặc so các cohort khác nhau như cùng một phép đo accuracy.

```bash
python -m unittest navigation.test_navigation -v
```

15 tests: frame/waypoint order, observation/action sizes, speed/acceleration,
authority/STOP, swept/moving collision, stale/invalid perception, cancel trong
inference, deadline/latch, checkpoint contract, SAC gradients, timeout bootstrap
và chạy đủ hai waypoint bằng reference feedback trong world không vật cản.
Reference feedback chỉ dùng trong test, không giả làm learned policy.

Đã chạy smoke PF→OA→Coordinator: mỗi stage2 episode x64 step, có gradient
updates và round-trip checkpoint. Run `port_smoke_v1` được giữ làm bản sơ bộ;
v2 là mã cuối với random waypoints được giữ ngoài obstacle envelope, có route
timeout và horizon evaluation300. Đây là short training, chưa đủ chất lượng
điều khiển. Xem `runs/port_smoke_v2/` và NAVIGATION_STATUS.md; không triển khai
checkpoint smoke lên robot. Repo USV và thư mục disturbance gốc không bị xóa.
