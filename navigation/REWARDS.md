# Reward/penalty riêng từng policy — usv_policy_v1

## Bổ sung sau yêu cầu Safety chỉ kiểm tra motor

Default train/evaluate nay dùng `motor_arbitration_v1` và `safety_mode=motor_only`.
PF/OA giữ nguyên các công thức USV phía dưới. Với Coordinator central:

`R_new = R_C - 0.5*rho*mean((a_coordinator-a_OA)^2)`
`            - 0.1*(1-rho)*mean((a_coordinator-a_PF)^2)`

`rho` vẫn là risk fraction từ clearance như công thức phía dưới. Hạng OA
khuyến khích tránh phá advice né vật cản ở vùng nguy hiểm; hạng PF khuyến khích
theo đường khi thoáng. Đây là tín hiệu reward **chỉ khi training**, không phải
Safety đổi action hoặc rule-based override. Đây là phần bổ sung NIMO được ghi
version rõ ràng, không giả là công thức nguyên xi của USV. Toàn bộ collision,
completion và các penalty nguồn vẫn giữ. Chưa khẳng định model mới tốt hơn.

Safety motor-only không nhìn obstacle, không predict collision và không dùng
RL; simulator collision telemetry vẫn chạy để môi trường cấp penalty. Vì vậy
zero-collision từ các thí nghiệm có shield cũ không chứng minh hành vi của mô
hình mới. Cần train lại các expert với contract mới rồi freeze trước train
Coordinator. Checkpoint thiếu field safety_mode được nhận diện là predictive
lịch sử, không tự động load vào motor-only. Motor backend thật vẫn chưa nối.

## Profile USV và kết quả lịch sử

Nguồn đối chiếu: `usv_multi_policy_rl/path_following/environment.py`,
`obstacle_avoidance/environment.py`, `coordinator/integrated_training_environment.py`
và `config.py`. Triển khai NIMO tại `rewards.py`; môi trường gọi đúng nhánh
PF/OA/Coordinator, không còn dùng một reward giản lược chung làm mặc định.
Không mang disturbance, residual penalty hoặc động học lực/mô-men tàu sang UGV.

## Đại lượng và phép đổi

Giữ các hệ số reward nguồn. Dùng `s=0.1 m_NIMO/m_USV` làm tỷ lệ simulator
được công bố trước train, **không phải số đo hiệu chuẩn robot**:

- `p = (d_before - d_after)/s`: tiến độ tới waypoint vừa tác động.
- `d = distance_to_active_target/s`, `c = signed_CTE/s`.
- `h`: heading error tới target, wrap[-π,π]; `b`: obstacle bearing, rad.
- `g`: khoảng hở footprint–circle, m; `D=1+g/s` là khoảng cách quy đổi,
  với `D=1` ứng với va chạm footprint. Penetration âm tiếp tục làm proximity
  nặng hơn; đây là phép dùng signed clearance, không phải khoảng cách center tàu.
- `a=[a_vx,a_vy,a_wz]` normalized, trước Safety. `n`: số waypoint vừa đạt.
  `S,C`: success/collision; môi trường không đánh dấu success khi có collision.

Góc giữ rad, normalized action giữ[-1,1]. L2 action là regularization cho
body-velocity command, không phải năng lượng vật lý/Joule hay lực đẩy USV.
Các ngưỡng patience nguồn giữ10 **step**; với dt_NIMO=.1s là1s, khác .5s của
USV dt=.05s. Không tuyên bố parity động học hoặc thời gian vật lý giữa hai xe.

Progress, heading và CTE được tính với target **trước** chuyển waypoint; việc
đạt waypoint không được tạo nhảy khoảng cách sang target mới trong reward.

## PF

`R_PF = 2p - 0.1|c| - 0.1|h| - 0.01 + 10n + 50S`

Giữ progress, CTE, heading, step, waypoint và final bonus của PF nguồn.
Không tự thêm OA action/clearance/collision term vào PF. Collision vẫn kết thúc
episode theo Safety/simulator, nhưng PF reward không có collision penalty
riêng như source PF. Default PF train trong world không obstacle.

## OA

Đặt `L=max(0,8-D)/8`, `F=max(0,1-|b|/(π/2))`, `P=max(0,5-D)/5`.

`R_OA = 4p + 0.1 L F |a_wz| - 0.5P - 0.15|h| - 0.005||a||² - 0.005 + 200S - 100C`

Chuyển đúng trục yaw nguồn `action[1]` thành NIMO `action[2]`; L2 mở rộng từ
2 thành3 action mecanum. Không sáng tạo thêm lateral-turn bonus. Điều này
bảo tồn reward yaw của nguồn, chưa khẳng định tối ưu cho holonomic strafe.
OA nguồn đi một goal; NIMO dùng progress tới active waypoint nhưng chỉ có
success bonus khi hoàn thành toàn route, không thêm intermediate waypoint bonus.

## Coordinator

`rho=clip((4-D)/(4-1),0,1)`.

`R_C = 6p - 0.05d - 0.1(|h|+|c|) - 20rho² - 0.02 + 40n + 200S - 300C`
`      - P_stall - P_reference - P_conflict - P_riskOA - P_recovery - P_stop`

Authority từng trục là `[PF,OA,STOP]`. Chỉ proposal của Coordinator được
shaping; penalty không thay authority, không bỏ qua Safety.

| Penalty | Công thức / điều kiện giữ từ nguồn | Mặc định ở NIMO central |
|---|---|---|
| Stall | .15 sau10 step khi D≥3.5,d>2,speed/s<.05,abs(p)<.01 | Bật |
| PF reference | .1||a-aPF||² khi direct,D>4.5,p>.01,PF translation norm>.2 | 0 vì central |
| Avoidance conflict | 2 rho clip(disagreement/2) clip((abs(OA_yaw)-.5)/.5) clip((PF_yaw_authority-.5)/.5) | 0 vì chỉ blend |
| Risk OA | .25 rho clip((disagreement-.5)/1.5) clip((abs(OA_yaw)-.5)/.5) clip((PF_yaw_authority-.6)/.4) | Tắt, đúng cờ source default |
| PF recovery | .05 clip((.35-PF_translation_authority)/.35) sau10 step an toàn, chưa xong, ít progress và PF authority<.35 | Bật |
| STOP suppression | .05 clip((STOP_translation_authority-.35)/.65) sau10 step an toàn, chưa xong, ít progress và STOP authority>.35 | Bật |

`clip` trong bảng là clip[0,1]; disagreement=abs(PF_yaw-OA_yaw). An toàn cho
recovery/STOP là D>4.5, chưa xong là d>2, ít progress là abs(p)<.01.
Counter reset khi điều kiện không còn đúng và khi reset episode.

USV recovery chỉ xét surge; NIMO xét translational speed norm và authority
trung bình vx/vy có trọng số abs(PF_vx/PF_vy), để không coi strafe là đứng yên.
Nếu PF translation bằng0 thì dùng trọng số .5/.5. NIMO STOP không bị cap.5
như NONE của nguồn; denominator cho STOP penalty đổi từ(.5-.35) thành(1-.35),
vẫn bounded[0,.05]. Không thay decoder hay ép Safety phải nhường quyền.

Các term direct/blend và risk opt-in đều đã có/test; không bật vô điều kiện
chỉ để nói rằng có nhiều penalty. Profile được triển khai từ reusable Central,
không tự nhập các reward/Recovery experiment đã bị từ chối trong repo nguồn.

## Version, telemetry và tái lập

- Mặc định mới: `--reward-profile usv_policy_v1`.
- `legacy_shared_v1` giữ nguyên reward giản lược để tái lập đối chứng; không
  phải default hay tên khác của reward nguồn.270 actual transition PF/OA/C đã
  so sánh với source snapshot campaign cũ: state/reward/termination khớp.
- Checkpoint ghi reward profile. Checkpoint lịch sử thiếu field được nhận diện
  rõ là legacy; train Coordinator mới từ expert legacy bị từ chối. Runtime
  có thể load model lịch sử rõ ràng, không suy ra nó đã train reward mới.
- Mỗi step `info.reward_terms` ghi mọi thành phần và tổng; `reward_counters`
  ghi stall/recovery/STOP. Traces đánh giá giữ các term để điều tra failure.
- Unit checks đối chiếu trực tiếp source PF, source OA expressions và source
  central-risk helper bằng AST; kiểm tra số học độc lập, bonus, collision,
  mode gates, patience/reset, target switch và checkpoint profile mismatch.

Campaign cũ và snapshot giữ ở `runs/control_campaign_v1/`. Campaign dùng reward
riêng: `runs/policy_reward_campaign_v1/`, plan đóng băng trước train150 episode
cho mỗi policy, rồi so hai bộ final checkpoint trên cùng32 seed mới30001–30032.
Không dùng kết quả evaluation để sửa hệ số rồi vẫn gọi nó là test chưa đụng tới.
Reward đúng cấu trúc nguồn không bảo đảm model giỏi hơn; kết quả thực phải đọc
ở report/log campaign. Vấn đề dung sai waypoint12cm/move10cm và motor adapter
không nằm trong thay đổi reward này, vẫn chưa được giải quyết/triển khai.

## Kết quả đã xác minh

Đã train mới150 episode cho mỗi PF/OA/Coordinator, cùng budget/seed42 với
đối chứng lịch sử; test cố định30001–30032 được khai báo trước train.

| Mode | Legacy shared | USV policy-specific | Fixed / Regressed |
|---|---:|---:|---:|
| PF-only | 27/32 | 28/32 | 1 / 0 |
| OA-only | 30/32 | 31/32 | 1 / 0 |
| Equal fusion | 29/32 | 29/32 | 1 / 1 |
| Learned coordinator | 29/32 | 29/32 | 1 / 1 |

Mọi nhánh0 collision trong simulator với Safety bật; Coordinator mới3 timeout.
Chưa có bằng chứng reward mới tăng success của Coordinator. OA31/32 không
được dùng để chọn lại model theo test.32 tests pass; đã cộng lại từng reward
term trên3.500 bước Coordinator thực tế và kiểm tra270 transition legacy so
với source snapshot. Artifacts: campaign `plan.json`, `comparison.json`,
`evaluate_{legacy,policy_specific}/`, `{pf,oa,coordinator}/final.pt`.
Không gửi lệnh motor và không thay đổi SLM/Decision hoặc repo USV nguồn.

Ngân sách đối chứng là cùng150 episode/horizon300, không phải cùng số
transition/update: reward mới có16422/23269/19145 update PF/OA/C, legacy có
15148/19006/18967. Không suy ra lợi ích nhân quả theo equal-compute từ chênh
lệch1 case; cần matched-step/multiple-seed campaign riêng nếu nghiên cứu điều đó.

## Anticipatory OA and arbitration experiment — motor_anticipatory_v2

Added2026-12-06. This is an explicit experimental extension of the separate
USV-derived rewards, not a claim that the following coefficients came from USV.
Legacy, usv_policy_v1 and motor_arbitration_v1 remain unchanged. Defaults remain
motor_arbitration_v1; select this profile explicitly in CLI tools or its bundle.
PF reward is unchanged. No Safety, actor dimensions or fusion equations change.

Training-only `predicted_risk(action,state,circles,config)` first applies the
existing speed/acceleration limits to the proposed action. For each circle,
project relative constant velocity over
H = sensor_timeout + max(1 second, commanded_speed/acceleration).
Let r=obstacle_position-robot_position, u=obstacle_velocity-commanded_world_velocity.
t=clip(-r·u/(u·u),0,H), or0 for zero relative velocity.
g=||r+t*u||-obstacle_radius-robot_radius.
q=max_over_obstacles clip((margin+0.12m-g)/(margin+0.12m),0,1), empty scene0.
q is an uncalibrated risk score, not a collision probability. Future yaw,
unknown accelerations and sensor errors are not modelled. Inputs are from the
pre-action snapshot and proposed command, never a future simulator label.

- OA keeps its source reward and adds `-8*q_command² -200*collision`, bringing
  its total terminal collision cost to300. PF retains its separate objective.
- Coordinator keeps its source central objective and adds `-8*q_command²`.
  Replace motor-v1's unconditional near-obstacle OA preference with
  `-2*max(q_PF-q_OA,0)*mean((a-a_OA)²)` and
  `-[2*max(q_OA-q_PF,0)+0.1*(1-max(q_PF,q_OA))]*mean((a-a_PF)²)`.
  These expert alignment terms apply only to central mode. When both experts
  are equally high-risk, neither receives an alignment target. The existing
  terminal collision cost remains300. Actual fused-command prediction cost
  applies to the executed advice even when mixtures behave differently from
  either complete expert proposal.

No predicted command is substituted into control and no obstacle veto is
introduced. Motor-only Safety still ignores obstacles. Policy optimization
must learn the behaviors; simulator swept-collision detection still terminates
and penalizes actual contact. Tests explicitly verify collision is not hidden.

Frozen motor-v1 and anticipatory-v2 experts share the same PF9/OA24 body-action
contracts and motor-only config. `expert_policies` explicitly permits those
profiles for a v2 Coordinator; other profile expectations remain strict.
Each selected expert's own profile and checkpoint hash must be recorded. A
Coordinator reward version need not force retraining an unchanged PF reward.

Experiment `python -m navigation.improve_avoidance` fixes three training seeds
and80,000 updates per stage/seed. OA selection precedes Coordinator training.
Training alternates original scene resets with reachable static encounters,
initial speed0.12–0.28m/s, random lateral offset, mandatory targets clear and
initial surface gap greater than stopping distance plus margin. Training seeds
are separate from development91001–91128 and final93001–93256. Selection
includes the incumbent and rejects higher development collision counts.
Reward, curriculum and compute all change relative to the incumbent; results
cannot isolate the reward's contribution without another controlled ablation.

## Development-driven retry — motor_anticipatory_v3

v2 failed OA development: seeds42/7 each0 successes/0 collisions/128 timeouts;
seed123=0 successes/2 collisions/126 timeouts. Incumbent fallback was retained.
The campaign was stopped during early Coordinator training before any final
scenario was evaluated. All failed artifacts/source snapshots remain in
runs/avoidance_authority_v2/. This is a failed configuration, not progress.

v3 retains the same forecast and relative-expert alignment equations but
reduces command prediction cost8*q² to1*q² for OA and Coordinator. OA extra
collision penalty decreases200 to100 (total collision cost200); OA step cost
increases0.005 to0.02. Coordinator terminal cost300 and its source objective
remain unchanged. These remain separate policy rewards. Previous profiles
are preserved; defaults still motor_arbitration_v1, v3 explicit.

`python -m navigation.finetune_avoidance` starts from existing motor-v1 OA and
full47 seed7 Coordinator, importing actor/critics/targets only. Replay and
optimizers are fresh; entropy alpha resets0.05 and actor LR is0.0001. This is
weights-only fine-tuning, not an exact resume. Exploration follows the loaded
stochastic actor instead of random-action warmup. Three ordinary training
scenes alternate with one feasible encounter; PF remains frozen. Snapshots
10k/30k/60k per seed42/7/123 are predeclared. Select OA first on development,
then Coordinator/combined bundle with incumbent and transfer-only alternatives.
Reject candidates that increase development collisions or reduce successes;
freeze choices before final93001–93256, untouched by stopped v2. Reusing
91001–91128 for this development retry is intentional model selection, not a
held-out test result. v3 explicitly supports compatible frozen motor-v1/v2/v3
experts and records their individual hashes/profiles.
