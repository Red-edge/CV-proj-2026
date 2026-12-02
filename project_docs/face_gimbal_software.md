# 双轴人脸归中云台

本次实现沿用仓库 C++ 路径的分层：视觉外环产生角速度需求，独立的电机速度控制层负责反馈、限速和通信。新增独立的 `cvproj_gimbal`，通过桥接脚本接收已经部署的 `face60` 人脸坐标，不另占相机，也不重复运行检测模型。

当前交付范围是软件、参考视频回放和虚拟云台闭环。电机 ID、yaw/pitch 对应关系、正反方向、机械零点、行程及驱动器看门狗留到硬件联调时确认。默认配置不打开 CAN，不使能电机。

## 数据链路

```text
face60 /events 人脸坐标 ─┐
                        ├─ face_gimbal_bridge.py ─ cvproj_gimbal
参考片逐帧检测结果 ──────┘                         ├─ TwoAxisGimbalServo
                                                  ├─ 虚拟云台反馈（默认）
                                                  └─ SocketCAN 双轴适配（待标定）
```

- `cpp/include/cvproj/two_axis_gimbal.hpp`：不依赖相机或 CAN 的双轴控制接口。
- `cpp/src/two_axis_gimbal.cpp`：目标有效性、像素到视线角转换、PID、速度/加速度和限位保护。
- `cpp/src/gimbal_main.cpp`：控制循环、虚拟电机、配置检查和结构化遥测。
- `cpp/src/socketcan_gimbal.cpp`：复用仓库的速度驱动和反馈解析，扩展双轴反馈路由。
- `scripts/face_gimbal_bridge.py`：实时 SSE/参考片输入、目标关联和进程生命周期。

旧的 `cvproj_capture` 路径保留。原 Python 实验版本中的固定时间积分、硬编码反馈 ID 和安装方向不能作为本次硬件标定结果。

## 归中控制

目标误差定义为目标中心减去画面中心。图像原点在左上角，x 向右、y 向下；`width/2`、`height/2` 为默认光学中心。有标定内参时使用焦距和主点，没有时使用可配置视场角估算：

```text
fx = width / (2 * tan(horizontal_fov / 2))
fy = height / (2 * tan(vertical_fov / 2))
水平视线误差 = atan2(target_x - center_x, fx)
垂直视线误差 = atan2(target_y - center_y, fy)
```

两轴分别计算受限角速度。虚拟云台约定 yaw 向右为正、pitch 向上为正；真实机构的电机方向另外配置。控制器包含进入/退出死区，避免目标在中心附近来回抖动；目标关联优先保持原目标，避免多人时随置信度波动跳转。

保护覆盖：无目标、过期或重复画面、输入中断、非有限数、反馈丢失、速度/加速度上限、软件行程和接近限位的制动。反馈故障等严重条件锁定未使能状态，不能靠下一帧自动恢复电机动作。软件保护不能替代真实驱动器的通信看门狗和机械限位。

## 输入与测试口径

实时模式使用 RK3588 本机 `/events` 的采集时间戳，避免将网络接收时刻当成采集时刻。参考片保持 `source=demo` 标识，且只能进入无 CAN 的模拟后端。实时无人脸或相机不可用时，软件验证可以选用已保存的参考片，不需要用户持续站在镜头前。

已有视频只有原来录制的视角，不会因虚拟电机输出而改变，因此：

1. 参考片回放验证坐标传递、目标关联、两轴指令与保护逻辑。
2. 闭环归中是否收敛，用会随虚拟云台转动而重新生成观测值的合成场景验证。
3. 这两项都不等于真实电机闭环测试，也不证明机械方向或行程已标定。

参考片：`/home/rededge/codex_projects/face60/demos/reference_face_10s.mp4`，对应逐帧检测结果为 `reference_baseline_analysis.json`。该输入含 605 帧、720×540、60.5fps、10 秒。

## 构建与运行

在 RK3588 上使用独立构建目录，避免覆盖仓库中已有构建结果：

```bash
cmake -S . -B build-gimbal -DCMAKE_BUILD_TYPE=Release \
  -DCVPROJ_ENABLE_ARAVIS=OFF -DCVPROJ_ENABLE_HIKROBOT_MVS=OFF \
  -DCVPROJ_ENABLE_REALSENSE=OFF
cmake --build build-gimbal -j4
ctest --test-dir build-gimbal --output-on-failure
```

运行虚拟闭环归中（不会打开 CAN）：

```bash
./scripts/run_face_gimbal.sh --simulate --seconds 10
```

读取当前实时输入；无人脸、相机不可用或结果停滞时，用已保存的 demo 进行软件回放：

```bash
python3 scripts/face_gimbal_bridge.py --source auto \
  --controller build-gimbal/cpp/cvproj_gimbal \
  --controller-arg=--config \
  --controller-arg=configs/face_gimbal_dryrun.conf \
  --frames 605 --seconds 10 \
  --output-dir outputs/face_gimbal_demo
```

仅检查硬件配置完整性：

```bash
./build-gimbal/cpp/cvproj_gimbal \
  --config configs/face_gimbal_hardware.example.conf --validate-config
```

模板保留 `pending` 时，此命令以退出码 2 返回 `hardware_ready=false` 和缺失项目，且不会打开 CAN。虚拟配置中的方向和限位只用于软件测试，不是对实际机构的推断。

控制循环默认 100Hz，独立于视觉推理帧率；JSON 状态输出限频。桥接输出包括输入记录、控制遥测、摘要和错误日志。默认不新建后台运动服务、不自动配置 CAN、不写电机 ID 或 Flash。具体参数以两个程序的 `--help` 为准。

硬件示例配置中的未确认项目必须保持占位状态。真实模式必须同时满足显式运动授权和完整标定配置。

## 本次 RK3588 软件验收

基线为 GitHub `Red-edge/CV-proj-2026` 的 `fa057aaa1a610dd8aad7ba753979213944171c37`，在独立分支 `codex/face-gimbal-2axis` 修改。

- ARM64 / GCC 13.3 / CMake 3.28 构建新云台程序及原 `cvproj_capture` 成功。
- CTest 4 组通过，覆盖 11 个双轴核心场景、SocketCAN 路由/入口保护、13 个桥接测试和 7 个 CLI 测试。
- 10 秒合成闭环：误差由 `(72.26, -45.38)` 像素减小到约 `(5.97, -5.93)`，约 2.4 秒进入横纵各 6.5 像素容差；结束时两轴零速。
- 10 秒参考片：605 帧全部进入双轴虚拟指令链路；自动输入选择在现场相机不可用时正确使用 demo。
- 全程 `hardware_output=false`。未进行真实电机运动，也未标定 yaw/pitch、ID、零位、方向或机械行程。

## 后续硬件联调项目

- 分别确认两个电机的唯一节点 ID 和反馈 ID。
- 确定电机与 yaw/pitch 的对应关系及正反方向。
- 在机械中心记录软件零位，确认双向实际行程与安全余量。
- 核实输出轴单位、允许速度、扭矩原始值及驱动器超时行为。
- 先验证停机及单轴小角度动作，再验证两轴方向，最后启用真人归中。

当前软件不会写电机 ID、内部零点或 Flash 参数，也不会自动扫描或改变 CAN 波特率。
