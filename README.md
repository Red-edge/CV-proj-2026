# CV-proj-2026

面向移动平台的高帧率视觉处理项目。当前仓库已经新增一条以 C++ 为主的实现路径，目标是把原先偏 Python 实验性质的“运动先验 ROI + 视觉处理”流程，迁移成可以直接接海康工业相机、跑高帧率、并录制处理结果的视频管线。

这次迁移的核心取舍是：

- 主目标从 `RealSense T265 + VIO` 转为 `Hikrobot MV-CS016-10UC + 高帧率图像处理`
- 保留项目真正的意图：在运动环境中快速找出值得处理的区域，并对目标做稳定的图像级处理与跟踪
- 当前 C++ 热路径已经接入 T265 pose 角速度，用于对固定网格 LK 光流做相机旋转补偿
- 当前仓库同时支持 `Hikrobot MVS SDK` 与 `USB3 Vision / GenICam`
- 对“后续要接电机控制”的场景，优先建议走 `Hikrobot MVS SDK`
- `Aravis` 保留为无 SDK 场景下的标准协议回退路径

## 双轴人脸归中云台（软件验证入口）

新增独立 C++ 程序 `cvproj_gimbal`，沿用视觉外环、速度内环和 SocketCAN 分层，将人脸中心向画面中心归中。桥接脚本接收现有 `face60` 服务的坐标，或使用已录制参考片进行无 CAN 回放验证。

默认使用虚拟云台；真实 yaw/pitch 对应关系、电机 ID、方向、零点、行程和驱动器看门狗确认后，再填写硬件配置并显式使能。参考视频不会被自动用于驱动真实电机。

实现、构建和验证口径见 [双轴云台说明](project_docs/face_gimbal_software.md)。

## 当前状态

- 已新增 `cpp/` CMake 工程
- 已新增 `HikrobotMvsSource`，按海康 MVS SDK 的 C API 方式接入
- 已新增 `OpenCvVideoSource` 回退源，可在没有相机和 SDK 时用摄像头或已有视频调试
- 已新增 `AravisFrameSource`，可直接通过 `USB3 Vision / GenICam` 标准协议接入工业相机
- 已迁移固定网格光流、全局中值流补偿、ROI 生成、运动 blob 跟踪、可视化叠加、视频录制
- 已新增 `YOLO ONNX` 可选检测支路，支持在 C++ 中复用运动 ROI 做低频目标检测
- 已新增 Rock5B 可用的 `HTTP MJPEG` 实时前端，浏览器可直接查看叠加后的实时画面
- 已新增 Linux `SocketCAN` yaw 电机控制支路，协议沿用 HTDW `0x07 0x35` 速度控制帧
- yaw 控制默认把目标角限制在 `-30° ~ +30°`，并支持 `--yaw-dry-run` 离线验证
- `--livestream` 现在可与 `--record` 同时使用，录制视频与前端预览使用同一张叠加帧
- 已从 `src/yolo11n.pt` 导出 `src/yolo11n.onnx`
- Python 代码仍保留在 `src/`，作为旧实验版本和模型参考

## 本机验证结果

截至 `2026-05-22`，这台 MacBook Air M4 上已经完成的验证有：

- `cmake -S . -B build && cmake --build build -j8` 可成功构建
- 已确认相机被 macOS 枚举为 `MV-CS016-10UC`，序列号 `DB0178676`
- 已确认标准协议栈 `Aravis` 可发现这台相机
- 已通过管理员权限方式成功跑通真机取流
- 使用仓库内现有视频跑通 C++ 处理链并输出新视频
- 输出文件: `outputs/cpp_processed_demo.mp4`
- 输出规格: `1280x720 @ 60fps, 600 frames, 10s`
- 离线回放时主处理链末次显示 FPS 约为 `558.8`
- 离线回放时端到端循环末次显示 FPS 约为 `410.0`
- 已跑通 `YOLO ONNX` 检测支路并输出 `outputs/cpp_yolo_demo.mp4`
- `YOLO ONNX` 样例输出规格: `1280x720 @ 60fps, 300 frames, 5s`
- `YOLO ONNX` 离线样例端到端循环末次显示 FPS 约为 `345.4`
- 已输出真机标准协议处理视频: `outputs/aravis_live_demo.mp4`
- 真机处理视频录制参数: `960x540`, `ExposureTime=3000us`, `target_fps=240`, `480 frames`
- 真机处理主链末次显示 FPS 约为 `516.8`
- 真机端到端循环末次显示 FPS 约为 `355.5`
- 已输出基于真实相机帧的推理视频: `outputs/aravis_live_yolo_demo_v2.mp4`

当前关于 `MVS` 的本机现状：

- 仓库里的 `hikrobot` 后端已经具备取流、增益/曝光设置、latest-frame 读取、livestream 遥测输出这些基础能力
- 但这台 MacBook Air M4 当前还没有检测到本地 `MVS SDK`
- 因此当前已经完成实测的视频与 demo 主要来自 `Aravis` 路径

尚未在本机完成的验证有：

- 基于 `Aravis` 的长时间稳定在线推理压测
- Rock5B 真机相机、SocketCAN、yaw 电机闭环联调

## 项目结构

```text
CV-proj-2026/
├── CMakeLists.txt
├── cpp/
│   ├── CMakeLists.txt
│   ├── include/cvproj/
│   │   ├── aravis_frame_source.hpp
│   │   ├── frame_source.hpp
│   │   ├── hikrobot_mvs_source.hpp
│   │   ├── motion_pipeline.hpp
│   │   └── opencv_video_source.hpp
│   └── src/
│       ├── aravis_frame_source.cpp
│       ├── hikrobot_mvs_source.cpp
│       ├── main.cpp
│       ├── motion_pipeline.cpp
│       ├── opencv_video_source.cpp
│       └── yolo_onnx_detector.cpp
├── src/
│   └── ... 旧 Python 实现
└── project_docs/
    └── ... 历史设计文档
```

## 重新理解后的项目意图

这个项目不该被理解成“把一个摄像头脚本换成另一个摄像头脚本”，而应该理解成：

1. 从高帧率相机稳定拿到图像
2. 在极低延迟下做运动感知
3. 用运动先验压缩后续处理范围
4. 输出可视化结果与可复盘的视频
5. 未来再把检测器、云台、IMU/VIO 优化逐步挂回主链

所以这次 C++ 迁移优先落地的是“能高帧率跑起来的主链”，而不是先把所有低速附加功能堆进去。

## 依赖

### macOS

- Xcode Command Line Tools
- CMake 3.22+
- OpenCV C++ 开发包
- Aravis

### Rock5B / Linux

- Ubuntu / Debian 系 Linux
- CMake 3.22+
- OpenCV C++ 开发包，需包含 `core/dnn/imgproc/highgui/videoio/video/imgcodecs`
- 可选：Aravis `0.8`，用于 USB3 Vision / GenICam 工业相机
- 可选：Hikrobot MVS SDK for Linux aarch64
- SocketCAN 工具：`can-utils`

建议安装：

```bash
sudo apt update
sudo apt install -y build-essential cmake pkg-config libopencv-dev can-utils
sudo apt install -y libaravis-dev
```

官方资源：

- Hikrobot MVS 下载页: <https://www.hikrobotics.com/en/machinevision/service/download/>
- Hikrobot USB3 Area Scan Camera User Manual: <https://www.hikrobotics.com/en2/source/vision/document/2023/8/18/UD31198B_USB3.0%20Area%20Scan%20Camera%20User%20Manual_V2.4.0_20230307.pdf>
- Aravis 官方文档: <https://aravisproject.github.io/docs/aravis-0.8/>
- Aravis GitHub: <https://github.com/AravisProject/aravis>

### 建议安装

```bash
brew install cmake opencv aravis
```

## 构建

```bash
cd /Users/rededge/Documents/workspace/CV-proj-2026
cmake -S . -B build
cmake --build build -j8
```

生成的主程序：

```text
build/cpp/cvproj_capture
```

如果构建日志里提示 `Aravis enabled`，说明标准协议后端已接入成功。`Hikrobot MVS SDK not found` 在当前路线下不是阻塞项。

### Rock5B 构建

在 Rock5B 上进入项目目录：

```bash
cd ~/workspace/CV-proj-2026
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

如果暂时没有安装 Aravis 或 MVS SDK，也可以先只验证 OpenCV 视频回放、HTTP 前端、录制和 yaw dry-run：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCVPROJ_ENABLE_ARAVIS=OFF -DCVPROJ_ENABLE_HIKROBOT_MVS=OFF
cmake --build build -j$(nproc)
```

## 运行

### 0. 控制场景的后端选择

如果你的目标是后续接入云台/电机控制，推荐优先顺序是：

1. `--backend hikrobot`
2. `--backend aravis`

原因很简单：

- `MVS` 是海康原生 SDK，控制链更适合作为主路径
- `Aravis` 在本机上已经验证能取流，但管理员态的 USB bootstrap 偶发不稳定
- 所以 `Aravis` 更适合作为取流验证或无 SDK 回退方案

### 0.1 安装 MVS SDK

当前仓库查找 MVS SDK 的路径包括：

- `HIKROBOT_MVS_ROOT/include`
- `HIKROBOT_MVS_ROOT/lib`
- `/opt/MVS`
- `/Applications/MVS.app/Contents`

当前这台机器上还没有找到：

- `MvCameraControl.h`
- `MvCameraControl` / `libMvCameraControl`

官方资料里可以确认两点：

- 海康下载中心当前仍提供 `MacOS` 过滤项  
  <https://www.hikrobotics.com/en/machinevision/service/download/>
- 较新的官方手册也写到 `MVS client software` 兼容 `64-bit MacOS`，并说明非 Windows 版本可通过技术支持获取安装包  
  <https://www.hikrobotics.com/en2/Hikrobotics/Machine%20Vision/01%20Product/%E5%B7%A5%E4%B8%9A%E9%9D%A2%E9%98%B5%E7%9B%B8%E6%9C%BA/CH/%E7%94%A8%E6%88%B7%E6%89%8B%E5%86%8C/UD19483B_Camera%20Link%20Area%20Scan%20Camera%20User%20Manual_V2.0.2_20200710.pdf>

安装完成后建议这样构建：

```bash
export HIKROBOT_MVS_ROOT="/Applications/MVS.app/Contents"
cmake -S . -B build
cmake --build build -j8
```

如果构建输出里看到 `Hikrobot MVS SDK enabled`，说明已经切到 MVS 主路径。

### 1. 用已有视频回放验证 C++ 管线

```bash
./build/cpp/cvproj_capture \
  --backend opencv \
  --source src/outputs/motion_guided_yolo_20260501_200409.mp4 \
  --fps 60 \
  --grid-points 128 \
  --motion-thresh 2.0 \
  --record outputs/cpp_processed_demo.mp4 \
  --record-fps 15 \
  --max-frames 600 \
  --headless
```

这条命令适合在没有海康 SDK、没有真机接入时，先验证：

- 读帧
- 光流处理
- ROI 生成
- 运动目标框
- 处理后视频写盘

仓库当前已经用这条路径生成了：

```text
outputs/cpp_processed_demo.mp4
```

### 1.1 用 YOLO ONNX 路径验证“运动 ROI + 检测”

```bash
./build/cpp/cvproj_capture \
  --backend opencv \
  --source src/outputs/motion_guided_yolo_20260501_200409.mp4 \
  --fps 60 \
  --grid-points 128 \
  --motion-thresh 2.0 \
  --detector yolo \
  --model src/yolo11n.onnx \
  --detect-interval 6 \
  --det-conf 0.25 \
  --record outputs/cpp_yolo_demo.mp4 \
  --record-fps 15 \
  --max-frames 300 \
  --headless
```

仓库当前已经用这条路径生成了：

```text
outputs/cpp_yolo_demo.mp4
```

### 2. 用普通摄像头调通实时链路

```bash
./build/cpp/cvproj_capture \
  --backend opencv \
  --source 0 \
  --width 1280 \
  --height 720 \
  --fps 60 \
  --grid-points 128 \
  --motion-thresh 2.0
```

### 3. 通过标准协议接入海康 MV-CS016-10UC

macOS `2026-05-22` 这台机器上的实测情况是：

- 普通用户态下，`Aravis/libusb` 能发现并控制相机，但 streaming interface claim 会失败
- 通过 macOS 管理员权限启动采集程序后，真机取流可正常运行

因此推荐直接这样跑：

```bash
osascript -e 'do shell script "\
/Users/rededge/Documents/workspace/CV-proj-2026/build/cpp/cvproj_capture \
  --backend aravis \
  --width 1440 \
  --height 1080 \
  --fps 240 \
  --exposure-us 3000 \
  --gain-db 12 \
  --target-luma 96 \
  --max-post-gain 6 \
  --gamma 0.8 \
  --pixel-format BayerRG8 \
  --grid-points 128 \
  --motion-thresh 2.0 \
  --record /Users/rededge/Documents/workspace/CV-proj-2026/outputs/aravis_live_demo.mp4 \
  --max-frames 480 \
  --headless" with administrator privileges'
```

如果你想显式绑定序列号，也可以附加：

```bash
--serial DB0178676
```

这条路径已经在本机生成了：

```text
outputs/aravis_live_demo.mp4
```

文件规格为：

- `960x540`
- `240fps`
- `480 frames`
- 时长 `2s`

### 3.5 通过 MVS 走控制主路径

一旦本机装好了 `MVS SDK`，推荐把实时链路切到：

```bash
./build/cpp/cvproj_capture \
  --backend hikrobot \
  --serial DB0178676 \
  --width 1440 \
  --height 1080 \
  --fps 240 \
  --exposure-us 3000 \
  --gain-db 12 \
  --target-luma 96 \
  --max-post-gain 6 \
  --gamma 0.8 \
  --pixel-format BayerRG8 \
  --grid-points 128 \
  --motion-thresh 2.0 \
  --livestream \
  --telemetry outputs/hikrobot_livestream_targets.csv \
  --headless
```

这条命令的定位是：

- 输出浏览器实时前端
- 可同时保存带叠加内容的视频
- 输出结构化目标数据
- 给后续电机控制预留稳定接口

### 3.6 Rock5B 实时前端 + 录制 + yaw dry-run 验证

这条命令不写 CAN，只验证完整视觉链路、浏览器前端、叠加录制和 yaw 角度限幅：

```bash
./build/cpp/cvproj_capture \
  --backend opencv \
  --source outputs/aravis_live_demo.mp4 \
  --fps 60 \
  --grid-points 128 \
  --motion-thresh 2.0 \
  --detector yolo \
  --model src/yolo11n.onnx \
  --detect-interval 8 \
  --downsample-width 640 \
  --downsample-height 480 \
  --denoise bilateral \
  --denoise-kernel 5 \
  --output \
  --record-fps 15 \
  --livestream \
  --http-preview 0.0.0.0:8080 --preview-fps 15 \
  --yaw-dry-run \
  --yaw-max-angle 30 \
  --headless
```

浏览器打开：

```text
http://<rock5b-ip>:8080/
```

验证点：

- 页面显示实时叠加画面，包括光流点、ROI、YOLO/目标框、FPS、录制状态和 yaw 状态
- `outputs/rock5b_dryrun_overlay.mp4` 是同一张叠加帧写出的视频
- `outputs/rock5b_dryrun_overlay.csv` 含 `yaw_target_deg/yaw_rpm/yaw_limited/yaw_status`
- `yaw_target_deg` 应始终在 `-30 ~ 30` 内

### 3.7 Rock5B SocketCAN yaw 电机闭环

先把 CAN 口拉起，以下以 `can0`、`1Mbps` 为例：

```bash
sudo ip link set can0 down || true
sudo ip link set can0 type can bitrate 1000000
sudo ip link set can0 up
ip -details link show can0
```

确认总线能看到帧：

```bash
candump can0
```

接入 yaw 电机后运行：

```bash
./build/cpp/cvproj_capture \
  --backend hikrobot \
  --serial DB0178676 \
  --width 1440 \
  --height 1080 \
  --fps 240 \
  --exposure-us 3000 \
  --gain-db 12 \
  --pixel-format BayerRG8 \
  --grid-points 128 \
  --motion-thresh 2.0 \
  --detector yolo \
  --model src/yolo11n.onnx \
  --detect-interval 8 \
  --downsample-width 640 \
  --downsample-height 480 \
  --denoise bilateral \
  --denoise-kernel 5 \
  --output \
  --record-fps 15 \
  --livestream \
  --http-preview 0.0.0.0:8080 --preview-fps 15 \
  --yaw-enable \
  --yaw-can-iface can0 \
  --yaw-id 0x8001 \
  --yaw-max-angle 30 \
  --yaw-max-rpm 120 \
  --yaw-kp 12 \
  --yaw-hfov 70 \
  --headless
```

方向定义沿用 `src/camera_mapper.py`：目标中心在图像右侧时，yaw 目标角为正，云台应向右转使目标归中。如果现场电机安装方向相反，增加：

```bash
--yaw-invert
```

安全边界：

- `--yaw-max-angle 30` 是当前软件零点两侧绝对硬边界
- `--yaw-limit-margin-deg 2` 是默认接近边界减速余量；目标仍会 clamp 到 `±30°`，超限时会回到最近的 `±30°` 边界
- `--yaw-max-rpm` 单位是 rpm，用作电机最大输出速度；首次上电建议保持低速
- 无目标时程序发送 `0 rpm` hold，不继续追随旧目标
- 退出时会发送 `0 rpm` 和 stop 帧

### 3.1 直接录制真机实时推理 demo

如果管理员态下 `Aravis` 的 USB bootstrap 正常，这条命令会在真机采集的同一次运行里，直接输出带推理框的视频：

```bash
cp src/yolo11n.onnx /tmp/cvproj_yolo11n.onnx

osascript -e 'do shell script "\
/Users/rededge/Documents/workspace/CV-proj-2026/build/cpp/cvproj_capture \
  --backend aravis \
  --serial DB0178676 \
  --width 1440 \
  --height 1080 \
  --fps 240 \
  --exposure-us 3000 \
  --gain-db 12 \
  --target-luma 96 \
  --max-post-gain 6 \
  --gamma 0.8 \
  --pixel-format BayerRG8 \
  --grid-points 128 \
  --motion-thresh 2.0 \
  --detector yolo \
  --model /tmp/cvproj_yolo11n.onnx \
  --detect-interval 8 \
  --downsample-width 640 \
  --downsample-height 480 \
  --denoise bilateral \
  --denoise-kernel 5 \
  --det-conf 0.25 \
  --record /Users/rededge/Documents/workspace/CV-proj-2026/outputs/aravis_live_yolo_direct.mp4 \
  --max-frames 240 \
  --headless" with administrator privileges'
```

说明：

- 这里把模型先复制到 `/tmp`，是为了避免管理员子进程读取 `Documents/` 下 ONNX 文件时遇到权限问题
- `detect-interval=8` 的目的是把 `YOLO` 保持在低频支路，不和 `240fps` 的采集热路径硬绑定

### 3.2 基于真实相机帧生成推理 demo

在本机当前状态下，更稳定的方式是分两步：

1. 先用上一节命令录制真机处理视频
2. 再对这段真实相机视频做 C++ 推理回放

命令如下：

```bash
./build/cpp/cvproj_capture \
  --backend opencv \
  --source outputs/aravis_live_demo.mp4 \
  --fps 120 \
  --grid-points 128 \
  --motion-thresh 2.0 \
  --detector yolo \
  --model src/yolo11n.onnx \
  --detect-interval 6 \
  --det-conf 0.25 \
  --record outputs/aravis_live_yolo_demo_v2.mp4 \
  --record-fps 15 \
  --max-frames 240 \
  --headless
```

仓库当前已经生成：

```text
outputs/aravis_live_yolo_demo_v2.mp4
```

这个文件基于同机同相机刚录下来的真实帧，输出规格为：

- `960x540`
- `120fps`
- `240 frames`
- 时长 `2s`

## 参数说明

- `--backend`: `opencv`、`aravis` 或 `hikrobot`
- `--source`: OpenCV 相机索引或视频路径
- `--serial`: 相机序列号过滤，当前真机为 `DB0178676`
- `--width`, `--height`: 采集分辨率
- `--fps`: 目标采集帧率
- `--exposure-us`: 曝光时间，单位微秒
- `--gain-db`: 相机侧增益，优先用于改善真机低照度画面
- `--pixel-format`: 相机像素格式，MV-CS016-10UC 彩色相机标准协议路径推荐 `BayerRG8`
- `--target-luma`: 软件侧目标亮度，默认 `96`
- `--max-post-gain`: 软件侧最大亮度放大倍数，默认 `6`
- `--gamma`: 软件侧 gamma，默认 `0.8`，用于提亮暗部
- `--no-auto-brightness`: 关闭软件自动提亮
- `--denoise bilateral --denoise-kernel 7`: 默认降噪配置，先做可见性增强再做双边滤波，降低噪点同时保留人体/框边缘
- `--preview-fps 15`: HTTP MJPEG 前端推流帧率，录制和前端默认都按 15fps 输出
- `--grid-points`: 固定网格光流点数，推荐 `64 / 128 / 256`
- `--motion-thresh`: 运动判定阈值，单位像素/帧
- `--detector`: `none` 或 `yolo`
- `--model`: ONNX 模型路径，当前已提供 `src/yolo11n.onnx`
- `--det-conf`: 检测置信度阈值
- `--det-nms`: NMS 阈值
- `--detect-interval`: 每隔多少帧跑一次检测，建议高帧率模式下取 `4~8`
- `--output`: 开启自动输出，程序自动写入同一时间戳的一组文件：`outputs/cvproj_YYYYMMDD_HHMMSS.mp4`、`outputs/cvproj_YYYYMMDD_HHMMSS.csv`、`outputs/cvproj_YYYYMMDD_HHMMSS.targets.csv`
- `--record-fps`: 输出视频 fps；默认 15，建议联调录制保持 15fps
- `--record` / `--telemetry`: 高级手动路径参数；日常运行建议不用手动命名，直接使用 `--output`
- `--livestream`: 直播/实时模式；可与 `--record` 同时使用
- `--http-preview`: 启动浏览器实时预览服务，画面包含 YOLO 框、目标 ID、FPS、录制状态和 yaw 状态
- `--max-frames`: 跑多少帧后退出，便于 benchmark
- `--headless`: 不打开窗口，专门用于录制和压测

## 处理帧率与录制帧率

当前主循环已经把“处理节奏”和“录制节奏”分开：

- 相机侧 `--fps` 只表示采集目标帧率
- 录制侧 `--record-fps` 默认 15fps，只表示输出视频的封装帧率
- 实际处理时，程序每轮都会优先取“当前能拿到的最新帧”，而不是强制把积压帧逐张处理完

这意味着：

- 如果处理链比相机慢，程序会自动跳过旧帧，尽量让输出结果跟上最新画面
- 如果需要拿目标框中心、ROI、检测数量等参数做后续控制或分析，应该使用录制视频同名 `.csv` sidecar，而不是假设它一定等间隔对应 `--fps`

当你传入：

```bash
--record outputs/demo.mp4
```

程序会同时生成：

```text
outputs/demo.csv
```

其中每一行都对应一帧真实处理结果，包含：

- `source_timestamp_s`
- `source_delta_ms`
- `effective_fps`
- `pipeline_fps`
- `loop_fps`
- `processing_ms`
- `roi`
- `target_box`
- `target_cx`
- `target_cy`
- `detection_count`

所以后续如果要做控制闭环、时序回放、性能分析，应该以 `.csv` 中的真实时间和真实处理频率为准。

## Livestream 模式

如果你要给后续电机控制预留接口，推荐直接使用 `livestream` 模式：

- 不保存 mp4
- 继续跑实时采集、运动处理、可选检测与目标跟踪
- 每帧输出结构化目标信息到 `csv`

示例：

```bash
osascript -e 'do shell script "\
/Users/rededge/Documents/workspace/CV-proj-2026/build/cpp/cvproj_capture \
  --backend aravis \
  --serial DB0178676 \
  --width 1440 \
  --height 1080 \
  --fps 240 \
  --exposure-us 3000 \
  --gain-db 12 \
  --target-luma 96 \
  --max-post-gain 6 \
  --gamma 0.8 \
  --pixel-format BayerRG8 \
  --grid-points 128 \
  --motion-thresh 2.0 \
  --detector yolo \
  --model /tmp/cvproj_yolo11n.onnx \
  --detect-interval 8 \
  --downsample-width 640 \
  --downsample-height 480 \
  --denoise bilateral \
  --denoise-kernel 5 \
  --livestream \
  --telemetry /Users/rededge/Documents/workspace/CV-proj-2026/outputs/livestream_targets.csv \
  --headless" with administrator privileges'
```

如果不加 `--telemetry`，默认会写到：

```text
outputs/livestream_targets.csv
```

### 遥测字段

`livestream` 输出按“每帧每目标一行”记录，主要字段包括：

- `track_id`: 跨帧稳定目标编号，适合后续控制环使用
- `target_index`: 当前帧内的目标顺序，`0` 一般表示主目标
- `is_primary`: 是否主目标
- `source`: 目标来源，当前可能是 `detector` 或 `motion`
- `x,y,w,h`: 像素坐标框
- `cx,cy`: 目标中心点像素坐标
- `norm_cx,norm_cy`: 归一化中心坐标，范围约 `0~1`
- `offset_x,offset_y`: 相对图像中心的像素偏差，后续电机控制通常直接用这两个量
- `source_timestamp_s`: 本帧真实时间戳
- `source_delta_ms`: 与上一处理帧之间的真实时间间隔
- `effective_fps`: 实际处理帧率估计

如果某一帧没有可用目标，程序仍然会写一行空目标记录，`track_id=-1`，这样后续控制逻辑可以明确区分“无目标”而不是“丢日志”。

## 低照度画质建议

如果真机画面明显偏黑，不要第一反应只拉长曝光，因为在 `240fps` 附近曝光时间很快会吃掉可用帧率。当前推荐按这个顺序调：

1. 先保持 `--exposure-us 3000`
2. 把 `--gain-db` 提到 `12` 或 `15`
3. 保持软件增强开启，也就是不要加 `--no-auto-brightness`
4. 如果画面还是偏暗，再把 `--target-luma` 从 `96` 提到 `110`
5. 只有在确实需要时，才把曝光继续往 `3500~3800us` 拉

当前主程序默认已经会对输入图像做一层轻量增强：

- 相机侧增益
- CLAHE 局部对比度增强
- 自动亮度拉升
- gamma 提亮暗部

这层增强会同时作用于可视化、录像和后续运动处理，因此比“只在显示端提亮”更适合当前项目。

## 当前 C++ 处理链

当前主程序每帧执行：

1. 采集一帧 BGR 图像
2. 生成或复用固定网格光流点
3. 用 `calcOpticalFlowPyrLK` 计算前后帧光流
4. 用全局中值流做一次图像级背景运动抵消
5. 得到残余运动强度
6. 用滑窗方式生成 ROI
7. 用运动点热区生成 blob，并取最大运动目标框
8. 可选地在 ROI 上跑低频 `YOLO ONNX` 人体检测
9. 叠加 ROI、目标框、检测框、FPS、处理时延
10. 可选写入 mp4

这条链路是为了满足高 FPS 主路径，不包含：

- T265 VIO
- 陀螺仪参与的光流补偿
- 云台控制

当前唯一仍未迁完的是云台控制和陀螺仪/VIO 相关补偿。检测器已经有了 C++ 可选支路，但默认不放在 240fps 热路径中。

## 真机实测

下面这些数据都来自这台 MacBook Air M4 上对 `MV-CS016-10UC` 的实测：

| 模式 | 分辨率 | 曝光 | 目标 FPS | 实测结果 |
|---|---:|---:|---:|---|
| `arv-camera-test` | `1440x1080` | `5000us` | `165` | `164~166 fps`, `0` 失败 |
| `arv-camera-test` | `1280x720` | `5000us` | `240` | `193~194 fps`, `0` 失败 |
| `arv-camera-test` | `960x540` | `3000us` | `240` | `240~241 fps` 可达 |
| `cvproj_capture` 真机处理 | `960x540` | `3000us` | `240` | 端到端录制成功，主链末次 `355.5 fps` |

说明：

- `5000us` 曝光会把可达帧率压到 `200fps` 左右
- 把曝光降到 `3000us` 后，`960x540` 配置可达到 `240fps`
- 真机 `YOLO` 推理支路不建议直接跟 `240fps` 热路径绑定，建议低频触发

## 240 FPS 调优建议

想逼近 `240fps`，建议优先按这个顺序调：

1. 先用 `--headless` 压测，不要显示窗口
2. 先只录制短片段，避免长时间磁盘 IO 影响统计
3. 优先使用 `64` 或 `128` 个光流点
4. 保持单色或低复杂度像素格式，减少 SDK 转色成本
5. 必要时把相机输出裁到业务真正需要的分辨率
6. 把后续检测器留在低频支路，而不是放在每帧热路径

## 已知限制

- 当前仓库里还没有海康 MVS SDK，本机首次构建时如果没装 SDK，会自动退化成 OpenCV 路径
- 当前路线已经不依赖海康 MVS SDK，真机主链走的是 `Aravis` 标准协议
- macOS `2026-05-22` 下普通用户态对 USB3 Vision streaming interface 的访问不稳定，因此当前 README 默认用 `osascript ... with administrator privileges` 启动真机采集
- macOS `2026-05-22` 下管理员态的 `Aravis/libusb` 也偶发 `Failed to bootstrap USB device '---'`，所以“真机采集 + 在线推理”目前不是每次都能一次成功
- 当前 C++ 主链已经迁移了“高帧率运动处理 + 可选 YOLO ONNX 检测”部分，但没有把 Python 里的云台逻辑一比一移植
- 管理员会话下 `Aravis` 的设备枚举名称偶尔不稳定，因此最稳妥的真机录制方式是一次授权后直接起程序并写视频

## 建议的验证顺序

1. `brew install opencv aravis`
2. 构建 `cvproj_capture`
3. 先用已有 mp4 跑回放并生成处理视频
4. 用 `osascript + --backend aravis` 接真机
5. 先验证 `1440x1080 @ 165fps`
6. 再切到 `960x540 + 3000us + 240fps`
7. 最后再决定是否把云台闭环补回 C++ 主链

## Legacy Python

`src/` 目录下的 Python 代码暂时保留，原因是：

- 它仍然是旧实验流程的参考实现
- 里面的 YOLO、RealSense、云台逻辑对后续 C++ 补完功能有参考价值
- 在 C++ 真机链路完全稳定前，保留旧版有助于对比结果

如果你后面要继续推进，我建议下一阶段直接做两件事：

1. 把海康真机的曝光、像素格式、帧率配置做成可配置 profile
2. 把云台控制链也迁到 C++

### 前端实时查看

全功能运行时加上 `--http-preview 0.0.0.0:8080 --preview-fps 15` 后，Rock5B 会提供 MJPEG 页面：

```bash
open -na "Google Chrome" --args --new-window "http://192.168.2.55:8080/"
# 或者直接在浏览器打开 http://192.168.2.55:8080/
```

页面显示的是已经叠加 YOLO 框、目标 ID、FPS、录制状态和 yaw 状态的画面；录制文件保存同一份叠加后的画面。

- `--downsample-width 640 --downsample-height 480`: 对采集到的完整相机帧做整帧下采样，例如 `1440x1080 -> 640x480`；这不是 ROI 裁剪，后续光流、YOLO、前端和录制都基于下采样后的完整画面。

- 降噪顺序：整帧下采样后先降噪，再做亮度/CLAHE/gamma 增强，避免增强步骤先放大噪点。

- `--downsample-width` / `--downsample-height`: 对采集到的完整相机帧做整帧 resize。当前 MV-CS016-10UC 读到的原生/最大分辨率为 `1440x1080`，推荐采集原生分辨率后下采样到 `640x480`。

## 自动输出文件命名

日常运行只需要加 `--output`，不需要手写视频或 CSV 文件名。程序会用启动时间生成同一组对应文件：

```text
outputs/cvproj_YYYYMMDD_HHMMSS.mp4
outputs/cvproj_YYYYMMDD_HHMMSS.csv
outputs/cvproj_YYYYMMDD_HHMMSS.targets.csv
```

其中 `.mp4` 是带叠加内容的视频，`.csv` 是处理性能/ROI/yaw 指标，`.targets.csv` 是逐目标框和 yaw 目标遥测。三个文件共享同一个时间戳后缀，便于一一对应。

## MV-CS016-10UC 像素格式

MV-CS016-10UC 是彩色相机，`C` 表示 Color。当前型号规格为 Sony IMX273、`1440x1080`，满分辨率典型输出为 `BayerRG8`。程序在 Aravis 后端中会把 `BayerRG8` 解 Bayer 转成 BGR，再进入下采样、降噪、YOLO、前端和录制。

推荐参数：

```bash
--pixel-format BayerRG8
```

`Mono8` 仍可作为灰度调试格式，但不是这台彩色相机的推荐运行格式。

### PixelFormat 校验

程序启动时会打印 `Aravis PixelFormat: ...`。如果请求 `--pixel-format BayerRG8` 但相机拒绝写入，程序会直接失败并显示实际 PixelFormat，避免误以为彩色运行但实际仍是灰度。`--pixel-format auto` 只用于明确接受相机当前格式的调试场景。

## 安全退出与 MP4 保存

程序已经捕获 `SIGINT` / `SIGTERM`。运行中按一次 `Ctrl-C` 会请求主循环停止，然后正常执行 `VideoWriter.release()`、关闭 CSV、停止预览和 yaw 控制，MP4 会写入完整索引信息。

正确退出方式：

```bash
# 推荐：按一次 Ctrl-C，然后等待出现 finalizing / Processed frames 输出
Ctrl-C
```

不要用 `kill -9`、直接关闭 SSH 窗口、断电或拔设备来结束录制；这些方式会跳过 MP4 收尾，可能导致文件不可读。需要固定时长测试时，也可以用 `--max-frames <N>` 让程序自然退出。

## 红蓝通道校正

如果现场看到红色物体显示成蓝色，说明当前相机输出/解 Bayer 后的 R/B 通道与 OpenCV BGR 约定相反。启动命令中加入：

```bash
--swap-rb
```

该开关会在下采样、降噪、YOLO、前端预览和录制之前统一交换红蓝通道。如果加入后红色恢复正常，就保留这个参数；如果颜色本来正常，则不要加。

## 低噪声推荐参数

画面噪点主要会被自动提亮、CLAHE 和 gamma 放大。低噪声优先时推荐：

```bash
--target-luma 82 \
--max-post-gain 2.0 \
--gamma 1.0 \
--clahe-clip 1.0 \
--denoise bilateral \
--denoise-kernel 7 \
--denoise-sigma-color 75 \
--denoise-sigma-space 11 \
--denoise-passes 2
```

`--max-post-gain` 就是软件提亮的 alpha 上限；数值越高，暗部越亮，但噪点也越明显。如果现场仍然噪，优先把 `--gain-db` 降到 `6~8`，再把 `--max-post-gain` 降到 `1.5`，最后才继续增大滤波核。

## Config 启动方式

日常运行不需要再输入长命令，参数已经写入：

```text
configs/rock5b_live.conf
```

`configs/rock5b_live.conf` 是画质/低噪声优先配置，使用 `640x480`、双边降噪和 `yolo11n.onnx`。如果当前目标是让 Rock5B CPU 上的识别更新达到 `25Hz+`，使用已经实测通过的 fast25 配置：

```bash
./scripts/run_rock5b_live.sh configs/rock5b_live_fast25.conf
```

启动：

```bash
cd ~/workspace/CV-proj-2026
./scripts/run_rock5b_live.sh
```

也可以指定另一份配置：

```bash
./scripts/run_rock5b_live.sh configs/your_config.conf
```

配置文件格式是 `key=value`，例如 `gain-db=8`、`denoise=off`、`detect-interval=1`、`output=true`、`http-preview=0.0.0.0:8080`。解析器只会把真实开关项的 `true/false` 转成命令行 flag，数值参数里的 `0/1` 和字符串参数里的 `off/auto` 会保留为参数值。命令行参数仍可覆盖配置，例如：

```bash
./build-opencv410/cpp/cvproj_capture --config configs/rock5b_live.conf --gain-db 6
```


## USB-CAN 自动拉起

`scripts/run_rock5b_live.sh` 会在启动视觉程序前自动配置 CAN：

```bash
sudo ip link set can0 down || true
sudo ip link set can0 type can bitrate 1000000
sudo ip link set can0 up
```

默认参数：`can0 @ 1Mbps`。临时关闭自动 CAN 配置：

```bash
CVPROJ_SETUP_CAN=0 ./scripts/run_rock5b_live.sh
```

如果接口名或波特率不同：

```bash
CVPROJ_CAN_IFACE=can1 CVPROJ_CAN_BITRATE=1000000 ./scripts/run_rock5b_live.sh
```

注意：当前默认配置文件仍是 `yaw-dry-run=true`，只拉起 CAN，不发送真实电机控制。要真实控制电机，需要把配置切到 `yaw-enable=true`，并设置 `yaw-can-iface=can0`、`yaw-id=0x8001`、`yaw-max-rpm` 等参数。


脚本会把配置文件后面的额外参数透传给程序，因此可以这样做短测：

```bash
./scripts/run_rock5b_live.sh configs/rock5b_live.conf --max-frames 30
```


## 识别帧率优化

Rock5B CPU 上要把识别循环推到 25Hz 以上，使用：

```bash
./scripts/run_rock5b_live.sh configs/rock5b_live_fast25.conf
```

该配置从相机原生 `1440x1080` 采集，整帧下采样到 `480x360`，使用固定输入尺寸的 `src/yolov8n_160.onnx`，并设置 `detect-interval=1` 让每个处理帧都跑 YOLO。为了把 CPU 留给识别，它关闭了双边降噪和 CLAHE，并把前端/录制输出降到 `10fps`。

短测命令：

```bash
./scripts/run_rock5b_live.sh configs/rock5b_live_fast25.conf --max-frames 300
```

Rock5B 实测结果：

```text
Last reported end-to-end loop FPS: 25.6355
Last reported detection FPS: 45.5651
```

`Last reported end-to-end loop FPS` 是实际识别更新节奏；`Last reported detection FPS` 是 YOLO 单次推理耗时换算出的检测器吞吐。程序也会把 `detection_ms,detection_fps` 写入 metrics CSV。

## T265 单路图像 + 真实 yaw 电机

当前 C++ 主程序已经新增 `--backend t265` / `--backend realsense`。T265 固件要求 fisheye 1/2 成对启用，但程序只把配置中的一路 fisheye 图像输出给后续 pipeline；默认使用 fisheye 1：

```bash
./scripts/run_t265_yaw_real.sh
```

默认配置文件：

```text
configs/t265_yaw_real.conf
```

这份配置会：

- 使用 T265 fisheye 1 单路 `848x800 @ 30Hz Y8` 图像进入主链。
- 启动时读取 T265 实际内参，并优先用 `atan2((target_x - cx) / fx)` 计算 yaw 目标角。
- 使用 `can0 @ 1Mbps`，通过 SocketCAN 向 yaw 电机发送真实 `0x07 0x35` 速度控制帧。
- 按配置文件中的 `yaw-max-angle` 和 `yaw-max-rpm` 限制软件零点两侧角度与最大输出速度。

### T265 模型切换

当前 T265 实机链路可以使用两套 YOLOv8n ONNX 模型：

```text
src/yolov8n_224.onnx
src/widerperson_yolov8n.onnx
```

`configs/t265_yaw_real.conf` 保留速度优先配置，使用 `src/yolov8n_224.onnx` 和 `det-input-size=224`。

`configs/t265_yaw_widerperson.conf` 使用自训练 WiderPerson 模型：

```text
model=src/widerperson_yolov8n.onnx
det-input-size=640
detect-roi-mode=full
track-high-thresh=0.25
```

该模型来自 `best.pt` 导出的 ONNX，训练参数已保存到 `configs/widerperson_args.yaml`。ONNX 元数据为 `task=detect`、`imgsz=[640, 640]`、`names={0: 'person'}`，输出 shape 为 `1x5x8400`，可以被当前 C++ `YoloOnnxDetector` 直接解析。C++ 程序只直接加载 ONNX；`best.pt` 作为训练权重和重新导出的来源保留，不作为 `--model` 直接传入。该配置使用全帧检测，先保证自训练模型稳定识别人；`track-high-thresh=0.25` 与 `det-conf=0.25` 对齐，避免有检测但无法创建 ByteTrack track。

当前 `YoloOnnxDetector` 使用 letterbox 预处理，不再把非正方形画面直接拉伸到 `640x640`，输出框会反变换回原图或 ROI 坐标。若后续想重新使用光流 ROI 加速，可以把 `detect-roi-mode` 改为 `auto` 或 `motion`。

T265 pose 角速度会进入固定网格光流补偿：程序先用 IMU/pose 生成相机旋转导致的光流向量场，再从 LK 稀疏光流中扣除该宏观运动。CSV 中可检查：

```text
global_dx,global_dy
imu_flow_dx,imu_flow_dy
compensated_global_dx,compensated_global_dy
imu_compensation_valid
```

ByteTracker 的预测阶段只使用 T265 IMU/pose 估计出的 `imu_flow_dx/dy` 作为相机运动先验；不会再使用稀疏光流 residual 来推动 track。`compensated_global_dx/dy` 仍会写入 CSV，用于观察光流在扣除 IMU 旋转补偿后的残余运动，但不进入 tracker prediction。YOLO 检测结果仍负责校正 track 和选择 primary target。

Yaw 外环默认使用固定 `30Hz` 更新：

```text
yaw-outer-rate-mode=fixed
yaw-outer-rate-hz=30
yaw-outer-min-update-interval-ms=0
```

主循环会用最新 `TargetStateFilter` 输出按 30Hz 节拍刷新 `desired_rpm` 给 1kHz 内环；T265 路径优先按 fisheye 图像时间戳触发，避免 pose/frameset 让主循环重复处理同一图像时扰乱外环节拍。YOLO/ByteTrack/Kalman 仍按各自频率更新目标状态。这样可以避免只在新推理帧到达时才更新 yaw 外环导致的电机速度命令跳变。

使用自训练模型运行：

```bash
./scripts/run_t265_yaw_real.sh configs/t265_yaw_widerperson.conf --yaw-dry-run --max-frames 300 --headless
```

### RKNN NPU 模型

Rock5B/RK3588 上也可以使用 RKNN Runtime 后端：

```bash
CVPROJ_SETUP_CAN=0 ./scripts/run_t265_yaw_real.sh configs/t265_yaw_rknn.conf --yaw-dry-run --max-frames 300 --headless
```

或手动指定：

```bash
./build-opencv410/cpp/cvproj_capture \
  --backend t265 \
  --detector rknn \
  --model models/rknn/widerperson_yolov8n_640_int8.rknn \
  --det-input-size 640 \
  --detect-roi-mode full \
  --yaw-dry-run
```

工程会从 `third_party/rknn/include/rknn_api.h` 和 `third_party/rknn/lib/librknnrt.so` 链接 RKNN Runtime，并在启动时打印 RKNN 输入/输出 tensor 属性。当前已验证 RKNN 后端可以初始化和运行，离线视频测试检测器吞吐约 `31-36Hz`。

注意：当前这份 `models/rknn/widerperson_yolov8n_640_int8.rknn` 的输出属性为 `1x5x8400 INT8`，但 score 通道最大值为 `0`，无法为 YOLOv8 后处理提供有效置信度。程序会打印：

```text
WARN: RKNN output score channel max is 0
```

这不是主程序解析失败，而是该 INT8 RKNN 导出把 bbox 坐标和很小的置信度放在同一个量化输出 tensor 中，score 精度被量化丢失。需要重新导出 RKNN：优先使用 FP16/FP32 输出，或将 bbox 与 score 分离/保留 score 的反量化精度。新的 RKNN 只要输出仍是 `1x5x8400` 或 `1x8400x5` 且 score 通道有有效概率值，就可以直接替换 `configs/t265_yaw_rknn.conf` 中的 `model=`。

使用默认速度优先模型运行：

```bash
./scripts/run_t265_yaw_real.sh configs/t265_yaw_real.conf --yaw-dry-run --max-frames 300 --headless
```

本机 T265 实测枚举：

```text
Intel RealSense T265
Serial Number: 121222110967
Fisheye 1: 848x800 @ 30Hz Y8
Fisheye 2: 848x800 @ 30Hz Y8
Pose: 200Hz 6DOF
```

项目程序启动时读到的 fisheye 1 内参：

```text
fx=286.064 fy=286.063 cx=432.019 cy=392.678 model=kannala_brandt4
```

低速真实 CAN 验证命令：

```bash
./scripts/run_t265_yaw_real.sh configs/t265_yaw_real.conf \
  --detector none \
  --yaw-test-target-x 460 \
  --yaw-max-rpm 15 \
  --yaw-kp 3 \
  --max-frames 20
```

`--yaw-test-target-x` 只用于联调验证：程序仍然从 T265 实时取帧，但用指定像素作为 yaw 目标，便于没有目标站到画面里时测试电机链路。正式自动瞄准运行不要加这个参数。

本次 CAN 抓包看到程序向真实总线发送了非零速度帧，并在退出时发送 0 速和 stop：

```text
can0 00008001#0735E803D0070080
can0 100#
...
can0 00008001#07350000D0070080
can0 00008001#010000
```

其中 `00008001#0735E803D0070080` 是 yaw 电机扩展帧速度命令，`E803` 对应约 `15 rpm`。当前 `--status-only` 已能收到 `0x100` 上的 `27 01` 位置/速度反馈。由于 direct-CAN `conf_write` 在这套链路上返回失败码，现在推荐使用软件零点：把 yaw 轴手动放到机械/光学中心后执行 `./scripts/motor_reset_zero.sh --record-software-zero configs/t265_yaw_real.conf`。主程序会用 `raw_motor_feedback_deg - yaw-feedback-zero-deg` 作为相对 yaw。`yaw-max-angle=30` 是绝对硬边界，请求超过 `±30°` 的目标会被 clamp 到 `±30°`；如果实际反馈已经在限位外，控制器会把目标强制设为最近的 `±30°` 边界并只允许向内恢复。`yaw-limit-margin-deg=2` 用于接近边界时降低 rpm；`yaw-max-rpm` 是最大输出速度，单位 rpm。

限位扫动脚本：

```bash
./scripts/motor_limit_sweep.sh configs/t265_yaw_real.conf --dry-run
./scripts/motor_limit_sweep.sh configs/t265_yaw_real.conf
```

动作顺序为：如果已经超出限位则先恢复到最近的 `±30°` 边界，然后回到软件零点、向左到 `+yaw-max-angle`、向右到 `-yaw-max-angle`、最后回到软件零点。当前安装方向约定为：目标在画面左侧时应向左转，电机反馈 `pos` 增加。

PID 调参脚本：

```bash
./scripts/motor_pid_tune.sh configs/t265_yaw_real.conf --dry-run
./scripts/motor_pid_tune.sh configs/t265_yaw_real.conf
```

该脚本每次启动都会重新读取 `configs/t265_yaw_real.conf` 中的 `yaw-max-rpm`、`yaw-kp`、`yaw-ki`、`yaw-kd`、`yaw-deadband`、`yaw-feedback-zero-deg` 和 `yaw-max-angle`。动作按固定时间执行，不等待到位：软件零点 `0°`、左侧 `+yaw-max-angle`、右侧 `-yaw-max-angle`、最后回零，每两个坐标之间默认 `1.5s`。这是专门用于 PID 调参的脚本，会按要求无视主程序的限位降速/恢复逻辑；运行前应确认机械空间允许完整扫动。结果 CSV 保存在 `outputs/pid_tune_*.csv`，同名 SVG 折线图保存在 `outputs/pid_tune_*.svg`。CSV 包含时间、目标角度、反馈相对角度、误差、命令 rpm、反馈 rpm、原始 CAN 反馈 ID/payload、`pos_raw`、`vel_raw`、torque 和 PID 参数，用于分析临界震荡值。
