车辆检测

验证环境为 Python 3.11、OpenCV 4.10.0。检测使用 NumPy，离线评估另需 SciPy。

打开 PyQt6 桌面前端（需安装 PyQt6）
  python vehicle_gui.py

在窗口中打开本地视频，选择 YOLOX 或 LBP，点击“开始”。支持暂停、继续和停止。
右侧显示当前帧检测框数、已处理帧数、实际显示 FPS 和单帧检测耗时。
“打开评估报告”显示本次检测统计。每次运行生成的评估报告_*.txt 保存在项目根目录。

使用项目自带的 LBP 级联分类器
  python regizeCar.py --detector lbp --video video/1.mp4

使用 YOLOX-S 检测整车框
  python regizeCar.py --detector yolox --video video/1.mp4

播放窗口会显示检测器、已显示帧数、当前帧车辆框数、滚动 FPS 和推理耗时。
按 q 退出。YOLOX 可用 --confidence 和 --nms-threshold 调整阈值。
models/object_detection_yolox_2022nov.onnx 来自 OpenCV Zoo，使用 Apache 2.0 许可证。
模型来源 https://huggingface.co/opencv/opencv_zoo/blob/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx
SHA-256 c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063
许可证见 models/LICENSE-YOLOX.txt。

使用原有 12 帧标注复跑对比
  python evaluateCar.py --detector lbp --output vehicle-evaluation/revision/fresh-lbp.json
  python evaluateCar.py --detector yolox --output vehicle-evaluation/revision/fresh-yolox.json

使用未参与调参的 8 帧标注
  python evaluateCar.py --detector yolox --annotations vehicle-evaluation/revision/holdout-labels.json --output vehicle-evaluation/revision/fresh-holdout.json

评估脚本用相同的统计范围和 IoU 0.50 一对一匹配规则，输出逐帧 JSON。
最终对比报告见 vehicle-evaluation/revision/report.txt，原始结果见 vehicle-evaluation/report.txt。
实时状态和部署建议见 vehicle-evaluation/revision/deployment-notes.txt。

使用 resizeImage.py 可将级联分类器样本统一缩放至 100×100，默认写入 image/resized_positive。
