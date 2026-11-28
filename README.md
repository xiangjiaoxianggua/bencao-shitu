# 本草识图

本草识图在本机接收用户提供的图片和中文问题。冻结的 Qwen3.5-0.8B 提取图文表征，自研七域路由按问题选择专家，返回药名、舌象外观属性、药签文字、区域框或头模点位。使用 `--trace` 可以看到每项结果由哪个专家给出。

## 在桌面运行

使用 Python 3.11，在 `desktop` 目录执行以下命令。最后一行的图片路径和问题替换为你自己的输入。

```sh
python -m pip install -r requirements.txt
python prepare.py
python -X utf8 recognize.py --list-experts
python -X utf8 recognize.py "your-photo.jpg" "你的中文问题" --trace
```

在线准备会从原发布方取回固定版本并校验 SHA-256。离线准备时，将同一 Release 的 `desktop-qwen-0.8b.zip` 和 `desktop-experts.zip` 解压到同一目录，执行 `python prepare.py --cache "缓存目录" --offline`。Python 依赖需另行安装。完成准备后可断网推理。[桌面使用说明](desktop/README.md) · [English](README.en.md)

## 项目内容

| 内容 | 入口 |
| --- | --- |
| 路由网络、训练好的参数、重新拟合入口 | [网络](desktop/model.py) · [参数](desktop/parameters/router.pt) · [拟合脚本](desktop/fit_router.py) |
| 专家注册、调度和本地运行 | [注册表](desktop/registry.py) · [调度策略](desktop/policy.py) · [推理入口](desktop/recognize.py) |
| 离线权重来源、哈希与许可 | [文件清单](desktop/assets.json) · [来源和署名](MODEL_SOURCES.md) |
| Android 客户端开发提示词 | [Android 版开发提示词](docs/Android版开发提示词.md) |

原创源码与自研路由参数采用 **AGPL-3.0-only**。第三方模型、标签与派生资料各自保留适用条款。图像输出用于研究，头模坐标适用于正面合成头模。[项目许可证](LICENSE) · [组件许可](MODEL_SOURCES.md)
