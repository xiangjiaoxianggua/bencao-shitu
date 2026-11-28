# 桌面推理

本程序以一张图片和中文问题为输入。对复合问题，七域路由分别选择专家，同一张图的基座表征可以复用。命令行默认使用 CPU。

## 安装与推理

使用 Python 3.11，在本目录执行。准备步骤会读取源码内的自研参数，并从固定修订取得模型。包括所有分支的运行文件约 2.59 GB。在线转换 Chinese-CLIP 时还需要存放约 756 MB 的上游原件；离线专家附件中提供已转换的视觉塔。

```sh
python -m pip install -r requirements.txt
python prepare.py
python -X utf8 recognize.py --list-experts
python -X utf8 recognize.py "your-photo.jpg" "你的中文问题" --trace
```

也可以将发布附件 `desktop-qwen-0.8b.zip` 与 `desktop-experts.zip` 解压至同一个缓存目录，运行 `python prepare.py --offline --cache "缓存目录"`。准备程序逐项校验 SHA-256，默认安装到 `work/weights`。自选运行目录时，准备和识别命令都传入 `--weights 路径`。只启用部分专家可以使用 `--experts`。权重、标签、原始许可和转换方式见[模型来源](../MODEL_SOURCES.md)。

## 专家与输出

| 专家 ID | 输入与输出 |
| --- | --- |
| `herb163` | 药材照片，经 Herb163、区域一致性及药房参考特征综合辨名。 |
| `tcmp` | 药用原植物照片，由 TCMP-300 输出类别名称。 |
| `fruit` | 种子、果实照片，结合药房分类器与 118 个药名的图文匹配。 |
| `detection` | 中性药房背景上的标本，返回类别及归一化矩形框。 |
| `tongue` | 紧裁舌体图，输出裂纹、红点、齿痕三个可见属性。 |
| `acupoint` | 正面合成头模，基于面部锚点给出五个拟合位置。 |
| `ocr` | 印刷药签，返回识别文字、数值、原单位和行框。 |

`--trace` 输出记录实际选择的专家、调用状态、读数和空答原因。可使用 `--budget` 限制专家调用。自定义插件通过 `--plugin` 指向本机可信目录。[二维码插件接口](plugins/qr/adapter.py)

## 拟合自己的路由与参考库

随附七域路由将两个 1,024 维向量拼接后送入 2,048 → 96 → 7 网络。使用自己的图像清单训练时，每行 JSON 写 `image`、`domain` 和 `split`。其中 `image` 是相对清单的路径，`domain` 使用表中的专家 ID，`split` 取 `train` 或 `val`。运行 `python -X utf8 fit_router.py my-split.jsonl --out results/my-router`。[训练入口](fit_router.py)

重建药房参考库时，从宁波 Dataset 2 的发布页按清单取得对应原图，保留原文件名并放入自己的照片目录。脚本校验图片哈希，按记录旋转、缩小并编码，随后生成特征。也可以提供已校验的缩略图。[数据来源和署名](provenance/nb_catalog/NOTICE.md)

```sh
python build_nb_bank.py provenance/nb_catalog/nb_dataset2.json my-reference-photos work/weights/herb163/dinov2 rebuilt-nb-pharmacy.npz
```
