# 模型来源与再发布说明

项目的七域路由及原创代码使用 AGPL-3.0-only。下列上游权重、标签及数据派生物保留原许可。模型版本、字节数和 SHA-256 记录在 [desktop/assets.json](desktop/assets.json)。离线权重包附有上游许可与来源文件。[项目许可证](LICENSE)

| 桌面组件 | 来源、处理及再发布依据 |
| --- | --- |
| Qwen3.5-0.8B | Qwen Team，Apache-2.0。桌面端读取原始冻结权重、分词器和处理器。[固定版本](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) |
| Herb163 | mengze666 的 ResNet-50 ONNX，原仓提供 Apache-2.0。模型沿用上游图，中文标签按原类别顺序提取。[固定版本](https://github.com/mengze666/Image-recognition-of-Chinese-herbal-medicine/tree/a1cd34754ab6e7441a4343e82daae3ae71b27c12) · [来源记录](desktop/provenance/herb163/SOURCE.json) |
| TCMP-300 | Chuanguang Yang（winycg）与 TCMP-300 团队的原植物分类权重使用 Apache-2.0。分类名提取自同一作者以 Apache-2.0 发布的 Space，按原顺序排列。[权重](https://huggingface.co/winycg/TCMP_CLS_MODEL/tree/645540e930b37a6babd725a60d01d49a5c110a7d) · [标签](https://huggingface.co/spaces/winycg/TCMPRecognition/blob/204d8c4fdf8eb75b2456b1ec23b017d059b9d354/app.py) |
| Chinese-CLIP | IIC 发布的 `multi-modal_clip-vit-base-patch16_zh` 模型记录标注 Apache-2.0。将视觉塔及投影导出为 FP16，并以药名文字提示生成文本特征。[原模型](https://www.modelscope.cn/models/iic/multi-modal_clip-vit-base-patch16_zh) · [转换与署名](desktop/provenance/fruit/NOTICE.md) |
| DINOv2-Small | Meta Platforms, Inc. and affiliates，固定发布版标注 Apache-2.0。桌面端用编码器生成药房标本的归一化特征。[固定版本](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) · [标本署名和变换](desktop/provenance/nb_catalog/NOTICE.md) |
| 舌象三属性 | e1010101 发布的领域分类器及 Google ViT 基座标注 Apache-2.0。项目将输出映射为裂纹、红点和齿痕三个外观属性。[领域模型](https://huggingface.co/e1010101/vit-384-tongue-image-segmented-augmented/tree/ce2bc43cd31e6c7bbe614ae730517ba655109d55) · [上游基座](https://huggingface.co/google/vit-base-patch16-384) |
| 药签 OCR | Baidu / PaddlePaddle，两个 PP-OCRv5 模型均标注 Apache-2.0。桌面端使用官方检测和中文识别权重。[检测](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det/tree/0d63e78e2b680928f6b1747d76a08db6e645efb7) · [识别](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec/tree/682f20538d8c086cb2128e5cfac775e6c4904e85) |
| YuNet 与 AcuSim | YuNet 文件采用该模型专属 MIT 许可，Copyright 2020 Shiqi Yu。Qilei Sun、Jiatao Ma、Paul Craig、Linjun Dai、Eng Gee Lim 的 AcuSim 头模材料按固定版说明采用 CC BY 4.0。项目基于正面头模和人脸锚点拟合二维坐标偏移量。[YuNet 原版](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet) · [YuNet 许可](licenses/YuNet-MIT.txt) · [AcuSim 来源与适用范围](desktop/provenance/acupoint/NOTICE.md) |

## 原创路由与数据派生物

七域路由的训练图来源包括 Wikimedia Commons、iNaturalist 的 CC0 照片、Rryann0 的 CC BY 4.0 药材作品、宁波 Dataset 2、项目生成的药签、Yushuang Li 和 Ying Zhao 的 DSCT 舌图及 AcuSim 合成头模。公开路由参数含网络张量和运行配置。[药材作品及署名](https://commons.wikimedia.org/wiki/File:Dried_Astragalus.jpg) · [CC0](https://creativecommons.org/publicdomain/zero/1.0/) · [DSCT 数据](https://doi.org/10.5281/zenodo.5724045) · [AcuSim](https://doi.org/10.5061/dryad.zs7h44jkz)

药房分类器、区域分类头、特征范围和药房参考向量使用 Dingcheng Tian、Cui Zhou、Yu Wang、Ruyi Zhang、Yudong Yao 发布的宁波 NB-TCM-CHM v3 的 Dataset 2 药房实拍照片。公开的派生材料保留 CC BY 4.0 署名及转换记录。[数据与许可](https://data.mendeley.com/datasets/2kjmzjyrmd/3) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## 上游资源链接

[YOLO 原仓](https://github.com/AlvaSquid/YOLO11n-based-Chinese-Herbal-Medicine-Recognition-Model/tree/f2dc69e55ca6c0ea5a14e6471613a88bd3878259) · [qaTCM](https://qatcm.nricm.edu.tw/) · [TCM-Ladder](https://huggingface.co/datasets/timzzyus/TCM-Ladder) · [南京中医药大学中药标本馆](https://zybb.njucm.edu.cn/)
