# 果实与种子命名分支

公开分支使用两类输入证据。药房分类器以宁波数据作者实拍的药房照片的颜色、纹理预测 20 类药材。它给出的校准置信度达到 0.90，并且图像描述子位于所预测类别的训练范围内时，采用该分类结果。其他图像用 Chinese-CLIP 在 118 个药名的文本提示中排序。两种方法首选不同时，进一步查询宁波药房标本的 DINOv2 特征。若最相似标本与 20 类首选同名且余弦相似度达到 0.85，保留药房判断。输出给出候选名称的相对分数。药房分类器使用单独拟合的温度参数。

## 权重与转换

Chinese-CLIP 由 An Yang、Junshu Pan、Junyang Lin、Rui Men、Yichang Zhang、Jingren Zhou、Chang Zhou 等发布。此版本使用 IIC 官方 `multi-modal_clip-vit-base-patch16_zh` 检查点。ModelScope 模型记录的 License 字段为 Apache License 2.0，授权覆盖该模型发行。随包保留全文。[模型主页](https://www.modelscope.cn/models/iic/multi-modal_clip-vit-base-patch16_zh) · [权利人模型元数据](https://www.modelscope.cn/api/v1/models/iic/multi-modal_clip-vit-base-patch16_zh) · [Apache-2.0](Apache-2.0.txt)

原有 `pytorch_model.bin` 大小 755,560,569 字节，SHA-256 为 `7198e28a6741c77c78df6ada4f4071aedb3ee3c57425f5fff0cf8603bc04a14d`。本项目拆分融合的 Q/K/V 投影、转置输出投影，将视觉塔和视觉投影转成 FP16 存储。CPU 推理还原为 float32，模型结构和通道顺序保持对应。精简塔含 86,192,640 个参数。固定原版可在线下载，下载后必须通过哈希检查。提供本地原件时，转换全程可离线执行。[上游固定权重](https://www.modelscope.cn/models/iic/multi-modal_clip-vit-base-patch16_zh/resolve/e6d9ca1cf467fb979d8511ed8349d29bdfd8ea1b/pytorch_model.bin) · [转换代码](../../prepare_fruit_vision.py)

三条中文模板为“某药名”“中药材某药名”“这是一张中药饮片某药名的照片”。每个模板使用同一 IIC 模型的文本编码器计算单位向量，按药名平均后再次归一化。118 项词表来自中药图录的通用名和药用部位，以及原 20 类药名。本项目重新计算提示向量，文件包含 `text`、`logit_scale` 两个字段。[固定词表文件](https://www.modelscope.cn/models/iic/multi-modal_clip-vit-base-patch16_zh/resolve/ad8c6c743a7c572f9d8028666c45d3a122cb3467/vocab.txt) · [文本编码脚本](../../build_fruit_text.py) · [南京中医药大学标本馆](https://zybb.njucm.edu.cn/) · [香港浸会大学中药材图像数据库](https://sys01.lib.hkbu.edu.hk/cmed/mmid/index.php?lang=chs)

## 药房照片与判别范围

药房 20 类数据来自 Dingcheng Tian、Cui Zhou、Yu Wang、Ruyi Zhang、Yudong Yao 发布的 Ningbo Traditional Chinese Medicine Chinese Herb Medicine Dataset v3。项目采用 Dataset 2 药房照片提取颜色与纹理特征，每类存储均值与特征距离半径。该数据发布者采用 CC BY 4.0。[数据来源](https://doi.org/10.17632/2kjmzjyrmd.3) · [许可](https://creativecommons.org/licenses/by/4.0/)
