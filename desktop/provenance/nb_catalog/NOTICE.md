# 药材命名支路的权重与参考资料

- **药房标本。** Dingcheng Tian、Cui Zhou、Yu Wang、Ruyi Zhang、Yudong Yao 发布的 Ningbo Traditional Chinese Medicine Chinese Herb Medicine Dataset v3，Dataset 2（作者药房实拍），CC BY 4.0。选用覆盖 20 类药房标本的 124 张训练照片，每张都有上游文件 ID、原文件名、原始哈希与缩略图哈希。逐图旋正、转 RGB、最长边缩为至多 256 像素，另存 JPEG，再提取冻结视觉向量。本支路提供单位向量及相应药名，派生标本资料保留 CC BY 4.0 和作者署名。[数据作者与原版](https://data.mendeley.com/datasets/2kjmzjyrmd/3) · [逐图记录](nb_dataset2.json) · [许可](https://creativecommons.org/licenses/by/4.0/)
- **标本编码器。** Meta Platforms, Inc. and affiliates，DINOv2-Small，Apache-2.0。使用固定版的模型权重和配置，在 224×224 RGB 图上运行冻结的编码器。分别归一化 CLS 向量及所有图块向量均值，再拼接归一化成 768 维向量。提供的参考向量用半精度保存。[固定版模型与许可](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) · [模型卡](DINO_MODEL_CARD.md) · [作者项目许可](https://github.com/facebookresearch/dinov2/blob/main/LICENSE) · [本文本随附许可](Apache-2.0.txt)
- **名称文本。** 782 个候选名称来自项目的药名表，整合南京中医药大学中药标本馆、香港浸会大学中药材图像数据库及原分类器的通用名。将三套固定提示编码并归一化得到文本原型。本次使用与果实分支共用的 IIC Chinese-CLIP ViT-B/16 原权重和词表，`build_fruit_text.py` 可用同一接口重算 782 项。编码器的原许可、署名及权重转换说明沿用果实分支。[南京药材名录](https://zybb.njucm.edu.cn/) · [香港药材名录](https://sys01.lib.hkbu.edu.hk/cmed/mmid/index.php?lang=chs) · [IIC 模型页](https://modelscope.cn/models/iic/multi-modal_clip-vit-base-patch16_zh)

自研 20 类药房分类器给出药名概率。代码根据药房置信度和类内特征半径判断何时采用该结果。七域路由及 Herb163 原模型的署名、适用范围和许可见项目根目录模型说明。
