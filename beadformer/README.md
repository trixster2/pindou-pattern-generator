# BeadFormer 训练框架

直接输入输出的色卡原生拼豆模型：图片 + 色卡可用掩码(291维) + 网格 + maxColors + 模式 → 色号矩阵 + 前景掩码 + 风险图。

## 文件
- `model.py` — BeadFormerS (3.7M参数)：色卡Lab嵌入、条件FiLM、网格token、Transformer
- `train.py` — 初始训练（300轮，acc 0.424 / ΔE 10.34 / fgIoU 0.917）
- `finetune.py` — 微调（细节权重×8、fg×3、色数惩罚；200轮 acc 0.452 / ΔE 9.69 / fgIoU 0.926）
- `prepare_ft_data.py` — 数据准备（翻转扩增、细节权重图）
- `方案复述.md` — 完整方案、结果、教训
- `README_FT.md` — 微调说明

## ⚠️ 已知问题（必读）
1. **标签 max_colors=12 已取消**：`prepare_ft_data.py` 沿用旧标签上限12，面部细节在标签阶段被合并。必须按 MARD 八档 (24/48/72/96/120/221/264/291) 档位采样重新生成标签。
2. mask 值用 -1e4 不要 -1e9（loss爆炸）。
3. soft loss 只取最近16色并按可用色重归一化。
4. ToonOut 实际597对（非1228），翻转到1194。
5. 色数惩罚压不住真实图色数（47-60色），需推理时全局色号选择硬保证。

## 训练
```bash
# AMD Radeon Cloud W7900D 48GB, PyTorch 2.10, bf16
PYTORCH_ALLOC_CONF=expandable_segments:True python3 -u train.py
PYTORCH_ALLOC_CONF=expandable_segments:True python3 -u finetune.py
```
权重文件（.pt/.npz）为二进制，不在仓库内，本地保存。
