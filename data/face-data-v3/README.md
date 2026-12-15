# 真人数据扩充 face-data-v3

- 新增真人照片 1200 张（目标 1100+），与 `real-data-v3` 全部 2000 个 Openverse id 零重叠（原 portrait 400 亦不重复）；合计真人 1600。
- 来源 Openverse API，`license=cc0,by,by-sa`、`categories=photograph`、`mature=false`，49 个多样化人物查询（性别/年龄/族裔/职业/场景）；逐张授权见 `manifest.json`（creator/license/license_version/license_url/source/foreign_landing_url/url/attribution/query）。
- 授权分布：CC BY 998（2.0:996, 4.0:2）/ CC BY-SA 195（2.0:178, 3.0:4, 4.0:13）/ CC0 7；来源 flickr 1176 / wikimedia 24。BY/BY-SA 使用须保留 attribution。
- `images512/`：中心裁方 → 512×512 JPEG q90（源为 Openverse 600px 缩略图）。
- 面部检测 `faces.json`（key=文件名，框为 512 像素坐标 + *_norm 归一化）：优先 OpenCV Haar（frontal_alt2/frontal_default/profile+翻转，`.pylibs` 内 opencv-python-headless 4.10，级联 xml 在 `cascades/`），Haar 未检出的再用 YuNet ONNX 补检（method=yunet，含 score）。
  - 检出 1022/1200 = 85.2%（Haar 772 = 64.3%，YuNet 补 +250）；多脸 253 张（primary=最大脸）；未检出 178 张保留并标记 detected=false。
  - 主脸宽中位数 140px；w<56px 共 59 张（小脸/疑似误检，如无头裙装、玩偶），训练筛选建议 primary.w>=80。
- `qimages512/` Q版教师图 1022 张（与原图同名，仅有脸图）：以主脸下巴/颈线为界，上半部纵向放大 1.25x（脸占画面过大时自动封顶、实际倍率记 faces.json 的 q_scale_y）、横向绕脸中心放大 1.20x 向下平滑衰减，下半部相应压缩；肤色区（脸椭圆∩YCrCb 肤色）双边滤波两遍平滑融合。
- `qc.png`：24 张抽样（Haar/YuNet 各 12）原图（红框）|Q版 对照。已知噪声：Flickr 标签污染含少量绘画/老照片/cosplay/玩偶，及多人合影小脸。
- 脚本：download.py / process.py（Haar+Q变形）/ pass2_yunet.py；统计 stats.json。
