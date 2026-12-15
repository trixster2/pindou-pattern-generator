# 真实场景微调数据 V3

- 来源：Openverse 开放授权（CC0 / CC BY / CC BY-SA），逐张记录在 `manifest.json`（作者、授权、原链接、attribution）。
- 类别：portrait 400 / pet 400 / food 300 / landscape 300 / street 300 / anime_goods 300，共 2000。
- `beadnet_real_v3.npz` 与 `train_v3_arbitrary.py` 兼容：`x`(N,192,192,3 uint8) / `lab`(N,52,52,3 float32 教师格Lab) / `fg` / `split`(0 train,1 val 分层10%) / `dom`(=4 photo) / `mode`(0 去背景主体,1 满格)。
- 额外字段：`fg_seg`(ISNet 192掩码)、`fg512`(ISNet 512掩码)、`cat`、`teacher52`(52格最近MARD291色号索引)、`teacher_fg52`。
- 512 版本：`images512/` 中心裁方 512×512 JPEG（源图为 Openverse 600px 缩略图，个别源图小于512为放大），配合 npz 内 `fg512` 供 512/384 输入改造。
- FG 规则：landscape/street 无单一主体，mode=1 满格且不跑 ISNet（fg_seg/fg512 为 0）；其余类 ISNet 掩码占比 <3% 或 >97% 回退 mode=1。
- 教师标签：格均色→Lab→最近 MARD291（teacher52）；训练脚本本身由 x 实时算 gt Lab。
- 注意：anime_goods 为手办/cosplay/周边实拍，非动漫原画；CC BY/BY-SA 使用时需保留 attribution（manifest 内）。
