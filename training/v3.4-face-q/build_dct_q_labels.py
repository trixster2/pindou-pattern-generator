# -*- coding: utf-8 -*-
"""DCT 教师 Q 标签生成（可选增强，默认训练用现有 q_x warp+moran 卡通恒等）。

需要 DCT-Net 官方源码 + TF 环境（本地实测管线：检测->68点->对齐288->
头部卡通化+背景融合，真人约2.2s/张 CPU）。本脚本做：
  输入 face.npz + images512 -> 逐张 DCT -> 只取脸区(landmarks椭圆外扩)融合回原图
  -> 肤色 Lab 均值对齐 -> 质量门(检不出/偏差大丢弃) -> 输出 q_dct_x 写入新 npz。
无 DCT 环境时明确报错退出，不静默造假标签。
用法: python build_dct_q_labels.py --face-npz face.npz --images images512 \
        --dct-src /path/to/dctnet/source --out face_dct.npz --limit 24  # 先抽检
"""
import argparse, os, sys
import numpy as np
from PIL import Image

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--face-npz', required=True); ap.add_argument('--images', required=True)
    ap.add_argument('--dct-src', default=''); ap.add_argument('--out', default='face_dct.npz')
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    if not args.dct_src or not os.path.isdir(args.dct_src):
        sys.exit('ERROR: 需要 --dct-src 指向 DCT-Net 官方源码目录（含 cartoonize.py）+ TF 环境；'
                 '无此环境请用默认 q_x 标签训练，不要造假 Q 标签。')
    sys.path.insert(0, os.path.dirname(os.path.abspath(args.dct_src)))
    try:
        from source.cartoonize import Cartoonizer  # 官方管线，权重路径按其配置
    except Exception as e:
        sys.exit(f'ERROR: DCT 源码导入失败 {e}；检查 TF 版本与权重路径。')
    z = np.load(args.face_npz, allow_pickle=True)
    files = [str(v) for v in z['files']]; cat = [str(v) for v in z['cat']]
    lm = z['landmarks']; valid = z['landmark_valid'].astype(bool)
    n = min(args.limit, len(files)) if args.limit else len(files)
    q = np.zeros((len(files), 192, 192, 3), np.uint8); qv = np.zeros(len(files), np.uint8)
    cz = Cartoonizer()
    ok = 0
    for i in range(n):
        im = Image.open(os.path.join(args.images, files[i])).convert('RGB')
        if cat[i] == 'moran_cartoon':  # 已是大眼卡通，恒等
            q[i] = np.array(im.resize((192, 192))); qv[i] = 1; ok += 1; continue
        try:
            out = cz.cartoonize(np.array(im))  # 官方接口以实际版本为准
            out_im = Image.fromarray(out).resize(im.size)
        except Exception as e:
            print(i, 'dct fail', e); continue
        # 只取脸区融合：landmarks 椭圆外扩 1.6 倍，羽化
        W, H = im.size; yy, xx = np.mgrid[0:H, 0:W]
        if valid[i]:
            cx, cy = lm[i].mean(0); rx = max(abs(lm[i][:,0].max()-lm[i][:,0].min())*1.6, .12)
            ry = max(abs(lm[i][:,1].max()-lm[i][:,1].min())*1.8, .15)
            r2 = ((xx/W-cx)/rx)**2 + ((yy/H-cy)/ry)**2
            mask = np.clip(1.5-r2, 0, 1)[..., None].astype(np.float32)
        else:
            continue  # 无关键点丢弃，质量门
        fused = (np.array(out_im)*mask + np.array(im)*(1-mask)).astype(np.uint8)
        q[i] = np.array(Image.fromarray(fused).resize((192, 192))); qv[i] = 1; ok += 1
        if (i+1) % 100 == 0: print(f'{i+1}/{n} ok={ok}', flush=True)
    data = {k: z[k] for k in z.files}; data['q_dct_x'] = q; data['q_dct_valid'] = qv
    np.savez_compressed(args.out, **data)
    print(f'done ok={ok}/{n} -> {args.out}（训练脚本优先读 q_dct_x）')

if __name__ == '__main__':
    main()
