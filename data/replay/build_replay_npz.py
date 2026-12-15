# -*- coding: utf-8 -*-
"""S0 dataset -> beadnet_v3.npz（旧域回放，train_v3_384.py ReplayData 格式）。

源: ~/workspace/your_files/beadnet-v2/dataset/{samples.jsonl,images/}
    8496 样本（每源图 3 份多条件采样），图片已统一 192x192 白底 RGB、无 alpha。
目标格式与原 build_dataset_v3.py 输出一致:
    x     uint8   (N,192,192,3)  原图
    lab   float32 (N,32,32,3)    BOX 缩 32 的平均色转 Lab（ReplayData 不用，
                                  保留以兼容 train_v3_arbitrary.Data）
    fg    uint8   (N,32,32)      教师掩码 target_codes>=0，BOX 缩 32 后 >0.5；
                                  mode=1 满格恒全 1（已校验 target 全填）
    split int8    (N,)           0=train 1=val（S0 无 test）
    dom   int8    (N,)           DOM_NAMES: 1=toonout 2=emoji(twemoji)
    mode  int8    (N,)           cond[6]: 0=去背景 1=满格
样本顺序与 samples.jsonl 一致，不去重（保留 S0 的 mode 比例与掩码网格多样性）。
本地内存紧：x/lab/fg 用 memmap 落盘，npz 用 zipfile 流式写入。
"""
import os, json, time, zipfile, collections
import numpy as np
from PIL import Image

SRC = os.path.expanduser('~/workspace/your_files/beadnet-v2/dataset')
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(OUT_DIR, 'beadnet_v3.npz')
TMP = os.path.join(OUT_DIR, '.tmp_memmap')
DOM = {'toonout': 1, 'twemoji': 2}          # train_v3_384 DOM_NAMES
SPLIT = {'train': 0, 'val': 1}


def srgb_to_lab(rgb255):
    """同 train_v3_384.srgb_to_lab_torch 的 numpy 版，输入 float [...,3] 0-255。"""
    c = rgb255.astype(np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = (lin @ M.T) / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(np.maximum(xyz, 1e-8)),
                 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16,
                     500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], -1).astype(np.float32)


def main():
    t0 = time.time()
    os.makedirs(TMP, exist_ok=True)
    # 先数行数定 N（samples.jsonl 152MB，只数换行）
    with open(os.path.join(SRC, 'samples.jsonl'), 'rb') as f:
        n = sum(chunk.count(b'\n') for chunk in iter(lambda: f.read(1 << 20), b''))
    print(f'samples N={n}', flush=True)

    x = np.memmap(os.path.join(TMP, 'x.dat'), np.uint8, 'w+', shape=(n, 192, 192, 3))
    lab = np.memmap(os.path.join(TMP, 'lab.dat'), np.float32, 'w+', shape=(n, 32, 32, 3))
    fg = np.memmap(os.path.join(TMP, 'fg.dat'), np.uint8, 'w+', shape=(n, 32, 32))
    split = np.zeros(n, np.int8); dom = np.zeros(n, np.int8); mode = np.zeros(n, np.int8)
    lab_cache = {}   # image -> lab32，2998 张共 ~37MB
    stats = collections.Counter()

    with open(os.path.join(SRC, 'samples.jsonl')) as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            assert r['dataset'] in DOM and r['split'] in SPLIT, r['dataset']
            m = int(r['cond'][6]); assert m in (0, 1)
            tc = np.array(r['target_codes'])
            assert list(tc.shape) == list(r['grid_hw']), (tc.shape, r['grid_hw'])
            mask = tc >= 0
            if m == 1:
                assert mask.all(), f'mode1 但 target 有空格 idx={i}'
                fg[i] = 1
            else:
                # 教师掩码 BOX 缩到 32，覆盖率 >0.5 为前景（同原 alpha32 约定）
                fg[i] = (np.array(Image.fromarray((mask * 255).astype(np.uint8))
                                  .resize((32, 32), Image.BOX)) > 127).astype(np.uint8)
            im = Image.open(os.path.join(SRC, r['image'])).convert('RGB')
            assert im.size == (192, 192), (r['image'], im.size)
            x[i] = np.array(im)
            if r['image'] not in lab_cache:
                cm = np.array(im.resize((32, 32), Image.BOX)).astype(np.float32)
                lab_cache[r['image']] = srgb_to_lab(cm)
            lab[i] = lab_cache[r['image']]
            split[i] = SPLIT[r['split']]; dom[i] = DOM[r['dataset']]; mode[i] = m
            stats[(r['dataset'], r['split'], m)] += 1
            if (i + 1) % 2000 == 0:
                print(f'  {i+1}/{n} {time.time()-t0:.0f}s', flush=True)
    for a in (x, lab, fg):
        a.flush()
    print('stats', dict(sorted(stats.items())), flush=True)

    # 流式写 npz（等价 np.savez_compressed，但不把 x 全载入内存）
    arrays = [('x', x), ('lab', lab), ('fg', fg),
              ('split', split), ('dom', dom), ('mode', mode)]
    with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name, arr in arrays:
            with zf.open(name + '.npy', 'w', force_zip64=True) as fp:
                np.lib.format.write_array(fp, np.asanyarray(arr), allow_pickle=False)
            print(f'  wrote {name} {arr.shape} {arr.dtype} {time.time()-t0:.0f}s', flush=True)

    meta = dict(source='beadnet-v2 S0 dataset (samples.jsonl+images)', n=int(n),
                input=192, fg_grid=32,
                split={k: int((split == v).sum()) for k, v in SPLIT.items()},
                dom={'toonout(1)': int((dom == 1).sum()), 'emoji/twemoji(2)': int((dom == 2).sum())},
                mode={'strip(0)': int((mode == 0).sum()), 'full(1)': int((mode == 1).sum())},
                fg='target_codes>=0 BOX->32 >0.5; mode1 all-ones',
                lab='BOX32 mean color -> Lab float32 (ReplayData unused)',
                note='sample order = samples.jsonl, no dedup; no test split')
    json.dump(meta, open(os.path.join(OUT_DIR, 'meta_replay.json'), 'w'),
              ensure_ascii=False, indent=1)
    print('meta', meta)
    print(f'saved {OUT} {os.path.getsize(OUT)/1e6:.1f} MB  total {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
