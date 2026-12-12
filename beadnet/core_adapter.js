const core=require('../web/js/core.js');
const fs=require('fs');
let input='';process.stdin.on('data',d=>input+=d);process.stdin.on('end',()=>{
  const req=JSON.parse(input);
  const palTxt=fs.readFileSync(__dirname+'/../web/js/palettes.js','utf8');
  const palData=JSON.parse(palTxt.split('=').slice(1).join('=').trim().replace(/;$/,''));
  const palette=palData.brands.find(b=>b.id==='mard').colors;
  const px=new Uint8ClampedArray(Buffer.from(req.rgba_b64,'base64'));
  const cells=core.quantize(px,req.grid,req.grid,req.cell_size,req.mode||'mean');
  let res=core.match(cells,req.grid,req.grid,palette,{algo:'ciede2000'});
  let idx=Array.from(res.idx);
  if(req.max_colors) idx=Array.from(core.limitColors(Int16Array.from(idx),palette,req.max_colors));
  // recompute delta against FINAL color index
  const delta=idx.map((ci,i)=>{
    if(ci<0||!cells[i]) return 0;
    const lab=core.rgbToLab(cells[i].r,cells[i].g,cells[i].b);
    const p=palette[ci];
    return core.ciede2000(lab[0],lab[1],lab[2],p.L,p.a,p.b);
  });
  process.stdout.write(JSON.stringify({idx,delta,codes:palette.map(c=>c.c)}));
});
