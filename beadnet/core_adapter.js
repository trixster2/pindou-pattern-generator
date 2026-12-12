// Node adapter: reuse frozen core.js quantize+match. stdin JSON -> stdout JSON
const core=require('../web/js/core.js');
const fs=require('fs');
let input='';process.stdin.on('data',d=>input+=d);process.stdin.on('end',()=>{
  const req=JSON.parse(input);
  const palTxt=fs.readFileSync(__dirname+'/../web/js/palettes.js','utf8');
  const palData=JSON.parse(palTxt.split('=').slice(1).join('=').trim().replace(/;$/,''));
  const mard=palData.brands.find(b=>b.id==='mard');
  const palette=mard.colors;
  const px=new Uint8ClampedArray(Buffer.from(req.rgba_b64,'base64'));
  const cells=core.quantize(px,req.grid,req.grid,req.cell_size,req.mode||'mean');
  let res=core.match(cells,req.grid,req.grid,palette,{algo:'ciede2000'});
  let idx=Array.from(res.idx), delta=Array.from(res.delta);
  if(req.max_colors){
    const lim=core.limitColors(Int16Array.from(idx),palette,req.max_colors);
    idx=Array.from(lim.idx||lim);
  }
  process.stdout.write(JSON.stringify({idx,delta,codes:palette.map(c=>c.c)}));
});
