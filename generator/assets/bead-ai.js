/* BeadFormer v3.3.0-face（384 输入）浏览器端推理 + 边框自动路由。
   引擎：WebGPU+fp16 权重优先，无 WebGPU/失败自动回退 WASM 多线程+fp32（见下方双引擎加载）。
   模型：assets/beadformer_v3_fp16.onnx / beadformer_v3.onnx（动态 grid_map，任意方格），懒加载+预加载
   输入 image float32[1,3,384,384]（旧 v3.1 为 192，模型与输入尺寸必须同批，靠 ?v= 防缓存串版）
   前景：模型 FG 与 u2netp 分割 FG 自动二选一（chooseFg，阈值同对比页实测口径）
   选豆：CIEDE2000 最近色 + 贪心限色（与 bead.ts / beadcore 同口径）
   边框：H7 黑膨胀 1 格；自动路由看主体边缘——已有深描边→无边框，
         边缘偏浅/色块平整→有边框，边缘过渡复杂（照片感）→无边框。 */
(function () {
  'use strict';
  var PAL = [["A1",249,240,205,94.68,-2.56,18.03],["A10",255,157,85,73.57,30.44,52.1],["A11",255,221,153,89.52,2.74,37.72],["A12",252,181,143,79.46,21.3,29.58],["A13",255,187,89,80.47,15.02,57.91],["A14",255,109,64,63.81,53.14,51.71],["A15",253,255,68,97.16,-21.0,82.73],["A16",254,249,174,96.77,-9.34,36.68],["A17",255,227,110,90.47,-4.14,59.64],["A18",254,207,152,85.99,9.45,33.58],["A19",253,123,114,66.73,48.75,28.47],["A2",251,251,212,97.74,-6.33,18.74],["A20",239,205,103,83.44,0.01,54.38],["A21",255,227,149,90.95,-0.73,41.57],["A22",255,243,164,95.18,-7.15,39.58],["A23",243,213,191,87.2,7.07,14.71],["A24",251,248,201,96.76,-6.43,23.0],["A25",255,214,125,87.41,3.64,48.96],["A26",255,187,39,80.15,12.99,76.2],["A3",250,252,159,97.0,-14.03,44.33],["A4",255,233,83,91.76,-8.8,72.36],["A5",244,215,56,86.07,-5.56,75.99],["A6",253,173,73,76.83,20.66,61.04],["A7",255,124,47,66.43,45.51,61.86],["A8",234,202,73,81.96,-2.42,65.68],["A9",255,153,90,72.75,32.79,48.71],["B1",230,238,50,90.87,-22.9,81.54],["B10",149,211,194,80.11,-23.34,2.09],["B11",93,114,42,44.98,-19.56,36.42],["B12",21,111,64,41.05,-37.15,19.09],["B13",217,247,148,93.19,-25.19,44.35],["B14",173,233,69,85.8,-42.16,69.59],["B15",46,81,50,31.1,-20.24,14.37],["B16",198,237,156,89.38,-26.33,35.21],["B17",155,177,58,68.55,-23.98,55.85],["B18",230,238,73,90.99,-21.97,74.59],["B19",37,184,140,66.95,-47.62,11.91],["B2",91,228,25,80.62,-67.77,75.23],["B20",194,240,204,90.85,-21.61,12.59],["B21",20,106,107,40.44,-23.28,-7.58],["B22",11,60,67,22.68,-12.92,-8.9],["B23",48,57,33,22.53,-8.83,13.75],["B24",238,252,165,96.21,-17.83,40.19],["B25",78,132,109,50.95,-23.56,6.84],["B26",140,122,54,51.57,-1.78,39.01],["B27",209,220,193,86.3,-8.46,12.01],["B28",158,229,185,85.41,-31.13,14.5],["B29",197,226,84,85.46,-28.83,64.01],["B3",124,238,157,85.94,-49.78,29.45],["B30",236,251,208,96.57,-12.19,18.99],["B31",196,230,181,87.81,-19.96,20.27],["B32",155,171,90,67.15,-18.26,39.61],["B4",30,249,66,86.21,-80.86,69.62],["B5",0,189,53,67.01,-66.29,54.58],["B6",90,232,186,83.67,-48.97,11.14],["B7",3,172,136,62.76,-45.94,8.13],["B8",2,157,38,56.35,-58.06,49.23],["B9",38,82,58,31.24,-21.65,9.52],["C1",232,255,231,97.81,-11.77,8.93],["C10",62,188,226,71.2,-22.0,-28.89],["C11",3,185,185,68.18,-37.69,-11.08],["C12",28,51,77,20.64,0.14,-18.71],["C13",205,232,255,90.74,-4.12,-14.08],["C14",213,253,255,96.66,-12.33,-5.23],["C15",35,196,198,72.17,-37.27,-12.21],["C16",23,87,168,37.53,11.66,-48.97],["C17",80,211,236,78.66,-27.99,-22.82],["C18",28,51,68,20.17,-3.24,-13.36],["C19",23,135,162,51.97,-19.59,-22.68],["C2",188,249,246,93.92,-19.61,-4.78],["C20",0,130,190,51.47,-7.62,-39.59],["C21",190,221,255,86.94,-2.87,-19.89],["C22",103,180,190,68.93,-21.13,-12.5],["C23",194,220,235,86.33,-5.52,-10.23],["C24",125,196,255,76.71,-6.38,-35.85],["C25",169,229,229,87.06,-18.86,-6.15],["C26",47,153,179,58.64,-20.91,-22.13],["C27",235,245,252,95.99,-2.0,-4.5],["C28",187,207,237,82.54,-0.43,-17.01],["C29",75,91,163,40.61,15.27,-40.94],["C3",160,226,251,86.42,-14.7,-18.74],["C4",66,204,255,77.02,-20.45,-35.53],["C5",1,172,235,66.14,-14.55,-41.71],["C6",80,169,240,66.8,-4.71,-43.32],["C7",1,136,211,54.36,-3.08,-46.95],["C8",16,84,192,38.3,22.88,-61.87],["C9",49,75,202,37.75,35.12,-68.54],["D1",174,180,242,74.86,11.46,-31.49],["D10",54,27,80,16.24,25.14,-27.56],["D11",185,186,225,76.6,7.58,-19.56],["D12",222,154,212,71.82,34.45,-19.39],["D13",185,2,149,42.05,72.09,-29.34],["D14",139,39,155,36.57,56.71,-42.18],["D15",47,31,144,22.29,41.43,-59.19],["D16",226,225,238,89.95,2.72,-6.2],["D17",196,212,246,84.73,1.64,-18.44],["D18",164,94,199,51.86,46.48,-43.55],["D19",216,195,215,81.04,10.89,-7.27],["D2",133,142,221,61.27,16.21,-41.34],["D20",156,50,178,42.1,60.63,-46.94],["D21",154,0,155,36.44,67.56,-42.25],["D22",51,57,149,28.9,27.86,-51.43],["D23",234,218,252,89.24,11.64,-14.54],["D24",119,134,229,58.63,19.78,-50.02],["D25",72,79,199,39.73,34.53,-63.51],["D26",233,195,246,83.45,22.35,-20.09],["D3",48,84,175,37.96,19.13,-52.39],["D4",24,42,132,22.0,28.04,-52.23],["D5",184,67,197,49.78,63.75,-45.53],["D6",172,123,222,60.08,38.07,-43.53],["D7",110,57,154,35.15,41.84,-44.08],["D8",226,211,255,86.99,13.37,-19.57],["D9",213,185,248,79.4,21.8,-27.48],["E1",253,211,204,87.89,13.63,8.97],["E10",211,56,147,50.44,66.98,-14.81],["E11",252,221,210,90.35,8.98,9.33],["E12",255,161,197,76.55,39.48,-3.71],["E13",182,0,109,39.67,67.29,-8.31],["E14",255,209,186,87.2,12.88,17.5],["E15",242,207,208,86.04,12.4,4.06],["E16",255,236,222,94.54,4.17,9.1],["E17",255,226,234,92.4,11.24,-0.24],["E18",255,201,214,85.95,21.07,0.9],["E19",255,210,231,88.51,19.07,-4.37],["E2",254,205,223,87.03,20.04,-2.32],["E20",216,199,209,81.87,7.68,-2.83],["E21",189,157,161,67.66,12.47,2.35],["E22",204,120,167,60.84,39.06,-10.92],["E23",147,122,141,54.08,13.1,-6.66],["E24",246,228,249,92.54,9.78,-7.95],["E3",255,151,195,74.41,44.32,-5.77],["E4",232,100,158,60.55,56.84,-5.76],["E5",245,81,162,59.81,68.97,-8.96],["E6",255,52,107,56.86,75.99,19.4],["E7",198,53,120,46.86,61.57,-4.1],["E8",255,219,233,90.69,14.71,-2.21],["E9",233,112,204,64.38,57.95,-26.18],["F1",253,149,123,72.1,36.48,30.58],["F10",167,77,34,43.71,34.35,41.55],["F11",111,32,31,25.3,34.72,20.43],["F12",253,77,106,59.19,67.79,23.06],["F13",221,66,47,51.24,59.02,45.54],["F14",255,169,173,77.67,32.13,11.03],["F15",200,0,32,41.83,67.14,42.94],["F16",255,217,200,89.42,10.66,13.28],["F17",247,155,113,72.5,30.22,36.32],["F18",211,124,70,60.52,29.15,43.29],["F19",193,68,74,46.93,50.36,23.95],["F2",252,61,69,56.55,70.78,41.0],["F20",205,147,145,66.44,21.6,9.77],["F21",244,177,180,78.45,24.82,8.17],["F22",255,208,203,87.33,15.77,8.72],["F23",245,126,102,65.98,43.47,33.91],["F24",252,193,196,83.35,21.53,6.69],["F25",229,75,79,54.3,59.56,31.63],["F3",247,73,65,57.0,65.25,43.47],["F4",252,40,60,54.6,75.69,43.85],["F5",216,1,39,45.32,71.13,43.63],["F6",176,68,61,43.81,43.6,27.16],["F7",151,25,55,33.03,51.45,16.2],["F8",188,1,39,39.35,64.27,35.67],["F9",226,103,122,59.23,49.58,13.1],["G1",255,226,206,91.73,6.88,13.42],["G10",200,129,53,60.1,20.93,50.65],["G11",224,197,147,80.68,2.39,28.61],["G12",235,187,131,78.95,10.22,34.89],["G13",183,113,74,54.42,23.8,33.05],["G14",141,97,76,45.27,15.19,19.14],["G15",252,249,224,97.56,-3.15,12.36],["G16",242,217,186,87.99,3.92,18.44],["G17",86,64,60,29.34,8.9,6.15],["G18",255,228,204,92.18,5.56,15.09],["G19",225,148,58,67.65,21.52,57.08],["G2",255,202,170,85.2,14.49,23.15],["G20",169,64,35,41.57,41.61,39.02],["G21",203,142,119,64.47,20.32,21.53],["G3",244,195,165,82.37,13.36,21.73],["G4",225,179,131,76.0,10.46,30.84],["G5",237,148,53,69.07,26.33,61.03],["G6",245,151,52,70.73,28.02,63.34],["G7",157,91,62,45.63,24.19,28.19],["G8",89,42,33,23.3,20.67,15.76],["G9",230,180,131,76.74,11.92,31.91],["H1",226,226,226,89.88,-0.0,0.0],["H10",238,233,234,92.75,1.85,0.11],["H11",206,205,213,82.69,1.82,-3.84],["H12",255,245,237,97.1,2.0,5.04],["H13",243,225,201,90.38,2.34,13.97],["H14",207,215,211,85.29,-3.44,1.03],["H15",152,166,168,67.11,-4.5,-2.72],["H16",59,47,35,20.38,3.35,9.77],["H17",241,237,237,94.05,1.34,0.47],["H18",255,253,240,99.14,-1.55,6.45],["H19",246,239,226,94.66,0.16,7.12],["H2",255,255,255,100.0,-0.0,0.0],["H20",148,159,163,64.75,-3.08,-3.42],["H21",247,243,228,95.78,-1.2,7.7],["H22",202,202,213,81.62,2.06,-5.46],["H23",154,157,148,64.26,-2.78,4.33],["H3",179,179,179,72.94,-0.0,0.0],["H4",134,134,134,55.93,-0.0,0.0],["H5",71,71,71,30.16,-0.0,0.0],["H6",44,44,44,18.0,-0.0,0.0],["H7",0,0,0,0.0,0.0,0.0],["H8",231,214,219,87.09,6.7,-0.34],["H9",228,231,227,91.32,-1.72,1.59],["M1",188,198,184,78.78,-6.01,5.83],["M10",197,177,188,74.16,9.08,-2.98],["M11",159,116,148,54.03,22.27,-10.68],["M12",100,71,73,33.34,12.74,3.72],["M13",209,144,102,65.33,19.93,32.14],["M14",199,115,97,57.34,31.16,24.29],["M15",117,125,123,51.7,-3.39,0.06],["M2",138,163,133,64.4,-14.59,12.74],["M3",105,125,128,50.95,-6.58,-4.07],["M4",218,206,190,83.32,1.48,9.45],["M5",208,204,170,81.56,-4.23,17.48],["M6",176,167,130,68.37,-2.74,20.35],["M7",180,164,151,68.38,3.61,8.85],["M8",179,130,129,59.1,18.74,8.01],["M9",165,135,103,58.33,6.8,21.51],["P1",252,248,249,97.9,1.5,-0.01],["P10",213,200,233,82.56,10.66,-14.66],["P11",243,236,200,93.11,-3.42,18.33],["P12",230,238,241,93.59,-2.1,-2.37],["P13",169,203,241,80.46,-2.7,-22.41],["P14",49,119,176,48.23,-2.55,-36.57],["P15",102,133,117,52.82,-14.51,5.05],["P16",255,190,70,81.03,12.48,66.62],["P17",255,163,36,74.56,25.44,72.46],["P18",254,184,159,80.66,22.23,22.73],["P19",255,224,232,91.86,11.95,0.03],["P2",189,169,171,70.96,7.57,1.61],["P20",254,190,207,83.13,25.43,0.51],["P21",236,190,192,81.0,16.75,5.25],["P22",228,168,158,74.17,20.72,13.85],["P23",165,98,105,49.2,27.98,7.74],["P3",174,221,169,83.74,-25.04,20.67],["P4",253,164,158,76.01,32.21,16.83],["P5",236,141,61,67.44,29.91,56.01],["P6",96,207,168,76.03,-41.05,9.84],["P7",235,146,113,69.05,30.25,31.59],["P8",240,217,88,86.43,-6.7,64.4],["P9",217,217,217,86.7,-0.0,0.0],["Q1",242,165,232,77.05,38.61,-22.18],["Q2",115,178,158,67.99,-24.78,3.83],["Q3",255,255,0,97.14,-21.55,94.48],["Q4",255,235,250,94.98,9.32,-4.78],["Q5",79,94,91,38.59,-6.44,-0.22],["R1",213,14,33,45.05,69.07,46.33],["R10",255,219,77,88.19,-2.09,71.05],["R11",255,235,250,94.98,9.32,-4.78],["R12",216,213,206,85.32,-0.21,3.82],["R13",85,81,76,34.68,0.62,3.52],["R14",158,228,223,86.05,-22.8,-4.55],["R15",119,206,233,78.43,-19.12,-21.45],["R16",61,207,202,75.99,-38.51,-8.62],["R17",74,134,122,51.74,-22.6,0.38],["R18",127,205,157,76.44,-34.46,16.47],["R19",205,229,93,86.9,-26.45,62.01],["R2",249,46,131,55.83,77.62,3.49],["R20",232,199,180,82.54,8.75,13.83],["R21",173,111,60,52.49,19.65,37.98],["R22",108,55,47,29.73,22.6,15.58],["R23",254,184,114,79.94,17.89,45.24],["R24",242,193,192,82.28,17.33,7.18],["R25",201,103,93,54.98,37.91,23.53],["R26",210,147,190,68.23,30.36,-12.74],["R27",234,140,177,69.06,40.32,-3.96],["R28",156,135,214,61.0,24.79,-37.72],["R3",253,130,37,67.27,41.54,66.14],["R4",248,236,49,91.76,-14.55,83.12],["R5",52,199,91,71.1,-60.6,42.86],["R6",37,184,145,67.06,-46.4,9.34],["R7",23,119,157,46.72,-12.52,-27.88],["R8",27,96,195,42.06,16.81,-57.5],["R9",154,86,180,48.03,43.88,-38.69],["T1",226,223,215,88.85,-0.38,4.27],["Y1",253,111,180,66.18,61.01,-9.65],["Y2",254,180,129,79.22,21.25,36.65],["Y3",215,250,160,94.04,-25.89,39.52],["Y4",139,219,250,83.47,-16.61,-22.77],["Y5",233,135,234,69.89,51.72,-34.36],["ZG1",218,171,179,74.37,18.38,2.5],["ZG2",214,170,135,72.76,11.35,24.18],["ZG3",193,189,141,75.86,-6.25,24.84],["ZG4",150,134,159,58.07,10.86,-11.07],["ZG5",132,144,166,59.53,0.55,-13.03],["ZG6",148,191,226,75.48,-5.87,-22.03],["ZG7",226,169,210,75.58,27.38,-12.6],["ZG8",171,145,192,63.93,18.68,-20.75]];
  var PAL_N = PAL.length;
  var BLACK = PAL.findIndex(function (c) { return c[0] === 'H7'; });
  var CODE_IDX = {};
  PAL.forEach(function (c, i) { CODE_IDX[c[0]] = i; });
  var palL = new Float64Array(PAL_N), palA = new Float64Array(PAL_N),
      palB = new Float64Array(PAL_N), palC = new Float64Array(PAL_N);
  for (var p = 0; p < PAL_N; p++) {
    palL[p] = PAL[p][4]; palA[p] = PAL[p][5]; palB[p] = PAL[p][6];
    palC[p] = Math.sqrt(PAL[p][5] * PAL[p][5] + PAL[p][6] * PAL[p][6]);
  }
  var POW25_7 = Math.pow(25, 7), DEG = Math.PI / 180;
  function pow7(x) { var x2 = x * x; return x2 * x2 * x2 * x; }
  function ciede2000Pal(L1, a1, b1, C1, p) {
    var L2 = palL[p], a2 = palA[p], b2 = palB[p], C2 = palC[p];
    var Cbar = (C1 + C2) / 2, Cbar7 = pow7(Cbar);
    var G = 0.5 * (1 - Math.sqrt(Cbar7 / (Cbar7 + POW25_7)));
    var a1p = a1 * (1 + G), a2p = a2 * (1 + G);
    var C1p = Math.sqrt(a1p * a1p + b1 * b1), C2p = Math.sqrt(a2p * a2p + b2 * b2);
    var h1p = C1p === 0 ? 0 : (Math.atan2(b1, a1p) / DEG + 360) % 360;
    var h2p = C2p === 0 ? 0 : (Math.atan2(b2, a2p) / DEG + 360) % 360;
    var dLp = L2 - L1, dCp = C2p - C1p, dhp = 0;
    if (C1p * C2p !== 0) {
      dhp = h2p - h1p;
      if (dhp > 180) dhp -= 360; else if (dhp < -180) dhp += 360;
    }
    var dHp = 2 * Math.sqrt(C1p * C2p) * Math.sin((dhp / 2) * DEG);
    var Lbarp = (L1 + L2) / 2, Cbarp = (C1p + C2p) / 2, hbarp;
    if (C1p * C2p === 0) hbarp = h1p + h2p;
    else if (Math.abs(h1p - h2p) <= 180) hbarp = (h1p + h2p) / 2;
    else hbarp = (h1p + h2p + (h1p + h2p < 360 ? 360 : -360)) / 2;
    var T = 1 - 0.17 * Math.cos((hbarp - 30) * DEG) + 0.24 * Math.cos(2 * hbarp * DEG)
      + 0.32 * Math.cos((3 * hbarp + 6) * DEG) - 0.2 * Math.cos((4 * hbarp - 63) * DEG);
    var dTheta = 30 * Math.exp(-Math.pow((hbarp - 275) / 25, 2));
    var Cbarp7 = pow7(Cbarp);
    var Rc = 2 * Math.sqrt(Cbarp7 / (Cbarp7 + POW25_7));
    var Sl = 1 + (0.015 * Math.pow(Lbarp - 50, 2)) / Math.sqrt(20 + Math.pow(Lbarp - 50, 2));
    var Sc = 1 + 0.045 * Cbarp, Sh = 1 + 0.015 * Cbarp * T;
    var Rt = -Math.sin(2 * dTheta * DEG) * Rc;
    var tL = dLp / Sl, tC = dCp / Sc, tH = dHp / Sh;
    return Math.sqrt(tL * tL + tC * tC + tH * tH + Rt * tC * tH);
  }

  function removeIsolated(mask, grid) {
    var out = new Uint8Array(mask);
    for (var iter = 0; iter < 16; iter++) {
      var kill = [];
      for (var y = 0; y < grid; y++) for (var x = 0; x < grid; x++) {
        var i = y * grid + x;
        if (!out[i]) continue;
        var nb = (x > 0 ? out[i - 1] : 0) + (x < grid - 1 ? out[i + 1] : 0)
               + (y > 0 ? out[i - grid] : 0) + (y < grid - 1 ? out[i + grid] : 0);
        if (nb === 0) kill.push(i);
      }
      if (!kill.length) break;
      kill.forEach(function (i) { out[i] = 0; });
    }
    return out;
  }
  function fillHoles(mask, grid) {
    var cells = grid * grid, outside = new Uint8Array(cells), stack = [];
    for (var x = 0; x < grid; x++) stack.push(x, (grid - 1) * grid + x);
    for (var y = 0; y < grid; y++) stack.push(y * grid, y * grid + grid - 1);
    while (stack.length) {
      var i = stack.pop();
      if (outside[i] || mask[i]) continue;
      outside[i] = 1;
      var ix = i % grid, iy = (i / grid) | 0;
      if (ix > 0) stack.push(i - 1);
      if (ix < grid - 1) stack.push(i + 1);
      if (iy > 0) stack.push(i - grid);
      if (iy < grid - 1) stack.push(i + grid);
    }
    var out = new Uint8Array(mask), seen = new Uint8Array(cells), cap = 0.15 * cells;
    for (var s0 = 0; s0 < cells; s0++) {
      if (mask[s0] || outside[s0] || seen[s0]) continue;
      var comp = [], st = [s0]; seen[s0] = 1;
      while (st.length) {
        var j = st.pop(); comp.push(j);
        var jx = j % grid, jy = (j / grid) | 0;
        var nbs = [jx > 0 ? j - 1 : -1, jx < grid - 1 ? j + 1 : -1,
                   jy > 0 ? j - grid : -1, jy < grid - 1 ? j + grid : -1];
        nbs.forEach(function (k) {
          if (k >= 0 && !mask[k] && !outside[k] && !seen[k]) { seen[k] = 1; st.push(k); }
        });
      }
      if (comp.length <= cap) comp.forEach(function (k) { out[k] = 1; });
    }
    return out;
  }
  function tidyMask(mask, grid, fill, iso) {
    var m = iso === false ? new Uint8Array(mask) : removeIsolated(mask, grid);
    if (fill !== false) m = fillHoles(m, grid);
    return m;
  }
  function componentSizes(mask, grid) {
    var seen = new Uint8Array(mask.length), sizes = [];
    for (var s0 = 0; s0 < mask.length; s0++) {
      if (!mask[s0] || seen[s0]) continue;
      var size = 0, stack = [s0]; seen[s0] = 1;
      while (stack.length) {
        var i = stack.pop(); size++;
        var x = i % grid, y = (i / grid) | 0;
        var nbs = [x > 0 ? i - 1 : -1, x < grid - 1 ? i + 1 : -1,
                   y > 0 ? i - grid : -1, y < grid - 1 ? i + grid : -1];
        nbs.forEach(function (j) {
          if (j >= 0 && mask[j] && !seen[j]) { seen[j] = 1; stack.push(j); }
        });
      }
      sizes.push(size);
    }
    return sizes.sort(function (a, b) { return b - a; });
  }
  function chooseFg(modelMask, segMask, grid) {
    var total = grid * grid, nM = 0, nS = 0, inter = 0;
    for (var i = 0; i < total; i++) {
      var a = modelMask[i] ? 1 : 0, b = segMask[i] ? 1 : 0;
      nM += a; nS += b; inter += a & b;
    }
    var union = nM + nS - inter, covM = nM / total, covS = nS / total;
    var iou = union > 0 ? inter / union : 0;
    var sizes = componentSizes(segMask, grid);
    var largest = nS > 0 ? (sizes[0] || 0) / nS : 0;
    var pct = function (v) { return (v * 100).toFixed(1) + '%'; };
    if (covS < 0.05) return { useSeg: false, reason: '分割只抠到 ' + pct(covS) + ' 太小，回退模型FG' };
    if (covS > 0.95) return { useSeg: false, reason: '分割覆盖 ' + pct(covS) + ' 几乎满格，用模型FG' };
    if (largest < 0.4) return { useSeg: false, reason: '分割碎片化（' + sizes.length + ' 个连通域），回退模型FG' };
    if (iou >= 0.65 && Math.abs(covM - covS) <= 0.15)
      return { useSeg: false, reason: '两掩码接近（IoU ' + iou.toFixed(2) + '），模型FG保完整' };
    if (covM >= 0.9 && covS >= 0.75)
      return { useSeg: false, reason: '主体占满画面（模型 ' + pct(covM) + '），模型FG保完整' };
    if (iou < 0.2) return { useSeg: false, reason: '分割与模型FG重叠太低（IoU ' + iou.toFixed(2) + '），回退模型FG' };
    if (covM >= 0.85)
      return { useSeg: true, reason: '模型FG几乎满格（' + pct(covM) + '）没去背景，分割主体合理（' + pct(covS) + '），用分割FG' };
    return { useSeg: true, reason: '分割给出清晰主体（覆盖 ' + pct(covS) + '，IoU ' + iou.toFixed(2) + '），用分割FG' };
  }
  function segMaskFromProb(prob, side, grid) {
    var mask = new Uint8Array(grid * grid);
    for (var gy = 0; gy < grid; gy++) for (var gx = 0; gx < grid; gx++) {
      var x0 = gx * side / grid, x1 = (gx + 1) * side / grid;
      var y0 = gy * side / grid, y1 = (gy + 1) * side / grid;
      var sum = 0, w = 0;
      for (var y = Math.floor(y0); y < Math.ceil(y1); y++) {
        var wy = Math.min(y + 1, y1) - Math.max(y, y0);
        if (wy <= 0) continue;
        for (var x = Math.floor(x0); x < Math.ceil(x1); x++) {
          var wx = Math.min(x + 1, x1) - Math.max(x, x0);
          if (wx <= 0) continue;
          sum += prob[y * side + x] * wx * wy; w += wx * wy;
        }
      }
      mask[gy * grid + gx] = (w > 0 && sum / w > 0.5) ? 1 : 0;
    }
    return mask;
  }

  /* 距离矩阵缓存：key=推理缓存键。只算用到的格子并留存，
     改 FG/填内孔/去孤立重选豆时，已算格子直接查表，不再跑 CIEDE2000。
     78 格全量约 7MB，最多留 2 份。Worker 与主线程各一份。 */
  var distCache = new Map();
  function distEntry(distKey, CELLS, A) {
    if (distKey && distCache.has(distKey)) {
      var hit = distCache.get(distKey);
      distCache.delete(distKey); distCache.set(distKey, hit);
      if (hit.CELLS === CELLS && hit.A === A) return hit;
    }
    var entry = { CELLS: CELLS, A: A, dist: new Float32Array(CELLS * A).fill(NaN), done: new Uint8Array(CELLS) };
    if (distKey) {
      distCache.set(distKey, entry);
      while (distCache.size > 2) distCache.delete(distCache.keys().next().value);
    }
    return entry;
  }

  /* lab: Float32Array [3,G,G]；mask: Uint8Array 主体（已清理）或 null=满格
     availIdx: 可用色在 PAL 中的下标数组（档位∩非缺色）；budget: 限色，0=不限
     distKey: 距离矩阵缓存键（推理键），可空
     返回 { idx: PAL 下标（-1=空格）, delta: 每格 CIEDE2000（对模型 Lab） } */
  function selectBeads(lab, mask, budget, grid, availIdx, distKey) {
    var CELLS = grid * grid, cells = [];
    for (var i = 0; i < CELLS; i++) if (!mask || mask[i]) cells.push(i);
    var n = cells.length, A = availIdx.length;
    var entry = distEntry(distKey, CELLS, A);
    var dist = entry.dist;
    var assign = new Int16Array(n).fill(-1);   // availIdx 内的位置
    var usedOrder = [], seen = new Uint8Array(A);
    /* 两段选豆：先用廉价的 Lab 欧氏距离筛 Top-K，再只对 Top-K 算 CIEDE2000。
       全量 CIEDE2000 是 52 格×291 色≈79 万次三角函数；Top-48 后大幅减少，
       平滑图像 Lab 实测与全量选豆仅 0.02% 格子差一色（均为 ΔE 近平局的邻近色）。
       dist 矩阵未算处留 NaN，限色贪心需要时再按需补算（见下方 fillUsedDist）。 */
    var TOPK = Math.min(48, A);
    var topIdx = new Int16Array(TOPK), topScore = new Float64Array(TOPK);
    for (var c = 0; c < n; c++) {
      var idx0 = cells[c], base = idx0 * A, best = -1, bestD = Infinity;
      if (entry.done[idx0]) {
        for (var q0 = 0; q0 < A; q0++) {
          var d0 = dist[base + q0];
          if (d0 === d0 && d0 < bestD) { bestD = d0; best = q0; }
        }
      } else {
        var L = lab[idx0], a = lab[CELLS + idx0], b = lab[2 * CELLS + idx0];
        var C = Math.sqrt(a * a + b * b);
        var tn = 0;
        for (var q = 0; q < A; q++) {
          var pi = availIdx[q];
          var dL = L - palL[pi], da = a - palA[pi], db = b - palB[pi];
          var score = dL * dL + da * da + db * db;
          if (tn < TOPK) {
            var pos = tn++;
            while (pos > 0 && topScore[pos - 1] > score) {
              topScore[pos] = topScore[pos - 1]; topIdx[pos] = topIdx[pos - 1]; pos--;
            }
            topScore[pos] = score; topIdx[pos] = q;
          } else if (score < topScore[TOPK - 1]) {
            var pos2 = TOPK - 1;
            while (pos2 > 0 && topScore[pos2 - 1] > score) {
              topScore[pos2] = topScore[pos2 - 1]; topIdx[pos2] = topIdx[pos2 - 1]; pos2--;
            }
            topScore[pos2] = score; topIdx[pos2] = q;
          }
        }
        for (var t = 0; t < tn; t++) {
          var qt = topIdx[t];
          var d = ciede2000Pal(L, a, b, C, availIdx[qt]);
          dist[base + qt] = d;
          if (d < bestD) { bestD = d; best = qt; }
        }
        entry.done[idx0] = 1;
      }
      assign[c] = best;
      if (best >= 0 && !seen[best]) { seen[best] = 1; usedOrder.push(best); }
    }
    var target = budget > 0 ? Math.max(1, Math.min(Math.floor(budget), A)) : A;
    if (usedOrder.length > target && n > 0) {
      /* 贪心合并要每格到所有已用色的精确距离：Top-K 之外留 NaN 的按需补算，
         只补已用色（通常 ≤60 色），仍远少于全量 291 色。 */
      for (var cf = 0; cf < n; cf++) {
        var cellF = cells[cf], baseF = cellF * A;
        var LF = lab[cellF], aF = lab[CELLS + cellF], bF = lab[2 * CELLS + cellF];
        var CF = Math.sqrt(aF * aF + bF * bF);
        for (var uf = 0; uf < usedOrder.length; uf++) {
          var colF = usedOrder[uf];
          if (dist[baseF + colF] !== dist[baseF + colF])
            dist[baseF + colF] = ciede2000Pal(LF, aF, bF, CF, availIdx[colF]);
        }
      }
      var secondColor = new Int16Array(n).fill(-1);
      var secondDist = new Float64Array(n).fill(Infinity);
      var recomputeSecond = function (c) {
        var base = cells[c] * A, own = assign[c], best = -1, bestD = Infinity;
        usedOrder.forEach(function (other) {
          if (other === own) return;
          var d = dist[base + other];
          if (d < bestD) { bestD = d; best = other; }
        });
        secondColor[c] = best; secondDist[c] = bestD;
      };
      for (var c2 = 0; c2 < n; c2++) recomputeSecond(c2);
      var costs = new Float64Array(A);
      while (usedOrder.length > target) {
        costs.fill(0);
        for (var c3 = 0; c3 < n; c3++) {
          var own = assign[c3];
          if (own >= 0) costs[own] += secondDist[c3] - dist[cells[c3] * A + own];
        }
        var removeColor = -1, removeCost = Infinity;
        usedOrder.forEach(function (color) {
          if (costs[color] < removeCost) { removeCost = costs[color]; removeColor = color; }
        });
        if (removeColor < 0) break;
        usedOrder.splice(usedOrder.indexOf(removeColor), 1);
        for (var c4 = 0; c4 < n; c4++) {
          if (assign[c4] === removeColor) { assign[c4] = secondColor[c4]; recomputeSecond(c4); }
          else if (secondColor[c4] === removeColor) recomputeSecond(c4);
        }
      }
    }
    var idx = new Int16Array(CELLS).fill(-1);
    var delta = new Float32Array(CELLS);
    for (var c5 = 0; c5 < n; c5++) {
      if (assign[c5] < 0) continue;
      idx[cells[c5]] = availIdx[assign[c5]];
      delta[cells[c5]] = dist[cells[c5] * A + assign[c5]];
    }
    return { idx: idx, delta: delta };
  }

  /* 选豆走 Worker（assets/compute-worker.js，内含本文件与距离缓存），失败回退主线程 */
  var selWorker = null, selWorkerFailed = false, selSeq = 0, selPending = new Map();
  function selectAsync(lab, mask, budget, grid, availIdx, distKey) {
    if (selWorkerFailed || typeof Worker === 'undefined' || typeof document === 'undefined')
      return Promise.resolve(selectBeads(lab, mask, budget, grid, availIdx, distKey));
    try {
      if (!selWorker) {
        selWorker = new Worker('assets/compute-worker.js?v=20261215-3');
        selWorker.onmessage = function (e) {
          var m = e.data || {}, pend = selPending.get(m.id);
          if (!pend) return;
          selPending.delete(m.id);
          if (m.ok) pend.resolve({ idx: m.idx, delta: m.delta });
          else pend.reject(new Error(m.error || '选豆 worker 失败'));
        };
        selWorker.onerror = function () {
          selWorkerFailed = true;
          selPending.forEach(function (pend) { pend.reject(new Error('选豆 worker 加载失败')); });
          selPending.clear();
          try { selWorker.terminate(); } catch (e) { /* ignore */ }
          selWorker = null;
        };
      }
    } catch (e) {
      selWorkerFailed = true;
      return Promise.resolve(selectBeads(lab, mask, budget, grid, availIdx, distKey));
    }
    var id = ++selSeq;
    return new Promise(function (resolve, reject) {
      selPending.set(id, { resolve: resolve, reject: reject });
      selWorker.postMessage({
        id: id, type: 'ai-select', lab: lab, mask: mask,
        budget: budget, grid: grid, availIdx: availIdx, distKey: distKey,
      });
    }).catch(function () {
      return selectBeads(lab, mask, budget, grid, availIdx, distKey);
    });
  }

  function applyBorder(idx, mask, grid, borderIdx) {
    var out = new Int16Array(idx);
    if (borderIdx == null || borderIdx < 0) return out;
    for (var y = 0; y < grid; y++) for (var x = 0; x < grid; x++) {
      var i = y * grid + x;
      if (out[i] !== -1) continue;
      var near = false;
      for (var dy = -1; dy <= 1 && !near; dy++) for (var dx = -1; dx <= 1; dx++) {
        var nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= grid || ny >= grid) continue;
        if (mask[ny * grid + nx]) { near = true; break; }
      }
      if (near) out[i] = borderIdx;
    }
    return out;
  }

  /* 边框色可能让总色数超出 budget（选豆已用满 budget 时再加 H7 = budget+1）。
     超出时把用量最少的非边框色并入最接近的保留色，保证实际色数 <= budget。
     返回新 idx/delta，不改选豆缓存。 */
  function enforceColorCap(idx, delta, lab, budget, keepIdx) {
    if (!budget || budget <= 0) return { idx: idx, delta: delta };
    var counts = {};
    for (var i = 0; i < idx.length; i++)
      if (idx[i] >= 0) counts[idx[i]] = (counts[idx[i]] || 0) + 1;
    var colors = Object.keys(counts).map(Number);
    if (colors.length <= budget) return { idx: idx, delta: delta };
    var out = Int16Array.from(idx), dOut = Float32Array.from(delta);
    var CELLS = idx.length;
    while (colors.length > budget) {
      var victim = -1, vc = Infinity;
      colors.forEach(function (c) {
        if (c !== keepIdx && counts[c] < vc) { vc = counts[c]; victim = c; }
      });
      if (victim < 0) break;
      var target = -1, td = Infinity;
      colors.forEach(function (c) {
        if (c === victim) return;
        var dL = palL[victim] - palL[c], da = palA[victim] - palA[c], db = palB[victim] - palB[c];
        var d = dL * dL + da * da + db * db;
        if (d < td) { td = d; target = c; }
      });
      if (target < 0) break;
      for (var j = 0; j < CELLS; j++) {
        if (out[j] !== victim) continue;
        out[j] = target;
        if (lab && isFinite(dOut[j])) {
          var L = lab[j], a = lab[CELLS + j], b = lab[2 * CELLS + j];
          dOut[j] = ciede2000Pal(L, a, b, Math.sqrt(a * a + b * b), target);
        }
      }
      counts[target] += counts[victim];
      delete counts[victim];
      colors.splice(colors.indexOf(victim), 1);
    }
    return { idx: out, delta: dOut };
  }

  /* 边框自动路由：看主体最外圈豆子的明度分布 */
  function routeBorder(idx, mask, grid) {
    var Ls = [], dark = 0;
    for (var y = 0; y < grid; y++) for (var x = 0; x < grid; x++) {
      var i = y * grid + x;
      if (!mask[i] || idx[i] < 0) continue;
      var edge = x === 0 || y === 0 || x === grid - 1 || y === grid - 1
        || !mask[i - 1] || !mask[i + 1] || !mask[i - grid] || !mask[i + grid];
      if (!edge) continue;
      var L = palL[idx[i]];
      Ls.push(L);
      if (L < 38) dark++;
    }
    if (!Ls.length) return { border: false, reason: '无主体边缘，不加边框', darkRatio: 0, meanL: 0, stdL: 0 };
    var mean = Ls.reduce(function (s, v) { return s + v; }, 0) / Ls.length;
    var std = Math.sqrt(Ls.reduce(function (s, v) { return s + (v - mean) * (v - mean); }, 0) / Ls.length);
    var darkRatio = dark / Ls.length;
    var stats = '边缘深色占比 ' + Math.round(darkRatio * 100) + '% · 边缘平均明度 L=' + mean.toFixed(0)
      + ' · 明度波动 σ=' + std.toFixed(0);
    if (darkRatio >= 0.4)
      return { border: false, reason: '已有深色描边，再加黑边会糊成一团 → 无边框（' + stats + '）', darkRatio: darkRatio, meanL: mean, stdL: std };
    if (mean >= 70)
      return { border: true, reason: '主体边缘偏浅，放在白板上会发飘 → 加黑边框收边（' + stats + '）', darkRatio: darkRatio, meanL: mean, stdL: std };
    if (std <= 15)
      return { border: true, reason: '边缘色块平整（卡通/贴纸感），黑边框更出轮廓 → 有边框（' + stats + '）', darkRatio: darkRatio, meanL: mean, stdL: std };
    return { border: false, reason: '边缘过渡复杂（照片感），黑边框会显得生硬 → 无边框（' + stats + '）', darkRatio: darkRatio, meanL: mean, stdL: std };
  }

  /* 懒加载 + 双引擎（首屏与传统模式不下载任何 AI 资源）：
     WebGPU 可用（支持 shader-f16 且非软件回退适配器）→ ort.webgpu 包 + fp16 权重
       （7.7MB；量化评估：lab ΔE 均值 0.027、FG 一致率 100%，int8 则 ΔE 0.91 且无加速，已否决）；
     否则 → ort wasm 包 + fp32 权重 + WASM 多线程（跨源隔离时，见 probePthread）。
     WebGPU 会话创建/预热/首次推理任一失败，自动回退 WASM+fp32，绝不卡死；
     URL 加 ?ep=wasm 可强制 WASM、?ep=webgpu 可强制 WebGPU（排查驱动问题）。
     引擎与权重走 Cache Storage 持久缓存（版本键），重复访问零下载；
     Cache 不可用（沙盒/隐私模式）时退回普通 fetch + HTTP 缓存。
     切到 AI 模式、悬停 AI 按钮、或上传图片后空闲时预加载（app.js 触发）；
     u2netp 分割只在用到分割 FG 时下载（WebGPU 路径用 fp16 版 2.2MB）。 */
  var ASSET_V = '20261215-3';   // 与 index.html / app.js 脚本 ?v= 同步递增，防模型与代码串版
  var INPUT = 384;              // v3.3.0-face 输入边长（旧 v3.1 为 192）
  var MODEL_VERSION = 'v3.3.0-face';
  var STACKS = {
    webgpu: { ort: 'ort.webgpu.min.js', mjs: 'ort-wasm-simd-threaded.asyncify.mjs',
      wasm: 'ort-wasm-simd-threaded.asyncify.wasm', wasmBytes: 25499390,
      model: 'beadformer_v3_fp16.onnx', modelBytes: 7708867, fp16: true },
    wasm: { ort: 'ort.min.js', mjs: 'ort-wasm-simd-threaded.js',
      wasm: 'ort-wasm-simd-threaded.wasm', wasmBytes: 11905541,
      model: 'beadformer_v3.onnx', modelBytes: 15058483, fp16: false }
  };
  var SEG_FILES = {
    webgpu: { file: 'u2netp_fp16.onnx', bytes: 2323823, fp16: true },
    wasm: { file: 'u2netp.onnx', bytes: 4574861, fp16: false }
  };
  var v3Session = null, v3Loading = null;
  var segSession = null, segLoading = null, segFailedAt = 0, segFp16 = false;
  var ortLoading = null, ortKind = null, gpuFailed = false;
  var engine = { kind: null, label: '', threads: 1, fp16: false };
  var loadListeners = [];
  function emitStatus(text, frac) {
    loadListeners.slice().forEach(function (fn) { try { fn(text, frac); } catch (e) { /* ignore */ } });
  }
  function withListener(onStatus, promise) {
    if (!onStatus) return promise;
    loadListeners.push(onStatus);
    var off = function () {
      var i = loadListeners.indexOf(onStatus);
      if (i >= 0) loadListeners.splice(i, 1);
    };
    promise.then(off, off);
    return promise;
  }
  function mb(l, t) { return (l / 1048576).toFixed(1) + (t ? ' / ' + (t / 1048576).toFixed(1) : '') + ' MB'; }

  function fetchBuf(url, fallbackTotal, onProg) {
    return fetch(url).then(function (r) {
      if (!r.ok) throw new Error(url + ' 下载失败 HTTP ' + r.status);
      var total = +r.headers.get('content-length') || fallbackTotal || 0, loaded = 0, chunks = [];
      if (!r.body || !r.body.getReader) {
        return r.arrayBuffer().then(function (buf) {
          if (onProg) onProg(buf.byteLength, total || buf.byteLength);
          return buf;
        });
      }
      var reader = r.body.getReader();
      function pump() {
        return reader.read().then(function (res) {
          if (res.done) {
            var buf = new Uint8Array(loaded), off = 0;
            chunks.forEach(function (ch) { buf.set(ch, off); off += ch.length; });
            return buf.buffer;
          }
          chunks.push(res.value); loaded += res.value.length;
          if (onProg) onProg(loaded, total);
          return pump();
        });
      }
      return pump();
    });
  }

  /* Cache Storage 持久缓存：权重/wasm 按版本键存，重复访问直接读本地，零下载。
     只缓存静态资产，不存用户图片/图纸。任何一步失败都静默退回网络 fetch。 */
  var assetCacheP = null;
  function assetCache() {
    if (typeof caches === 'undefined' || typeof document === 'undefined')
      return Promise.resolve(null);
    if (!assetCacheP) {
      assetCacheP = caches.open('pindou-ai-' + ASSET_V).then(function (cache) {
        caches.keys().then(function (keys) {
          keys.forEach(function (k) {
            if (k.indexOf('pindou-ai-') === 0 && k !== 'pindou-ai-' + ASSET_V) caches.delete(k);
          });
        }).catch(function () { /* ignore */ });
        return cache;
      }).catch(function () { return null; });
    }
    return assetCacheP;
  }
  function fetchCached(url, fallbackTotal, onProg) {
    var abs = new URL(url, document.baseURI).href;
    return assetCache().then(function (cache) {
      if (!cache) return fetchBuf(url, fallbackTotal, onProg);
      return cache.match(abs).then(function (hit) {
        if (hit) return hit.arrayBuffer().then(function (buf) {
          if (onProg) onProg(buf.byteLength, fallbackTotal || buf.byteLength);
          return buf;
        });
        return fetchBuf(url, fallbackTotal, onProg).then(function (buf) {
          cache.put(abs, new Response(buf.slice(0))).catch(function () { /* 配额不足等，忽略 */ });
          return buf;
        });
      }).catch(function () { return fetchBuf(url, fallbackTotal, onProg); });
    });
  }

  function loadOrt(kind) {
    if (typeof ort !== 'undefined') return Promise.resolve();
    if (ortLoading) return ortLoading;
    if (typeof document === 'undefined')
      return Promise.reject(new Error('onnxruntime-web 未加载'));
    ortLoading = new Promise(function (resolve, reject) {
      var sc = document.createElement('script');
      sc.src = 'assets/' + STACKS[kind].ort + '?v=' + ASSET_V;
      sc.onload = function () {
        if (typeof ort !== 'undefined') { ortKind = kind; resolve(); }
        else { ortLoading = null; reject(new Error('onnxruntime-web 加载后不可用')); }
      };
      sc.onerror = function () {
        ortLoading = null;
        reject(new Error('assets/' + STACKS[kind].ort + ' 下载失败，传统模式仍可用'));
      };
      document.head.appendChild(sc);
    });
    return ortLoading;
  }

  /* 多线程预检：COOP/COEP 只加在 HTML、没覆盖 /assets/* 时，em-pthread worker
     脚本会被 COEP 拦（ERR_BLOCKED_BY_RESPONSE），emscripten 永远等 worker 就绪，
     InferenceSession.create 不报错也不返回（v7 卡死即此）。先探针式 spawn 一个
     同 URL 的 module worker：被拦立刻触发 error 事件 -> 退单线程，绝不卡死；
     1.5 秒无 error 视为可加载（探针同时把 mjs 暖进缓存）。与权重下载并行跑。 */
  function probePthread(mjsUrl) {
    return new Promise(function (resolve) {
      var done = false, w;
      try { w = new Worker(mjsUrl, { type: 'module', name: 'em-pthread' }); }
      catch (e) { resolve(false); return; }
      var finish = function (ok) {
        if (done) return;
        done = true;
        try { w.terminate(); } catch (e) { /* ignore */ }
        resolve(ok);
      };
      w.onerror = function () { finish(false); };
      w.onmessageerror = function () { finish(false); };
      setTimeout(function () { finish(true); }, 1500);
    });
  }

  /* WebGPU 探测：要真 GPU（软件回退适配器跑推理比 WASM 多线程还慢）且支持
     shader-f16（fp16 权重必需）。探测超时/异常一律走 WASM，不阻塞。 */
  function detectWebGPU() {
    if (gpuFailed) return Promise.resolve(false);
    try {
      var ep = typeof location !== 'undefined'
        ? new URLSearchParams(location.search).get('ep') : null;
      if (ep === 'wasm') return Promise.resolve(false);
      if (ep === 'webgpu' && typeof navigator !== 'undefined' && navigator.gpu)
        return Promise.resolve(true);   // 强制 WebGPU（排查/基准；失败仍自动回退）
    } catch (e) { /* ignore */ }
    if (typeof navigator === 'undefined' || !navigator.gpu || !navigator.gpu.requestAdapter)
      return Promise.resolve(false);
    var timeout = new Promise(function (resolve) { setTimeout(function () { resolve(null); }, 2500); });
    return Promise.race([
      navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }).catch(function () { return null; }),
      timeout
    ]).then(function (adapter) {
      if (!adapter) return false;
      if (adapter.info && adapter.info.isFallbackAdapter) return false;
      if (adapter.features && !adapter.features.has('shader-f16')) return false;
      return true;
    }).catch(function () { return false; });
  }

  /* fp16 转换：新 Chrome 有原生 Float16Array；旧浏览器手动位转换（44 万像素约几 ms） */
  var HAS_F16 = typeof Float16Array !== 'undefined';
  function f32ToF16Bits(v) {
    if (v !== v) return 0x7e00;
    if (v === Infinity) return 0x7c00;
    if (v === -Infinity) return 0xfc00;
    var buf = new Float32Array(1), u32 = new Uint32Array(buf.buffer);
    buf[0] = v;
    var x = u32[0], sign = (x >> 16) & 0x8000;
    var exp = ((x >> 23) & 0xff) - 112, frac = x & 0x7fffff;
    if (exp >= 31) return sign | 0x7c00;
    if (exp <= 0) {
      if (exp < -10) return sign;
      frac |= 0x800000;
      var shift = 14 - exp, half = 1 << (shift - 1);
      var rounded = (frac + half + ((frac >> shift) & 1)) >> shift;
      return sign | rounded;
    }
    return sign | (exp << 10) | ((frac + 0x1000 + ((frac >> 13) & 1)) >> 13);
  }
  function toF16Data(f32) {
    if (HAS_F16) { var h = new Float16Array(f32); return new Uint16Array(h.buffer); }
    var out = new Uint16Array(f32.length);
    for (var i = 0; i < f32.length; i++) out[i] = f32ToF16Bits(f32[i]);
    return out;
  }
  function fromF16Data(data) {
    if (data instanceof Float32Array) return Float32Array.from(data);
    if (HAS_F16 && data instanceof Float16Array) return Float32Array.from(data);
    var out = new Float32Array(data.length);
    for (var i = 0; i < data.length; i++) {
      var h = data[i], sign = (h & 0x8000) ? -1 : 1;
      var exp = (h >> 10) & 0x1f, frac = h & 0x3ff;
      out[i] = exp === 0 ? sign * frac * 5.9604645e-8
        : exp === 31 ? (frac ? NaN : sign * Infinity)
        : sign * (1 + frac / 1024) * Math.pow(2, exp - 15);
    }
    return out;
  }

  /* 组装模型 feeds；fp16 路径输入也转 fp16（模型 IO 即 fp16），上传量减半 */
  function makeFeeds(px, grid, budget, strip, availIdx, fp16) {
    var N = INPUT * INPUT, data = new Float32Array(3 * N);
    for (var i = 0; i < N; i++) {
      data[i] = px[i * 4] / 255;
      data[N + i] = px[i * 4 + 1] / 255;
      data[2 * N + i] = px[i * 4 + 2] / 255;
    }
    var avail = new Uint8Array(PAL_N);
    availIdx.forEach(function (pi) { avail[pi] = 1; });
    var cond = new Float32Array([strip ? 0 : 1, budget]);
    var gridMap = new Float32Array(grid * grid).fill(1);
    if (fp16) {
      return {
        image: new ort.Tensor('float16', toF16Data(data), [1, 3, INPUT, INPUT]),
        avail: new ort.Tensor('bool', avail, [1, PAL_N]),
        cond: new ort.Tensor('float16', toF16Data(cond), [1, 2]),
        grid_map: new ort.Tensor('float16', toF16Data(gridMap), [1, 1, grid, grid])
      };
    }
    return {
      image: new ort.Tensor('float32', data, [1, 3, INPUT, INPUT]),
      avail: new ort.Tensor('bool', avail, [1, PAL_N]),
      cond: new ort.Tensor('float32', cond, [1, 2]),
      grid_map: new ort.Tensor('float32', gridMap, [1, 1, grid, grid])
    };
  }

  /* 建会话：stack 决定 ort 包/wasm，eps 决定执行器，model 决定 fp16/fp32 权重。
     WebGPU 失败回退时复用已下载的 webgpu 包（内含 wasm 执行器），只补下 fp32 权重。 */
  function createV3(cfg) {
    var stack = STACKS[cfg.stack];
    var got = { model: 0, wasm: 0 }, tot = { model: cfg.modelBytes, wasm: stack.wasmBytes };
    /* wasmPaths 必须绝对 URL：ort 内部用 import() 加载 mjs，
       裸相对路径会报 Failed to resolve module specifier。 */
    var assetBase = new URL('assets/', document.baseURI).href;
    var mjsUrl = assetBase + stack.mjs + '?v=' + ASSET_V;
    var wantThreads = (typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated)
      ? Math.max(1, Math.min(8, navigator.hardwareConcurrency || 1)) : 1;
    var probeP = wantThreads > 1 ? probePthread(mjsUrl) : Promise.resolve(false);
    var report = function () {
      var l = got.model + got.wasm, t = tot.model + tot.wasm;
      emitStatus('下载' + cfg.dlLabel + ' ' + mb(l, t) + '（并行下载，之后走本地缓存）…', t ? l / t : null);
    };
    report();
    return Promise.all([
      loadOrt(cfg.stack),
      fetchCached('assets/' + cfg.modelFile + '?v=' + ASSET_V, cfg.modelBytes,
        function (l, t) { got.model = l; if (t) tot.model = t; report(); }),
      fetchCached('assets/' + stack.wasm + '?v=' + ASSET_V, stack.wasmBytes,
        function (l, t) { got.wasm = l; if (t) tot.wasm = t; report(); }),
      probeP,
    ]).then(function (parts) {
      var threads = parts[3] ? wantThreads : 1;
      emitStatus('初始化推理引擎（' + cfg.initLabel(threads) + '）…', null);
      ort.env.wasm.wasmPaths = { mjs: mjsUrl, wasm: assetBase + stack.wasm + '?v=' + ASSET_V };
      ort.env.wasm.numThreads = threads;
      ort.env.wasm.wasmBinary = parts[2];
      var createP = ort.InferenceSession.create(parts[1], {
        executionProviders: cfg.eps, graphOptimizationLevel: 'all',
      });
      if (cfg.kind === 'webgpu') {
        createP = Promise.race([createP, new Promise(function (_, reject) {
          setTimeout(function () { reject(new Error('WebGPU 会话创建超时')); }, 30000);
        })]);
      }
      return createP.then(function (sess) {
        engine = { kind: cfg.kind, threads: threads, fp16: cfg.fp16,
          label: cfg.kind === 'webgpu' ? 'WebGPU · fp16'
            : 'WASM ' + (threads > 1 ? '多线程 ×' + threads : '单线程') + ' · fp32'
              + (cfg.fallback ? '（WebGPU 回退）' : '') };
        sess.__engine = engine;
        if (cfg.kind !== 'webgpu') return sess;
        /* 预热：把 shader 编译挪到预加载阶段，首次真生成不再等编译。
           只在 WebGPU 做——WASM 预热等于白跑一次完整推理。 */
        emitStatus('WebGPU 预热编译中…', null);
        var dummyPx = new Uint8ClampedArray(INPUT * INPUT * 4).fill(128);
        var allIdx = PAL.map(function (_, i) { return i; });
        return sess.run(makeFeeds(dummyPx, 52, 24, true, allIdx, true))
          .then(function () { return sess; });
      });
    });
  }

  function ensureV3(onStatus, forceWasm) {
    if (v3Session) return Promise.resolve(v3Session);
    if (!v3Loading) {
      var wasmCfg = function (fallback) {
        /* ort 已是 webgpu 包时必须继续用 asyncify wasm，只换 fp32 权重 + wasm 执行器 */
        var stack = ortKind === 'webgpu' ? 'webgpu' : 'wasm';
        return { stack: stack, eps: ['wasm'], kind: 'wasm', fp16: false, fallback: !!fallback,
          modelFile: STACKS.wasm.model, modelBytes: STACKS.wasm.modelBytes,
          dlLabel: '推理引擎 + ' + MODEL_VERSION + ' 权重',
          initLabel: function (t) { return t > 1 ? 'WASM 多线程 ×' + t : 'WASM 单线程'; } };
      };
      var start = forceWasm ? Promise.resolve(false) : detectWebGPU();
      v3Loading = start.then(function (gpu) {
        if (!gpu) return createV3(wasmCfg(false));
        return createV3({ stack: 'webgpu', eps: ['webgpu', 'wasm'], kind: 'webgpu', fp16: true,
          modelFile: STACKS.webgpu.model, modelBytes: STACKS.webgpu.modelBytes,
          dlLabel: 'WebGPU 引擎 + fp16 权重',
          initLabel: function () { return 'WebGPU'; } })
          .catch(function (e) {
            gpuFailed = true;
            emitStatus('WebGPU 不可用（' + String((e && e.message) || e).slice(0, 80)
              + '），回退 WASM 多线程…', null);
            return createV3(wasmCfg(true));
          });
      }).then(function (sess) {
        v3Session = sess;
        emitStatus('AI 权重已就绪（' + engine.label + '）', 1);
        return sess;
      }).catch(function (e) { v3Loading = null; throw e; });
    }
    return withListener(onStatus, v3Loading);
  }

  /* u2netp 用到才加载；WebGPU 路径用 fp16 版，失败先试 fp32/WASM，再不行回退模型 FG。
     失败返回 null，60 秒内不重复重试。 */
  function ensureSeg(onStatus) {
    if (segSession) return Promise.resolve(segSession);
    if (segFailedAt && Date.now() - segFailedAt < 60000) return Promise.resolve(null);
    if (!segLoading) {
      var trySeg = function (cfg, eps) {
        return fetchCached('assets/' + cfg.file + '?v=' + ASSET_V, cfg.bytes, function (l, t) {
          emitStatus('下载分割模型 u2netp ' + mb(l, t) + '…', t ? l / t : null);
        }).then(function (buf) {
          emitStatus('初始化分割模型…', null);
          return ort.InferenceSession.create(buf, {
            executionProviders: eps, graphOptimizationLevel: 'all',
          }).then(function (sess) { segFp16 = cfg.fp16; return sess; });
        });
      };
      segLoading = ensureV3(onStatus).then(function () {
        if (engine.kind === 'webgpu')
          return trySeg(SEG_FILES.webgpu, ['webgpu', 'wasm'])
            .catch(function () { return trySeg(SEG_FILES.wasm, ['wasm']); });
        return trySeg(SEG_FILES.wasm, ['wasm']);
      }).then(function (sess) {
        segSession = sess;
        return sess;
      }).catch(function () {
        segFailedAt = Date.now();
        return null;
      }).then(function (sess) { segLoading = null; return sess; });
    }
    return withListener(onStatus, segLoading);
  }

  /* 切到 AI 模式/悬停/上传后空闲时预加载引擎+权重（不含 u2netp），带进度 */
  function preload(onStatus) { return ensureV3(onStatus); }

  function drawSquare(img, crop, size) {
    var c = crop || { x: 0, y: 0, w: img.naturalWidth || img.width, h: img.naturalHeight || img.height };
    var side = Math.min(c.w, c.h);
    var sx = c.x + (c.w - side) / 2, sy = c.y + (c.h - side) / 2;
    var cv = document.createElement('canvas');
    cv.width = size; cv.height = size;
    var ctx = cv.getContext('2d', { willReadFrequently: true });
    ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, size, size);
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, sx, sy, side, side, 0, 0, size, size);
    return ctx.getImageData(0, 0, size, size).data;
  }

  /* 缓存（均为 LRU，来回切参数不重复算）：
     inferCache  图+裁剪+格数+budget+去背景+avail -> lab/模型FG（改 FG/边框/填内孔/去孤立只重选豆；
                 budget/avail/格数是模型 cond/avail/grid_map 输入，变化必须重推理，但切回旧值命中缓存）
     segCache    图+裁剪+格数 -> 分割掩码（与 budget/avail 无关，改限色不重跑 u2netp）
     selectCache 推理键+掩码来源 -> 选豆结果（只改边框时直接复用）
     resultCache 全部参数 -> 最终结果（完全相同参数瞬间返回，连模型都不用加载） */
  var inferCache = new Map(), segCache = new Map(), selectCache = new Map(), resultCache = new Map();
  function cacheGet(map, key) {
    if (!map.has(key)) return undefined;
    var v = map.get(key);
    map.delete(key); map.set(key, v);
    return v;
  }
  function cacheSet(map, key, v, cap) {
    map.set(key, v);
    while (map.size > cap) map.delete(map.keys().next().value);
  }

  function availHash(availIdx) {
    var h = 2166136261;
    for (var i = 0; i < availIdx.length; i++) { h ^= availIdx[i] + 1; h = Math.imul(h, 16777619); }
    return (h >>> 0).toString(36) + ':' + availIdx.length;
  }

  function runSeg(segSess, opts, grid) {
    if (!segSess) return Promise.resolve(null);
    if (opts.onStatus) opts.onStatus('分割前景中（u2netp）…', null);
    var spx = drawSquare(opts.img, opts.crop, 320);
    var pxMax = 1;
    for (var i2 = 0; i2 < 320 * 320; i2++)
      pxMax = Math.max(pxMax, spx[i2 * 4], spx[i2 * 4 + 1], spx[i2 * 4 + 2]);
    var mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
    var segData = new Float32Array(3 * 320 * 320);
    for (var ch = 0; ch < 3; ch++)
      for (var i3 = 0; i3 < 320 * 320; i3++)
        segData[ch * 320 * 320 + i3] = ((spx[i3 * 4 + ch] / pxMax) - mean[ch]) / std[ch];
    var inputName = segSess.inputNames[0] || 'input.1';
    var segFeeds = {};
    segFeeds[inputName] = segFp16
      ? new ort.Tensor('float16', toF16Data(segData), [1, 3, 320, 320])
      : new ort.Tensor('float32', segData, [1, 3, 320, 320]);
    return segSess.run(segFeeds).then(function (sout) {
      var raw = fromF16Data(sout[segSess.outputNames[0]].data);
      var mi = Infinity, ma = -Infinity;
      for (var i = 0; i < raw.length; i++) { if (raw[i] < mi) mi = raw[i]; if (raw[i] > ma) ma = raw[i]; }
      var prob = new Float32Array(raw.length), span = (ma - mi) || 1;
      for (var j = 0; j < raw.length; j++) prob[j] = (raw[j] - mi) / span;
      return segMaskFromProb(prob, 320, grid);
    }).catch(function () { return null; });
  }

  /* opts: {img, crop, grid, budget(0=不限), borderMode, strip, fgMode:'auto'|'model'|'seg',
            fillHoles, removeIso, availCodes:[色号], srcId, onStatus(text, frac)}
     返回 { codes:[色号|null], delta, beads, colors, fgRatio, border, borderCode,
            routeReason, fgReason, ms, cached, availCount, budget } */
  function run(opts) {
    var grid = opts.grid;
    var availIdx = (opts.availCodes && opts.availCodes.length
      ? opts.availCodes.map(function (c) { return CODE_IDX[c]; }).filter(function (i) { return i != null; })
      : PAL.map(function (_, i) { return i; }));
    if (!availIdx.length) return Promise.reject(new Error('可用色为空：档位/缺色把所有色都排除了'));
    var budget = opts.budget > 0 ? Math.min(Math.floor(opts.budget), availIdx.length) : 0;
    var cropKey = opts.crop ? [opts.crop.x, opts.crop.y, opts.crop.w, opts.crop.h].join(',') : 'full';
    var key = [opts.srcId || 0, cropKey, grid, budget, opts.strip ? 1 : 0, availHash(availIdx)].join('|');
    var segKey = [opts.srcId || 0, cropKey, grid].join('|');
    var fgMode = opts.fgMode || 'auto';
    var needSeg = !!(opts.strip && fgMode !== 'model');
    var resultKey = [key, fgMode, opts.fillHoles ? 1 : 0, opts.removeIso ? 1 : 0,
      opts.borderMode || 'auto', needSeg ? (segSession ? 'seg1' : 'seg0') : '-'].join('|');
    var t0 = performance.now();
    var hit = cacheGet(resultCache, resultKey);
    if (hit) {
      var copy = Object.assign({}, hit, { cached: true, ms: performance.now() - t0 });
      return Promise.resolve(copy);
    }

    return ensureV3(opts.onStatus).then(function (v3) {
      var infer = function (sess) {
        var cached = cacheGet(inferCache, key);
        if (cached) return Promise.resolve({ lab: cached.lab, modelMask: cached.modelMask, cached: true, inferMs: cached.inferMs || 0 });
        if (opts.onStatus) opts.onStatus(MODEL_VERSION + ' 推理中（' + engine.label + ' · ' + INPUT + ' 输入 · ' + grid + '×' + grid
          + ' 格 · avail ' + availIdx.length + ' 色 · budget ' + (budget || '不限')
          + (grid >= 78 && engine.kind !== 'webgpu' ? ' · 大格推理较慢，请稍候' : '') + '）…', null);
        var px = drawSquare(opts.img, opts.crop, INPUT);
        var feeds = makeFeeds(px, grid, budget, opts.strip, availIdx, engine.fp16);
        var inferT0 = performance.now();
        return sess.run(feeds).then(function (out) {
          var inferMs = performance.now() - inferT0;
          var lab = fromF16Data(out.lab.data), fg = fromF16Data(out.fg.data);
          var modelMask = new Uint8Array(grid * grid);
          for (var i = 0; i < grid * grid; i++) modelMask[i] = fg[i] > 0 ? 1 : 0;
          cacheSet(inferCache, key, { lab: lab, modelMask: modelMask, inferMs: inferMs }, 8);
          return { lab: lab, modelMask: modelMask, cached: false, inferMs: inferMs };
        });
      };

      /* WebGPU 首次真推理失败（驱动/算子问题）：废弃会话，回退 WASM+fp32 重试一次 */
      var inferP = infer(v3).catch(function (e) {
        if (engine.kind !== 'webgpu') throw e;
        gpuFailed = true;
        v3Session = null; v3Loading = null;
        segSession = null; segLoading = null; segFp16 = false;
        if (opts.onStatus) opts.onStatus('WebGPU 推理失败，回退 WASM 多线程重试…', null);
        return ensureV3(opts.onStatus, true).then(function (sess2) { return infer(sess2); });
      });
      return inferP.then(function (inf) {
        var lab = inf.lab, modelMask = inf.modelMask;
        var tidyTag = (opts.fillHoles ? 'F' : '-') + (opts.removeIso ? 'I' : '-');
        var finish = function (mask, maskTag, fgReason) {
          var selKey = key + '|' + maskTag;
          var selHit = cacheGet(selectCache, selKey);
          var selP = selHit ? Promise.resolve(selHit)
            : selectAsync(lab, opts.strip ? mask : null, budget, grid, availIdx, key)
                .then(function (sel) { cacheSet(selectCache, selKey, sel, 12); return sel; });
          return selP.then(function (sel) {
            var idx = sel.idx, delta = sel.delta;
            var route = opts.strip
              ? routeBorder(idx, mask, grid)
              : { border: false, reason: '满格模式无空格，不加边框' };
            var useBorder = opts.borderMode === 'on' ? true
              : opts.borderMode === 'off' ? false : route.border;
            var borderIdx = -1, borderNote = '';
            if (useBorder && opts.strip) {
              if (availIdx.indexOf(BLACK) >= 0) borderIdx = BLACK;
              else {
                borderIdx = availIdx.reduce(function (best, pi) {
                  return palL[pi] < palL[best] ? pi : best;
                }, availIdx[0]);
                borderNote = '（H7 缺色/不在档位，边框改用可用色中最深的 ' + PAL[borderIdx][0] + '）';
              }
              var before = idx;
              idx = applyBorder(idx, mask, grid, borderIdx);
              delta = Float32Array.from(sel.delta);   // 不改选豆缓存里的 delta
              for (var i = 0; i < idx.length; i++)
                if (before[i] < 0 && idx[i] >= 0) delta[i] = NaN;  // 边框格不计 ΔE
            } else useBorder = false;
            if (budget > 0) {
              var capped = enforceColorCap(idx, delta, lab, budget, useBorder ? borderIdx : -1);
              idx = capped.idx; delta = capped.delta;
            }
            var beads = 0, colorSet = {}, codes = new Array(idx.length);
            for (var i2 = 0; i2 < idx.length; i2++) {
              codes[i2] = idx[i2] >= 0 ? PAL[idx[i2]][0] : null;
              if (idx[i2] >= 0) { beads++; colorSet[idx[i2]] = 1; }
            }
            var fgCount = 0;
            for (var j = 0; j < mask.length; j++) fgCount += mask[j];
            var result = {
              codes: codes, delta: delta, grid: grid,
              beads: beads, colors: Object.keys(colorSet).length,
              fgRatio: fgCount / (grid * grid),
              border: useBorder,
              borderCode: useBorder && borderIdx >= 0 ? PAL[borderIdx][0] : null,
              routeReason: route.reason + borderNote,
              fgReason: fgReason,
              ms: performance.now() - t0, cached: inf.cached || !!selHit,
              inferMs: inf.inferMs || 0, modelVersion: MODEL_VERSION, inputSize: INPUT,
              availCount: availIdx.length, budget: budget,
              engine: engine.label, engineKind: engine.kind
            };
            cacheSet(resultCache, resultKey, result, 12);
            return result;
          });
        };

        if (!opts.strip)
          return finish(new Uint8Array(grid * grid).fill(1), 'full', '满格模式（不做前景抠除）');
        if (fgMode === 'model')
          return finish(tidyMask(modelMask, grid, opts.fillHoles, opts.removeIso),
            'model' + tidyTag, '模型FG（手动选择）');
        /* 分割 FG：u2netp 用到才下载；掩码按图+裁剪+格数缓存 */
        var segMaskHit = cacheGet(segCache, segKey);
        var segP = segMaskHit !== undefined ? Promise.resolve(segMaskHit)
          : ensureSeg(opts.onStatus).then(function (segSess) {
              if (!segSess) return null;
              return runSeg(segSess, opts, grid).then(function (sm) {
                if (sm) cacheSet(segCache, segKey, sm, 8);
                return sm;
              });
            });
        return segP.then(function (segMask) {
          if (!segMask)
            return finish(tidyMask(modelMask, grid, opts.fillHoles, opts.removeIso),
              'model' + tidyTag,
              (fgMode === 'seg' ? '分割模型不可用/失败，回退模型FG' : '分割模型不可用，用模型FG'));
          if (fgMode === 'seg')
            return finish(tidyMask(segMask, grid, opts.fillHoles, opts.removeIso),
              'seg' + tidyTag, '分割FG（手动选择）');
          var choice = chooseFg(modelMask, segMask, grid);
          return finish(
            tidyMask(choice.useSeg ? segMask : modelMask, grid, opts.fillHoles, opts.removeIso),
            (choice.useSeg ? 'seg' : 'model') + tidyTag,
            (choice.useSeg ? '自动FG→分割FG：' : '自动FG→模型FG：') + choice.reason);
        });
      });
    });
  }

  var rootObj = typeof window !== 'undefined' ? window
    : (typeof self !== 'undefined' ? self : globalThis);
  rootObj.BeadAI = {
    run: run, preload: preload, routeBorder: routeBorder,
    codes: PAL.map(function (c) { return c[0]; }), palN: PAL_N,
    modelVersion: MODEL_VERSION, inputSize: INPUT,
    isReady: function () { return !!v3Session; },
    engineInfo: function () { return engine; },
    _toF16Data: toF16Data, _fromF16Data: fromF16Data,
    _selectBeads: selectBeads, _enforceColorCap: enforceColorCap,
  };
})();
