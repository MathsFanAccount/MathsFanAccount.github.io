/*
 * Interactive illustration of the home page (_includes/research.liquid).
 *
 * Same drawing as the GIFs of the Forum MAPI3-SID talk: contour map and low-poly 3D surface,
 * magma palette, blue for the empirical risk R_n and white for the population risk R.
 *  - "conc": the population risk R (fixed) and the global minimizers of R_n for 40 nested data sets, as in the
 *            first GIF (figures/make_gif_minimizers.py). R is the first GIF's (a circle and a point of minimizers),
 *            or is built the same way with three points of minimizers, or is the random field of the second GIF
 *            (figures/make_gif_sgd.py: the explorer field of seed 1);
 *  - "sgd":  5 runs of stochastic gradient descent on R_n, drawn on R, with the global minimizers of R;
 *  - "land": the landscape of R_n for nonconvex machine-learning models (a 2D slice of a small MLP trained in the
 *            browser, and four models with two parameters), with the minima of R_n and of R; as n grows, it takes
 *            the shape of the landscape of R. Each population is a pool of 200 data points, so R and R_n are exact.
 *
 * Data models (both give E l(theta, Z) = R(theta)):
 *  - "conc": a data point picks one of 64 waves and a phase psi uniform in [0, 2 pi),
 *            l(theta, z) = R(theta) + 7 cos(k . theta + psi) (the GIF draws a sign +-1 instead of psi: same amplitude,
 *            but with the random phase the noise is equally strong at every point);
 *  - "sgd":  l(theta, z) = R(theta) + sum_k c_k (a_k cos(w_k . theta) + b_k sin(w_k . theta)), where (a_k, b_k) are
 *            Gaussian coordinates of z (mean 0, standard deviation sigma).
 * The random field is rescaled to the scale of the first GIF's R (median minus minimum on the square): an affine
 * change, so its picture and its minimizers are those of the second GIF.
 */
(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const root = $('lx');
  if (!root) return;

  const TAU = 2 * Math.PI;
  const mapCv = $('lx-map'), v3Cv = $('lx-3d'), stEl = $('lx-st'), leadEl = $('lx-lead');
  const landSel = $('lx-ls'), fieldSel = $('lx-field'), nIn = $('lx-n'), nOut = $('lx-nv'), playBtn = $('lx-play');
  const mapC = document.createElement('canvas'), meshC = document.createElement('canvas');

  // Sample sizes of the talk's GIF; the SGD mode stops at 5000 (index NS_SGD).
  const NS = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000], NS_SGD = 8;
  const COL = { emp: '#3ec9ee', pop: '#f2f1ec', green: '#9bdc4f', dark: '#111111' };
  const RUNS = 5, SGD_T = 2500, GRID = 81, MESH = 41, K = 40;
  // Population risk of the first GIF of the talk (figures/make_gif_minimizers.py): J = A B C on [-1,1]^2, with A a
  // ring-shaped valley on the circle (c1, r), B a well at c2 and C > 0 a rugged factor (explorer field of seed 3
  // without its bowl). So J >= 0 and its global minimizers are exactly the circle and the point c2.
  const GIF = { c1: [-0.25, 0.15], r: 0.48, w1: 0.17, c2: [0.62, 0.45], w2: 0.22, c0: 0.8, cb: 0.1, cf: 0.5, seed: 3 };
  // Data of the concentration mode: a data point picks one of KW waves uniformly and a phase psi uniform in
  // [0, 2 pi); its loss is R(theta) + SIGMA_W cos(k . theta + psi), so E loss = R. Same amplitude as in the GIF (the
  // noise of R_n has standard deviation SIGMA_W / sqrt(2n)); the GIF's sign +-1 is replaced by the random phase, which
  // makes the noise equally strong at every point, so that the crosses spread evenly along a circle of minimizers.
  // SETS nested data sets, one cross each.
  const KW = 64, SIGMA_W = 7, SETS = 40, CGRID = 101;
  // SGD mode: standard deviation of the Gaussian random part of one data point, in units of the scale of R.
  const SIGMA_SGD = { circle: 1, points: 1, field: 0.5 };

  const S = {
    mode: 'conc', key: 'nn',
    // Population risks: 'circle' (first GIF: a circle and a point), 'points' (three points), 'field' (second GIF).
    fk: { conc: 'circle', sgd: 'field' }, nm: { conc: 50, sgd: 50, land: 50 }, fseed: 1, dseed: 1, starts: null,
    build: 0, job: 0, L: null, yaw: -0.72, pitch: 0.555, parts: [], mult: 1, raf: 0,
    // Landscape mode: the current case, the draws of the sample, the network case (kept: its training takes a while).
    LC: null, lc: null, nnc: null, dpr: 1, mw: 300, w3: 300, h3: 300, proj: null, th: null,
    F: null, cc: null, cloud: [], coef: null, playing: false, playTimer: 0,
  };

  const LEAD = {
    conc:
      'The surface is the population risk \\(R\\), with \\(\\operatorname{argmin} R\\) in white. Each blue cross is a ' +
      'global minimizer of the empirical risk \\(R_n\\) for one of 40 independent samples of size \\(n\\); as \\(n\\) ' +
      'grows, they concentrate around \\(\\operatorname{argmin} R\\).',
    sgd:
      'Five runs of stochastic gradient descent on the empirical risk \\(R_n\\), one data point per step, from the small ' +
      'circles to the blue dots. The surface is the population risk \\(R\\), with \\(\\operatorname{argmin} R\\) in white.',
    land:
      'Empirical risk \\(R_n\\) of nonconvex machine-learning models for a sample of size \\(n\\), with its global ' +
      'minimizers in blue and those of the population risk \\(R\\) in white. As \\(n\\) grows, the landscape of ' +
      '\\(R_n\\) converges to that of \\(R\\).',
  };
  const NOTE = {
    nn: 'Network 2–16–16–1 (tanh, logistic loss, weight decay) on two half-moons, restricted to the plane through three trained networks.',
    twonn: 'Two-neuron network x ↦ tanh(ax) + tanh(bx), fitted to a teacher network.',
    mf: 'Two-layer linear network x ↦ abx: argmin R is a curve ab = c.',
    phase: 'Phase retrieval, y = (x·w)²: argmin R is symmetric under w ↦ −w.',
    gmm: 'Mixture ½N(a, 1) + ½N(b, 1): argmin R is symmetric under (a, b) ↦ (b, a).',
  };

  function typeset(el) {
    const MJ = window.MathJax;
    if (MJ && MJ.typesetPromise) MJ.typesetPromise([el]).catch(() => {});
  }
  function status(t) { stEl.textContent = t; }
  const clamp1 = (x) => Math.max(-1, Math.min(1, x));

  /* ------------------------------------------------- random numbers and the MLP */

  function rng(a){return()=>{a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
  function gauss(r){let u=0;while(u===0)u=r();return Math.sqrt(-2*Math.log(u))*Math.cos(TAU*r());}
  function moons(n,noise,seed){const r=rng(seed),X=new Float64Array(2*n),Y=new Float64Array(n);for(let i=0;i<n;i++){const c=i%2,t=Math.PI*r();X[2*i]=((c?1-Math.cos(t):Math.cos(t))+noise*gauss(r)-0.5)/1.1;X[2*i+1]=((c?0.5-Math.sin(t):Math.sin(t))+noise*gauss(r)-0.25)/0.7;Y[i]=c;}return{X,Y,n};}
  function makeNet(sz){const L=[];let o=0;for(let l=0;l<sz.length-1;l++){const ni=sz[l],no=sz[l+1];L.push({ni,no,w:o,b:o+ni*no});o+=ni*no+no;}return{L,P:o,A:sz.map(s=>new Float64Array(s)),E:sz.map(s=>new Float64Array(s))};}
  function wd(net,p,g,lam){let r=0;for(const{ni,no,w}of net.L)for(let k=w;k<w+ni*no;k++){r+=p[k]*p[k];if(g)g[k]+=lam*p[k];}return 0.5*lam*r;}
  function fwd(net,p,x0,x1){const{L,A}=net,nl=L.length;A[0][0]=x0;A[0][1]=x1;for(let l=0;l<nl;l++){const{ni,no,w,b}=L[l],a=A[l],z=A[l+1],last=l===nl-1;for(let o=0;o<no;o++){let s=p[b+o];const r=w+o*ni;for(let i=0;i<ni;i++)s+=p[r+i]*a[i];z[o]=last?s:Math.tanh(s);}}return A[nl][0];}
  function bce(z,y){return Math.max(z,0)-z*y+Math.log1p(Math.exp(-Math.abs(z)));}
  function lossGrad(net,p,D,g){const{L,A,E}=net,nl=L.length;g.fill(0);let t=0;for(let s=0;s<D.n;s++){const z=fwd(net,p,D.X[2*s],D.X[2*s+1]),y=D.Y[s];t+=bce(z,y);E[nl][0]=(1/(1+Math.exp(-z))-y)/D.n;for(let l=nl-1;l>=0;l--){const{ni,no,w,b}=L[l],a=A[l],d=E[l+1],dp=E[l];dp.fill(0);for(let o=0;o<no;o++){const dv=d[o];g[b+o]+=dv;const r=w+o*ni;for(let i=0;i<ni;i++){g[r+i]+=dv*a[i];dp[i]+=p[r+i]*dv;}}if(l>0)for(let i=0;i<ni;i++)dp[i]*=1-a[i]*a[i];}}return t/D.n+wd(net,p,g,D.lam);}
  function initP(net,seed){const r=rng(seed),p=new Float64Array(net.P);for(const{ni,no,w}of net.L)for(let k=0;k<ni*no;k++)p[w+k]=gauss(r)/Math.sqrt(ni);return p;}
  function dot(a,b){let s=0;for(let k=0;k<a.length;k++)s+=a[k]*b[k];return s;}
  function field(seed){const r=rng(seed*7919+3),w=[];let q=0;for(let k=0;k<70;k++){const m=3*Math.pow(10,1.1*r()),a=TAU*r();w.push([m*Math.cos(a),m*Math.sin(a),TAU*r(),1/m]);q+=1/(m*m);}const s=1/Math.sqrt(q/2);return(u,v)=>{let f=0.35*(u*u+v*v);for(const c of w)f+=c[3]*s*Math.cos(c[0]*u+c[1]*v+c[2]);return f;};}
  function lip(T,N){const h=2/(N-1),a=[];for(let j=1;j<N-1;j+=2)for(let i=1;i<N-1;i+=2){const k=j*N+i;a.push((Math.abs(T[k+1]-2*T[k]+T[k-1])+Math.abs(T[k+N]-2*T[k]+T[k-N]))/(h*h));}a.sort((x,y)=>x-y);return a[Math.floor(a.length*0.95)]||1;}
  const later=f=>setTimeout(f,0);
  function trainA(net,D,seed,id,prog){return new Promise(res=>{const P=net.P,p=initP(net,seed),g=new Float64Array(P),m=new Float64Array(P),v=new Float64Array(P),IT=1000,lr=0.03;let t=0;const go=()=>{if(id!==S.build)return;const e=Math.min(IT,t+100);while(t<e){t++;lossGrad(net,p,D,g);const b1=1-Math.pow(0.9,t),b2=1-Math.pow(0.999,t);for(let k=0;k<P;k++){m[k]=0.9*m[k]+0.1*g[k];v[k]=0.999*v[k]+0.001*g[k]*g[k];p[k]-=lr*m[k]/b1/(Math.sqrt(v[k]/b2)+1e-8);}}prog(t/IT);t<IT?later(go):res(p);};go();});}
  /* --------------------------------------------- landscape mode: the cases */

  // A case is a model whose population is a pool of POOL data points z_k, each with probability 1/POOL.
  // loss(u, v, out) writes l(theta, z_k) for every k at the parameter theta(u, v) into out and returns the part of the
  // risk that does not depend on the data (weight decay). With weights w_k on the pool, the risk is that part plus
  // sum_k w_k l(theta, z_k): w_k = 1/POOL gives the true risk R, w_k = N_k / n gives the empirical risk R_n of a sample
  // of size n, N_k counting point k in the sample.
  const POOL = 200;
  function pairCase(key) {
    const r = rng({ twonn: 11, mf: 13, phase: 17, gmm: 19 }[key] * 7919 + 101), z = [];
    let box, ell;
    if (key === 'twonn') {
      // Network x -> tanh(a x) + tanh(b x) fitted to the teacher tanh(2x) - tanh(x), plus noise.
      for (let k = 0; k < POOL; k++) { const x = gauss(r); z.push([x, Math.tanh(2 * x) - Math.tanh(x) + 0.1 * gauss(r)]); }
      box = 3; ell = (a, b, k) => { const e = z[k][1] - Math.tanh(a * z[k][0]) - Math.tanh(b * z[k][0]); return e * e; };
    } else if (key === 'mf') {
      // Linear network x -> a b x fitted to y = x + noise: the risk depends on a b only, so its minima form a curve.
      for (let k = 0; k < POOL; k++) { const x = gauss(r); z.push([x, x + 0.5 * gauss(r)]); }
      box = 2; ell = (a, b, k) => { const e = z[k][1] - a * b * z[k][0]; return e * e; };
    } else if (key === 'phase') {
      // Phase retrieval: x Gaussian in R^2, y = (x . w*)^2 + noise with w* = (0.8, 0.45); loss ((x . w)^2 - y)^2.
      for (let k = 0; k < POOL; k++) { const x1 = gauss(r), x2 = gauss(r), t = 0.8 * x1 + 0.45 * x2; z.push([x1, x2, t * t + 0.1 * gauss(r)]); }
      box = 1.5; ell = (a, b, k) => { const t = a * z[k][0] + b * z[k][1], e = t * t - z[k][2]; return e * e; };
    } else {
      // Mixture (N(a, 1) + N(b, 1)) / 2 fitted to data from means -1.5 and 1.5; loss: minus the log-likelihood.
      for (let k = 0; k < POOL; k++) z.push([(r() < 0.5 ? -1.5 : 1.5) + gauss(r)]);
      box = 3;
      ell = (a, b, k) => { const x = z[k][0], p = -0.5 * (x - a) * (x - a), q = -0.5 * (x - b) * (x - b), m = Math.max(p, q); return 0.9189385332 + Math.LN2 - m - Math.log(Math.exp(p - m) + Math.exp(q - m)); };
    }
    const C = { key, box, scale: box, N: 81, M: MESH, Hz: 0.45, log: false, loss: (u, v, out) => { const a = box * u, b = box * v; for (let k = 0; k < POOL; k++) out[k] = ell(a, b, k); return 0; } };
    // Linear network: the risk with weights w is lowest on the curve a b = sum w x y / sum w x^2, that is u v = c in the
    // square, with c = (that number) / box^2.
    if (key === 'mf') C.curve = (w) => { let sxy = 0, sxx = 0; for (let k = 0; k < POOL; k++) if (w[k]) { sxy += w[k] * z[k][0] * z[k][1]; sxx += w[k] * z[k][0] * z[k][0]; } return sxy / sxx / (box * box); };
    return C;
  }
  // Neural network 2-16-16-1 classifying two half-moons, with weight decay: the population is 200 points, and three
  // networks trained on it from different seeds span the plane shown.
  async function nnCase(id) {
    const D = moons(POOL, 0.2, 7); D.lam = 1e-3;
    const net = makeNet([2, 16, 16, 1]), P = net.P, sols = [];
    for (let k = 0; k < 3; k++) sols.push(await trainA(net, D, 1013 + k * 101 + 7, id, (f) => status(`Training 3 small networks in your browser… ${Math.round(((k + f) * 100) / 3)}%`)));
    const a = sols[0], d1 = new Float64Array(P), d2 = new Float64Array(P);
    for (let k = 0; k < P; k++) { d1[k] = sols[1][k] - a[k]; d2[k] = sols[2][k] - a[k]; }
    const n1 = Math.sqrt(dot(d1, d1));
    for (let k = 0; k < P; k++) d1[k] /= n1;
    const pr = dot(d2, d1);
    for (let k = 0; k < P; k++) d2[k] -= pr * d1[k];
    const n2 = Math.sqrt(dot(d2, d2));
    for (let k = 0; k < P; k++) d2[k] /= n2;
    const xs = [0, n1, pr], ys = [0, 0, n2], cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
    const sc = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) * 0.675, q = new Float64Array(P);
    return {
      key: 'nn', scale: sc, N: 56, M: 56, Hz: 0.62, log: true,
      loss: (u, v, out) => {
        const x = cx + sc * u, y = cy + sc * v;
        for (let k = 0; k < P; k++) q[k] = a[k] + x * d1[k] + y * d2[k];
        for (let k = 0; k < POOL; k++) out[k] = bce(fwd(net, q, D.X[2 * k], D.X[2 * k + 1]), D.Y[k]);
        return wd(net, q, null, D.lam);
      },
    };
  }
  // Loss of every pool point on the map grid (N x N) and on the mesh grid (M x M), and the data-free part, computed in
  // slices so that the page stays responsive (about half a second for the network).
  function landTables(C, id) {
    return new Promise((res) => {
      const NN = C.N * C.N, MM = C.M * C.M, same = C.M === C.N, buf = new Float64Array(POOL);
      const T = new Float32Array(POOL * NN), REG = new Float64Array(NN), TM = same ? T : new Float32Array(POOL * MM), REGM = same ? REG : new Float64Array(MM);
      const rows = C.N + (same ? 0 : C.M);
      const row = (n, j, T1, R1) => { for (let i = 0; i < n; i++) { const g = j * n + i; R1[g] = C.loss(-1 + (2 * i) / (n - 1), -1 + (2 * j) / (n - 1), buf); for (let k = 0; k < POOL; k++) T1[k * n * n + g] = buf[k]; } };
      let j = 0;
      const go = () => {
        if (id !== S.build) return;
        const t0 = performance.now();
        while (j < rows && performance.now() - t0 < 40) { if (j < C.N) row(C.N, j, T, REG); else row(C.M, j - C.N, TM, REGM); j++; }
        if (C.log) status(`Evaluating the loss of each data point on the grid… ${Math.round((j * 100) / rows)}%`);
        if (j < rows) later(go); else res({ T, REG, TM, REGM });
      };
      go();
    });
  }
  // The risk with pool weights w on the map and mesh grids, and at any point (for the minima).
  function landGrids(C, w) {
    const NN = C.N * C.N, MM = C.M * C.M, G = Float64Array.from(C.REG), MG = C.M === C.N ? G : Float64Array.from(C.REGM);
    for (let k = 0; k < POOL; k++) {
      const wk = w[k];
      if (!wk) continue;
      for (let g = 0, o = k * NN; g < NN; g++) G[g] += wk * C.T[o + g];
      if (MG !== G) for (let g = 0, o = k * MM; g < MM; g++) MG[g] += wk * C.TM[o + g];
    }
    return [G, MG];
  }
  function landRisk(C, w) {
    const buf = new Float64Array(POOL);
    return (u, v) => { let s = C.loss(u, v, buf); for (let k = 0; k < POOL; k++) if (w[k]) s += w[k] * buf[k]; return s; };
  }
  // Global minimizers on the square shown (its boundary included, as in the Concentration mode): the 10 lowest grid
  // minima, refined; those within a millionth of the range of R of the lowest value are kept (several when a symmetry
  // of the model maps one onto another).
  function landGlobal(C, G, f) {
    const ps = [];
    for (const c of gridMins(G, C.N, 10)) {
      const q = newtonMin(f, c[1], c[2], 2 / (C.N - 1));
      if (!ps.some((p) => Math.hypot(p[0] - q[0], p[1] - q[1]) < 0.03)) ps.push(q);
    }
    let best = Infinity;
    for (const p of ps) best = Math.min(best, p[2]);
    return ps.filter((p) => p[2] <= best + 1e-6 * C.R);
  }
  // Hausdorff distance between two finite sets of points of the square.
  function hausdorff(A, B) {
    const side = (P, Q) => { let m = 0; for (const p of P) { let b = Infinity; for (const q of Q) b = Math.min(b, Math.hypot(p[0] - q[0], p[1] - q[1])); m = Math.max(m, b); } return m; };
    return Math.max(side(A, B), side(B, A));
  }
  // The true risk R (weights 1/POOL): its range sets the colours and heights once for all n, as in the second GIF of
  // the talk, and its minima are drawn in white.
  function landRef(C) {
    const w = new Float64Array(POOL).fill(1 / POOL), G = landGrids(C, w)[0];
    let lo = Infinity, hi = -Infinity;
    for (const x of G) { if (x < lo) lo = x; if (x > hi) hi = x; }
    const R = hi - lo || 1;
    if (C.log) { const l0 = Math.log(lo), l1 = Math.log(hi); C.tf = (x) => Math.min(1, Math.max(0, (Math.log(x) - l0) / (l1 - l0))); }
    else { const s = 0.02 * R, ls = Math.log1p(R / s); C.tf = (x) => Math.min(1, Math.max(0, Math.log1p(Math.max(0, x - lo) / s) / ls)); }
    C.R = R;
    if (C.curve) C.rcurve = C.curve(w); else C.rmin = landGlobal(C, G, landRisk(C, w));
  }

  /* ------------------------------------------------- population risks R (conc, sgd) */

  // Rugged factor of the GIF, C = 0.8 + 0.1 |theta|^2 + 0.5 tanh(F0 / 2), between 0.3 and 1.5, where F0 is the
  // explorer field of seed 3 without its bowl (another seed after "New field").
  function rugged(seed) {
    const F0 = field(seed), g = GIF;
    return (u, v) => { const q = u * u + v * v; return g.c0 + g.cb * q + g.cf * Math.tanh((F0(u, v) - 0.35 * q) / 2); };
  }
  // Factors of the GIF, zero exactly on a set and close to 1 away from it: b / (b + w^2) with b = |theta - p|^2 for a
  // point; a / (a + 4 r^2 w^2) with a = (|theta - c|^2 - r^2)^2 for a circle (a / (4 r^2) is about the squared distance).
  const pointFactor = (p, w) => (u, v) => { const du = u - p[0], dv = v - p[1], b = du * du + dv * dv; return b / (b + w * w); };
  const circleFactor = (c, r, w) => (u, v) => { const du = u - c[0], dv = v - c[1], q = du * du + dv * dv - r * r, a = q * q; return a / (a + 4 * r * r * w * w); };
  // R = (product of factors) x C >= 0, so its global minimizers are exactly the circle and the points (where R = 0):
  // 'circle' is the R of the talk's first GIF (circle (c1, r) and point c2), 'points' has three points. 'field' is the
  // explorer random field, whose seed 1 is the R of the talk's second GIF (global minimizer found numerically).
  function popRisk(kind, seed) {
    const g = GIF;
    if (kind === 'field') return { J: field(seed), circle: null, points: null };
    const C = rugged(seed === 1 ? g.seed : 1000 + seed), fs = [], points = [];
    let circle = null;
    if (kind === 'circle') { circle = { c: g.c1, r: g.r }; fs.push(circleFactor(g.c1, g.r, g.w1)); points.push(g.c2); }
    else {
      const rot = seed === 1 ? 0.35 : TAU * rng(seed * 7919 + 17)();
      for (let k = 0; k < 3; k++) { const a = rot + (k * TAU) / 3; points.push([0.55 * Math.cos(a), 0.55 * Math.sin(a)]); }
    }
    for (const p of points) fs.push(pointFactor(p, g.w2));
    return { J: (u, v) => { let x = C(u, v); for (const f of fs) x *= f(u, v); return x; }, circle, points };
  }
  function gridOf(f, N) {
    const G = new Float64Array(N * N);
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) G[j * N + i] = f(-1 + (2 * i) / (N - 1), -1 + (2 * j) / (N - 1));
    return G;
  }
  // cos(kx u_i), sin(kx u_i), cos(ky v_j), sin(ky v_j) for each wave k on the N x N grid (k . theta = kx u + ky v).
  function waveTables(cw, N) {
    const n = cw.length, cu = new Float64Array(n * N), su = new Float64Array(n * N), cv = new Float64Array(n * N), sv = new Float64Array(n * N);
    for (let c = 0; c < n; c++) {
      for (let i = 0; i < N; i++) {
        const x = -1 + (2 * i) / (N - 1), a = cw[c][0] * x, b = cw[c][1] * x;
        cu[c * N + i] = Math.cos(a); su[c * N + i] = Math.sin(a); cv[c * N + i] = Math.cos(b); sv[c * N + i] = Math.sin(b);
      }
    }
    return { cu, su, cv, sv };
  }
  // (min, max) on a 200 x 200 grid: the colour and height range of the GIFs (landscape_render.value_range).
  function valueRange(f) {
    let lo = Infinity, hi = -Infinity;
    for (let j = 0; j < 200; j++) for (let i = 0; i < 200; i++) { const x = f(-1 + (2 * i) / 199, -1 + (2 * j) / 199); if (x < lo) lo = x; if (x > hi) hi = x; }
    return [lo, hi];
  }
  // Scale of the GIF's R (median minus minimum on the square); the random field is rescaled to it.
  let gifScale = 0;
  function makeField(kind, seed) {
    if (!gifScale) { const s = Float64Array.from(gridOf(popRisk('circle', 1).J, 121)).sort(); gifScale = s[Math.floor(s.length / 2)] - s[0]; }
    const P = popRisk(kind, seed);
    let J = P.J;
    if (kind === 'field') {
      const s = Float64Array.from(gridOf(P.J, 121)).sort(), lo = s[0], sc = s[Math.floor(s.length / 2)] - lo || 1;
      J = (u, v) => ((P.J(u, v) - lo) / sc) * gifScale;
    }
    const F = { kind, seed, J, circle: P.circle, points: P.points };
    const vr = valueRange(J);
    F.lo = vr[0]; F.hi = vr[1];
    F.JG = gridOf(J, GRID); F.JM = gridOf(J, MESH); F.JC = gridOf(J, CGRID);
    if (!F.points) F.points = [globalMin(J, F.JC, CGRID)];
    // Concentration mode: the KW waves of the data, |k| log-uniform in [2, 12] as in the GIF, uniform direction.
    const rw = rng(seed * 104729 + 23);
    F.cw = [];
    for (let c = 0; c < KW; c++) { const m = 2 * Math.pow(6, rw()), a = TAU * rw(); F.cw.push([m * Math.cos(a), m * Math.sin(a)]); }
    F.CT = waveTables(F.cw, CGRID);
    // SGD mode: Gaussian random part with frequencies |w_k| from 4 to 20 and weights c_k ~ |w_k|^(-0.3),
    // normalized so that sum_k c_k^2 = 1.
    const r = rng(seed * 104729 + 11), om = [];
    let q = 0;
    for (let k = 0; k < K; k++) {
      const m = 4 * Math.pow(10, 0.7 * r()), a = TAU * r(), c = Math.pow(m, -0.3);
      om.push([m * Math.cos(a), m * Math.sin(a), c]);
      q += c * c;
    }
    for (const w of om) w[2] /= Math.sqrt(q);
    F.om = om; F.sig = SIGMA_SGD[kind] * gifScale;
    F.lr = 0.5 / lip(F.JG, GRID);
    return F;
  }
  function jGrad(F, u, v) {
    const h = 1e-5;
    return [(F.J(u + h, v) - F.J(u - h, v)) / (2 * h), (F.J(u, v + h) - F.J(u, v - h)) / (2 * h)];
  }
  // Gradient of J + xi with coefficients a[off + k], b[off + k].
  function jnGrad(F, a, b, u, v, off) {
    const g = jGrad(F, u, v), o = off || 0;
    for (let k = 0; k < K; k++) {
      const w = F.om[k], t = w[0] * u + w[1] * v, d = w[2] * (b[o + k] * Math.cos(t) - a[o + k] * Math.sin(t));
      g[0] += d * w[0]; g[1] += d * w[1];
    }
    return g;
  }
  // Local minimization from a grid point: Newton's method with finite differences (a step down the gradient where
  // the Hessian is not positive definite), steps of at most h0, backtracking, inside the square.
  function newtonMin(f, u, v, h0) {
    const e = 1e-4;
    let fu = f(u, v);
    for (let it = 0; it < 20; it++) {
      const fp0 = f(u + e, v), fm0 = f(u - e, v), f0p = f(u, v + e), f0m = f(u, v - e);
      const fpp = f(u + e, v + e), fpm = f(u + e, v - e), fmp = f(u - e, v + e), fmm = f(u - e, v - e);
      const gu = (fp0 - fm0) / (2 * e), gv = (f0p - f0m) / (2 * e);
      const huu = (fp0 - 2 * fu + fm0) / (e * e), hvv = (f0p - 2 * fu + f0m) / (e * e), huv = (fpp - fpm - fmp + fmm) / (4 * e * e);
      const det = huu * hvv - huv * huv;
      let du, dv;
      if (huu > 0 && det > 0) { du = -(hvv * gu - huv * gv) / det; dv = -(huu * gv - huv * gu) / det; }
      else { const gn = Math.hypot(gu, gv) || 1; du = (-h0 * gu) / gn; dv = (-h0 * gv) / gn; }
      const st = Math.hypot(du, dv);
      if (st > h0) { du *= h0 / st; dv *= h0 / st; }
      let t = 1, ok = false, nu = u, nv = v, fn = fu;
      for (let b = 0; b < 30; b++) {
        nu = clamp1(u + t * du); nv = clamp1(v + t * dv); fn = f(nu, nv);
        if (fn <= fu) { ok = true; break; }
        t *= 0.5;
      }
      if (!ok) break;
      const mv = Math.hypot(nu - u, nv - v);
      u = nu; v = nv; fu = fn;
      if (mv < 1e-7) break;
    }
    return [u, v, fu];
  }
  // Grid points lower than their 8 neighbours, lowest first.
  function gridMins(G, N, maxK) {
    const c = [];
    for (let j = 0; j < N; j++) {
      for (let i = 0; i < N; i++) {
        const g = G[j * N + i];
        let ok = true;
        for (let dj = -1; dj <= 1 && ok; dj++) {
          for (let di = -1; di <= 1; di++) {
            const jj = j + dj, ii = i + di;
            if ((!di && !dj) || jj < 0 || ii < 0 || jj >= N || ii >= N) continue;
            if (G[jj * N + ii] < g) { ok = false; break; }
          }
        }
        if (ok) c.push([g, -1 + (2 * i) / (N - 1), -1 + (2 * j) / (N - 1)]);
      }
    }
    c.sort((x, y) => x[0] - y[0]);
    return c.slice(0, maxK);
  }
  function distCircle(F, q) { return Math.abs(Math.hypot(q[0] - F.circle.c[0], q[1] - F.circle.c[1]) - F.circle.r); }
  // Global minimizer of f on the square, from its values G on the N x N grid: the 4 lowest grid minima (the best
  // points of the 4 best basins), each refined (as in figures/make_gif_minimizers.py, which refines 6).
  function globalMin(f, G, N) {
    let best = null;
    for (const c of gridMins(G, N, 4)) { const q = newtonMin(f, c[1], c[2], 2 / (N - 1)); if (!best || q[2] < best[2]) best = q; }
    return best;
  }
  // Distance to the set of global minimizers of R (drawn in white).
  function distSet(F, q) {
    let d = F.circle ? distCircle(F, q) : Infinity;
    for (const p of F.points) d = Math.min(d, Math.hypot(q[0] - p[0], q[1] - p[1]));
    return d;
  }

  /* --------------------------------------------------------------- drawing */

  function interp(G, N, u, v) {
    const gi = Math.min(N - 1.000001, Math.max(0, ((u + 1) / 2) * (N - 1))), gj = Math.min(N - 1.000001, Math.max(0, ((v + 1) / 2) * (N - 1)));
    const i0 = Math.floor(gi), j0 = Math.floor(gj), fx = gi - i0, fy = gj - j0, k = j0 * N + i0;
    return (G[k] * (1 - fx) + G[k + 1] * fx) * (1 - fy) + (G[k + N] * (1 - fx) + G[k + N + 1] * fx) * fy;
  }
  // Surface: map on the GRID x GRID grid, low-poly mesh on MESH x MESH. Colours and heights are normalized
  // on the range [lo, hi] of J, once for all, as in the GIFs of the talk.
  function setSurface(G, MG, lo, hi) {
    const span = hi - lo || 1;
    S.L = {
      stat: true, N: GRID, G, M: MESH, MG, Hz: 0.45, marks: [],
      tf: (x) => Math.min(1, Math.max(0, (x - lo) / span)),
      val: (u, v) => interp(G, GRID, u, v), ival: (u, v) => interp(G, GRID, u, v),
    };
    prep();
  }
  function hex(h){const n=parseInt(h.slice(1),16);return[n>>16&255,n>>8&255,n&255];}
  // Figure palette of the slide GIFs: magma (0.12 to 0.90).
  function theme(){const st=['#1a1042','#2d1161','#420f75','#57157e','#6a1c81','#7e2482','#912b81','#a6317d','#ba3878','#cf4070','#e04c67','#ef5d5e','#f7725c','#fc8961','#fea16e','#feb77e','#fecf92'].map(hex),lut=[];
  for(let i=0;i<256;i++){const x=i/255*(st.length-1),k=Math.min(st.length-2,Math.floor(x)),f=x-k;lut.push([0,1,2].map(c=>st[k][c]*(1-f)+st[k+1][c]*f));}
  S.th={lut,line:[255,255,255,0.14]};}
  function layout(){const dpr=Math.min(2,window.devicePixelRatio||1),r1=mapCv.getBoundingClientRect(),r2=v3Cv.getBoundingClientRect();S.dpr=dpr;S.mw=Math.max(60,Math.round(Math.min(r1.width,r1.height)));S.w3=Math.max(60,Math.round(r2.width));S.h3=Math.max(60,Math.round(r2.height));
  mapCv.width=mapC.width=Math.round(S.mw*dpr);mapCv.height=mapC.height=Math.round(S.mw*dpr);v3Cv.width=meshC.width=Math.round(S.w3*dpr);v3Cv.height=meshC.height=Math.round(S.h3*dpr);}
  function prep(){const L=S.L;L.T=Float32Array.from(L.G,L.tf);L.MT=L.MG===L.G?L.T:Float32Array.from(L.MG,L.tf);L.mf=L.marks.map(m=>L.val(m[0],m[1]));L.ordKey='';renderMap();renderMesh();draw();}
  function renderMap(){const L=S.L;if(!L)return;const n=mapC.width,N=L.N,T=L.T,tv=new Float32Array(n*n),c=mapC.getContext('2d'),img=c.createImageData(n,n),d=img.data,{lut,line}=S.th,K16=16,la=line[3];
  for(let py=0;py<n;py++){const gj=(1-(py+0.5)/n)*(N-1),j0=Math.min(N-2,Math.floor(gj)),fy=gj-j0;for(let px=0;px<n;px++){const gi=(px+0.5)/n*(N-1),i0=Math.min(N-2,Math.floor(gi)),fx=gi-i0,k=j0*N+i0;tv[py*n+px]=(T[k]*(1-fx)+T[k+1]*fx)*(1-fy)+(T[k+N]*(1-fx)+T[k+N+1]*fx)*fy;}}
  for(let p=0;p<n*n;p++){const t=tv[p],b=Math.floor(t*K16),e=(p%n<n-1&&Math.floor(tv[p+1]*K16)!==b)||(p+n<n*n&&Math.floor(tv[p+n]*K16)!==b),col=lut[Math.min(255,Math.floor(t*255))],o=4*p;for(let ch=0;ch<3;ch++)d[o+ch]=e?col[ch]*(1-la)+line[ch]*la:col[ch];d[o+3]=255;}
  c.putImageData(img,0,0);}
  function cam(){const c=Math.cos(S.yaw),s=Math.sin(S.yaw),cp=Math.cos(S.pitch),sp=Math.sin(S.pitch),Hz=S.L?S.L.Hz:0.5;return{c,s,cp,sp,k:Math.min(S.w3/2/1.44,S.h3/2/(Math.SQRT2*sp+Hz/2*cp+0.05)),ox:S.w3/2,oy:S.h3/2};}
  function P3(m,u,v,z){const xr=u*m.c-v*m.s,yr=u*m.s+v*m.c;return[m.ox+m.k*xr,m.oy-m.k*(yr*m.sp+z*m.cp)];}
  function renderMesh(co){const L=S.L;if(!L)return;const c=meshC.getContext('2d'),m=cam(),sd=co&&L.M>60?2:1,M=L.M,Ms=(M-1)/sd+1,C=Ms-1,T=L.MT,Hz=L.Hz,X=new Float32Array(Ms*Ms),Y=new Float32Array(Ms*Ms),Z=new Float32Array(Ms*Ms),V=new Float32Array(Ms*Ms);
  c.setTransform(1,0,0,1,0,0);c.clearRect(0,0,meshC.width,meshC.height);c.setTransform(S.dpr,0,0,S.dpr,0,0);
  for(let j=0;j<Ms;j++)for(let i=0;i<Ms;i++){const k=j*Ms+i,t=T[j*sd*M+i*sd],u=-1+2*i/C,v=-1+2*j/C,z=(t-0.5)*Hz,xr=u*m.c-v*m.s,yr=u*m.s+v*m.c;V[k]=t;X[k]=m.ox+m.k*xr;Y[k]=m.oy-m.k*(yr*m.sp+z*m.cp);Z[k]=yr*m.cp-z*m.sp;}
  if(sd===1)S.proj={X,Y,Z,M};
  const key=S.yaw+'|'+sd;if(L.ordKey!==key){const dd=new Float32Array(C*C),ix=new Uint32Array(C*C);for(let j=0;j<C;j++)for(let i=0;i<C;i++){const k=j*C+i;dd[k]=(-1+2*(i+0.5)/C)*m.s+(-1+2*(j+0.5)/C)*m.c;ix[k]=k;}ix.sort((a,b)=>dd[b]-dd[a]);L.ord=ix;L.ordKey=key;}
  const lu=-0.45*m.c-0.35*m.s,lv=0.45*m.s-0.35*m.c,lz=0.82,du=2/C,lut=S.th.lut;c.lineWidth=0.8;c.lineJoin='round';
  for(const k of L.ord){const i=k%C,j=(k-i)/C,a=j*Ms+i,b=a+1,e=a+Ms+1,f=a+Ms,t0=V[a],t1=V[b],t2=V[e],t3=V[f],gu=(t1+t2-t0-t3)*0.5*Hz/du,gv=(t3+t2-t0-t1)*0.5*Hz/du,nl=(-gu*lu-gv*lv+lz)/Math.sqrt(gu*gu+gv*gv+1),sh=0.4+0.6*Math.max(0,nl),col=lut[Math.min(255,Math.floor((t0+t1+t2+t3)*63.75))],st=`rgb(${col[0]*sh|0},${col[1]*sh|0},${col[2]*sh|0})`;
  c.beginPath();c.moveTo(X[a],Y[a]);c.lineTo(X[b],Y[b]);c.lineTo(X[e],Y[e]);c.lineTo(X[f],Y[f]);c.closePath();c.fillStyle=st;c.fill();c.strokeStyle=st;c.stroke();}}
  function shape(c,ty,x,y,r,col,bg){c.beginPath();if(ty===0)c.arc(x,y,r,0,TAU);else if(ty===1)c.rect(x-r*0.9,y-r*0.9,r*1.8,r*1.8);else{c.moveTo(x,y-r*1.25);c.lineTo(x+r*1.25,y);c.lineTo(x,y+r*1.25);c.lineTo(x-r*1.25,y);c.closePath();}c.fillStyle=col;c.fill();c.lineWidth=1.5;c.strokeStyle=bg;c.stroke();}
  function ring(c, x, y, r, col, lw) {
    c.beginPath(); c.arc(x, y, r, 0, TAU);
    c.lineWidth = lw + 2; c.strokeStyle = 'rgba(17,17,17,0.6)'; c.stroke();
    c.lineWidth = lw; c.strokeStyle = col; c.stroke();
  }
  function disc(c, x, y, r, col) {
    c.beginPath(); c.arc(x, y, r, 0, TAU);
    c.fillStyle = col; c.fill(); c.lineWidth = 1.2; c.strokeStyle = COL.dark; c.stroke();
  }
  function cross(c, x, y, r, col, lw) {
    c.beginPath(); c.moveTo(x - r, y - r); c.lineTo(x + r, y + r); c.moveTo(x - r, y + r); c.lineTo(x + r, y - r);
    c.lineWidth = lw + 2; c.strokeStyle = COL.dark; c.stroke();
    c.lineWidth = lw; c.strokeStyle = col; c.stroke();
  }
  // The curve u v = p in the square (two branches), drawn on the surface; edge: width of a dark border (0: none).
  function hyperbola(c, mp, L, p, col, lw, edge) {
    const a = Math.abs(p);
    if (!(a > 1e-6 && a < 1)) return;
    for (const sg of [1, -1]) {
      c.beginPath();
      for (let k = 0; k <= 120; k++) {
        const u = sg * a * Math.pow(1 / a, k / 120), v = p / u, s = mp(u, v, L.ival(u, v));
        if (k) c.lineTo(s[0], s[1]); else c.moveTo(s[0], s[1]);
      }
      if (edge) { c.lineWidth = lw + edge; c.strokeStyle = COL.dark; c.stroke(); }
      c.lineWidth = lw; c.strokeStyle = col; c.stroke();
    }
  }
  function overlay(c, mp) {
    const L = S.L;
    c.lineJoin = 'round'; c.lineCap = 'round';
    if (L.stat) {
      const F = S.F;
      if (F.circle) {
        c.beginPath();
        for (let k = 0; k <= 240; k++) {
          const t = (k / 240) * TAU, x = F.circle.c[0] + F.circle.r * Math.cos(t), y = F.circle.c[1] + F.circle.r * Math.sin(t), s = mp(x, y, L.ival(x, y));
          if (k) c.lineTo(s[0], s[1]); else c.moveTo(s[0], s[1]);
        }
        c.lineWidth = 3.4; c.strokeStyle = COL.dark; c.stroke();
        c.lineWidth = 2; c.strokeStyle = COL.pop; c.stroke();
      }
      // Global minimizers of R: white dots as in the first GIF, white circles in SGD mode as in the second.
      for (const p of F.points) {
        const s = mp(p[0], p[1], L.ival(p[0], p[1]));
        if (S.mode === 'sgd') ring(c, s[0], s[1], 6.5, COL.pop, 1.8); else disc(c, s[0], s[1], 3.8, COL.pop);
      }
    } else if (L.land) {
      // White: the minima of R; blue: those of R_n (for the linear network, the curves where they lie).
      const C = S.LC;
      if (C.curve) { hyperbola(c, mp, L, C.rcurve, COL.pop, 2.6, 1.4); hyperbola(c, mp, L, L.ncurve, COL.emp, 1.6, 0); }
      else {
        for (const q of C.rmin) { const s = mp(q[0], q[1], L.ival(q[0], q[1])); ring(c, s[0], s[1], 6.5, COL.pop, 1.8); }
        for (const q of L.nmin) { const s = mp(q[0], q[1], L.ival(q[0], q[1])); cross(c, s[0], s[1], 4.8, COL.emp, 1.9); }
      }
    }
    for (const p of S.parts) {
      c.strokeStyle = p.col; c.globalAlpha = p.multi ? 0.7 : 0.95; c.lineWidth = p.multi ? 1.2 : 1.6;
      c.beginPath();
      p.tr.forEach((q, i) => { const s = mp(q[0], q[1], q[2]); if (i) c.lineTo(s[0], s[1]); else c.moveTo(s[0], s[1]); });
      c.stroke();
    }
    c.globalAlpha = 1;
    for (const p of S.parts) {
      if (p.sgd) { const s0 = mp(p.tr[0][0], p.tr[0][1], p.tr[0][2]); ring(c, s0[0], s0[1], 3, COL.emp, 1.3); }
      const s = mp(p.u, p.v, p.f);
      shape(c, p.shape, s[0], s[1], p.multi ? 2.6 : 4.4, p.col, COL.dark);
    }
    if (L.stat && S.mode === 'conc') for (const q of S.cloud) { const s = mp(q[0], q[1], L.ival(q[0], q[1])); cross(c, s[0], s[1], 4.8, COL.emp, 1.9); }
  }
  function draw() {
    const L = S.L;
    if (!L) return;
    const d = S.dpr, w = S.mw;
    let c = mapCv.getContext('2d');
    c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, mapCv.width, mapCv.height); c.drawImage(mapC, 0, 0); c.setTransform(d, 0, 0, d, 0, 0);
    overlay(c, (u, v) => [((u + 1) / 2) * w, ((1 - v) / 2) * w]);
    c = v3Cv.getContext('2d');
    c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, v3Cv.width, v3Cv.height); c.drawImage(meshC, 0, 0); c.setTransform(d, 0, 0, d, 0, 0);
    const m = cam();
    overlay(c, (u, v, f) => P3(m, u, v, (L.tf(f) - 0.5) * L.Hz + 0.012));
  }

  /* --------------------------------------------- concentration (conc mode) */

  // The SETS nested data sets, each with its own random stream; their points are drawn when first needed.
  function concSets() {
    return Array.from({ length: SETS }, (_, d) => ({ r: rng(S.dseed * 7919 + 5 + 104729 * d), n: 0, A: new Float64Array(KW), B: new Float64Array(KW), fr: [] }));
  }
  // Sums of data set D for the sample size NS[i]: A[c] and B[c] add up cos psi and sin psi over its first n points
  // that picked wave c, so that R_n = R + (SIGMA_W / n) sum_c (A[c] cos(k_c . theta) - B[c] sin(k_c . theta)).
  function sumsAt(D, i) {
    while (D.fr.length <= i) {
      const n = NS[D.fr.length];
      for (; D.n < n; D.n++) { const c = Math.floor(D.r() * KW), p = TAU * D.r(); D.A[c] += Math.cos(p); D.B[c] += Math.sin(p); }
      D.fr.push([Float64Array.from(D.A), Float64Array.from(D.B)]);
    }
    return D.fr[i];
  }
  // Global minimizer of R_n = R + sum_c (a_c cos(k_c . theta) + b_c sin(k_c . theta)), a_c = s A[c], b_c = -s B[c].
  function concMin(F, A, B, s) {
    const N = CGRID, T = F.CT, cw = F.cw, G = Float64Array.from(F.JC), P = new Float64Array(N), Q = new Float64Array(N);
    const a = Float64Array.from(A, (x) => s * x), b = Float64Array.from(B, (x) => -s * x);
    for (let c = 0; c < KW; c++) {
      // a cos(x + y) + b sin(x + y) = (a cos x + b sin x) cos y + (b cos x - a sin x) sin y, with x = kx u, y = ky v.
      const o = c * N, ac = a[c], bc = b[c];
      for (let i = 0; i < N; i++) { const cu = T.cu[o + i], su = T.su[o + i]; P[i] = ac * cu + bc * su; Q[i] = bc * cu - ac * su; }
      for (let j = 0; j < N; j++) {
        const cvj = T.cv[o + j], svj = T.sv[o + j], row = j * N;
        for (let i = 0; i < N; i++) G[row + i] += P[i] * cvj + Q[i] * svj;
      }
    }
    const f = (u, v) => { let x = F.J(u, v); for (let c = 0; c < KW; c++) { const t = cw[c][0] * u + cw[c][1] * v; x += a[c] * Math.cos(t) + b[c] * Math.sin(t); } return x; };
    return globalMin(f, G, N);
  }
  // Each cross is the global minimizer of R_n for one data set; the surface shown is R, which does not move.
  // The crosses of each n are kept until the data or R change.
  function concCompute() {
    const F = S.F, i = NS.indexOf(S.nm.conc), n = NS[i], cc = S.cc;
    if (cc.F !== F) { cc.F = F; cc.frames = []; }
    if (!cc.frames[i]) cc.frames[i] = cc.sets.map((D) => { const AB = sumsAt(D, i); return concMin(F, AB[0], AB[1], SIGMA_W / n); });
    S.cloud = cc.frames[i];
    if (S.L && S.L.G === F.JG) draw(); else setSurface(F.JG, F.JM, F.lo, F.hi);
    const ds = S.cloud.map((q) => distSet(F, q)).sort((x, y) => x - y), m = ds.length;
    const med = m % 2 ? ds[(m - 1) / 2] : (ds[m / 2 - 1] + ds[m / 2]) / 2, mean = ds.reduce((s, x) => s + x, 0) / m;
    status(`Distance from argmin Rₙ to argmin R over the ${m} samples: median ${med.toFixed(3)}, mean ${mean.toFixed(3)}.`);
  }
  function stopPlay() {
    if (S.playTimer) clearTimeout(S.playTimer);
    S.playTimer = 0; S.playing = false;
    playBtn.textContent = 'Play';
  }
  // Play (Concentration and Landscape modes): n = 10, 20, 50, ..., 50000, about one second each, as in the GIFs of
  // the talk.
  function togglePlay() {
    if (S.playing) { stopPlay(); return; }
    const m = S.mode;
    let i = -1;
    S.playing = true;
    playBtn.textContent = 'Pause';
    const next = () => {
      if (!S.playing || S.mode !== m) return;
      i++;
      S.nm[m] = NS[i]; nIn.value = i; showN();
      if (m === 'conc') concCompute(); else landCompute();
      if (i < NS.length - 1) S.playTimer = setTimeout(next, 1100); else stopPlay();
    };
    next();
  }

  /* ------------------------------------------------------------ SGD (sgd mode) */

  // Coefficients of the n data points (the first n do not depend on n) and their means.
  function sgdCoef() {
    const n = S.nm.sgd, r = rng(S.dseed * 104729 + 13), sg = S.F.sig;
    const a = new Float64Array(n * K), b = new Float64Array(n * K), ma = new Float64Array(K), mb = new Float64Array(K);
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < K; k++) {
        const x = sg * gauss(r), y = sg * gauss(r);
        a[i * K + k] = x; b[i * K + k] = y; ma[k] += x / n; mb[k] += y / n;
      }
    }
    S.coef = { a, b, ma, mb };
  }
  // The surface shown is R, as in the first GIF; the runs go down R_n.
  function sgdBuild() {
    sgdCoef();
    const F = S.F;
    if (!(S.L && S.L.G === F.JG)) setSurface(F.JG, F.JM, F.lo, F.hi);
    sgdRun();
  }
  function mkSGD(u, v) {
    const f = S.L.ival(u, v);
    return { sgd: true, u, v, t: 0, done: false, multi: false, f, col: COL.emp, shape: 0, tr: [[u, v, f]], r: rng((Math.random() * 4294967296) >>> 0) };
  }
  // Starting points of the runs, at least 0.5 apart. As in the SGD GIF of the talk they stay the same when n, the
  // data or R change; "Run again" draws new ones.
  function newStarts() {
    const st = [];
    for (let t = 0; st.length < RUNS && t < 1000; t++) {
      const u = 1.7 * Math.random() - 0.85, v = 1.7 * Math.random() - 0.85;
      if (st.every((p) => Math.hypot(p[0] - u, p[1] - v) > 0.5)) st.push([u, v]);
    }
    return st;
  }
  function sgdRun(fresh) {
    if (fresh || !S.starts) S.starts = newStarts();
    S.parts = S.starts.map((p) => mkSGD(p[0], p[1]));
    status('Running stochastic gradient descent on Rₙ…');
    go();
  }
  // theta <- theta - gamma_t grad l(theta, Z_i), i uniform in {1, ..., n}, gamma_t = gamma_0 / (1 + t/30)
  // (Robbins-Monro steps: their sum diverges, the sum of their squares converges).
  function sgdStep(p) {
    const F = S.F, c = S.coef, n = S.nm.sgd, i = Math.min(n - 1, Math.floor(p.r() * n));
    const g = jnGrad(F, c.a, c.b, p.u, p.v, i * K), gam = (S.mult * F.lr) / (1 + p.t / 30);
    let du = -gam * g[0], dv = -gam * g[1];
    const nr = Math.hypot(du, dv);
    if (nr > 0.04) { du *= 0.04 / nr; dv *= 0.04 / nr; }
    p.u = clamp1(p.u + du); p.v = clamp1(p.v + dv); p.t++;
    if (p.t % 5 === 0 || p.t >= SGD_T) { p.f = S.L.ival(p.u, p.v); p.tr.push([p.u, p.v, p.f]); }
    if (p.t >= SGD_T) p.done = true;
  }
  function sgdReport() {
    const near = S.parts.filter((p) => distSet(S.F, [p.u, p.v]) < 0.1).length;
    status(`${near} of the ${S.parts.length} runs ended within 0.1 of argmin R.`);
  }

  /* ------------------------------------- landscape mode: R_n for each n */

  // Counts of each pool point among the first NS[i] draws of one i.i.d. sequence from the pool (nested samples,
  // drawn when first needed).
  function landCounts(i) {
    const D = S.lc;
    while (D.fr.length <= i) {
      const n = NS[D.fr.length];
      for (; D.n < n; D.n++) D.cnt[Math.floor(D.r() * POOL)]++;
      D.fr.push(Int32Array.from(D.cnt));
    }
    return D.fr[i];
  }
  // One frame: the surface is R_n, with the colours and heights of R; blue marks its minima, white those of R.
  function landCompute() {
    const C = S.LC;
    if (!C || !C.tf || S.mode !== 'land') return;
    const i = NS.indexOf(S.nm.land), n = NS[i], w = Float64Array.from(landCounts(i), (x) => x / n), [G, MG] = landGrids(C, w);
    const ip = (u, v) => interp(G, C.N, u, v);
    S.L = { land: true, N: C.N, G, M: C.M, MG, Hz: C.Hz, tf: C.tf, marks: [], val: ip, ival: ip };
    if (C.curve) S.L.ncurve = C.curve(w); else S.L.nmin = landGlobal(C, G, landRisk(C, w));
    prep();
    // Hausdorff distance between argmin R_n and argmin R, in the parameter space. For the linear network these are
    // the curves a b = c_n and a b = c, farthest apart at their vertices: sqrt(2) |sqrt(c_n) - sqrt(c)|.
    const d = C.curve ? Math.SQRT2 * C.box * Math.abs(Math.sqrt(Math.abs(S.L.ncurve)) - Math.sqrt(Math.abs(C.rcurve))) : C.scale * hausdorff(S.L.nmin, C.rmin);
    status(`${NOTE[C.key]} Hausdorff distance between argmin Rₙ and argmin R: ${d >= 0.001 ? d.toFixed(3) : d.toPrecision(2)}.`);
  }

  /* ------------------------------------------------------------- animation */

  function go(){if(!S.raf)S.raf=requestAnimationFrame(tick);}
  function tick() {
    S.raf = 0;
    if (!S.L || S.mode !== 'sgd') return;
    let act = false;
    for (const p of S.parts) {
      for (let k = 0; k < 25 && !p.done; k++) sgdStep(p);
      if (!p.done) act = true;
    }
    draw();
    if (act) S.raf = requestAnimationFrame(tick);
    else if (S.parts.length) sgdReport();
  }
  function stop() {
    if (S.raf) { cancelAnimationFrame(S.raf); S.raf = 0; }
    S.parts = [];
  }

  /* ----------------------------------------------------------- building */

  async function build() {
    const id = ++S.build;
    stop();
    stopPlay();
    if (S.mode !== 'land') {
      const kind = S.fk[S.mode];
      if (!S.F || S.F.kind !== kind || S.F.seed !== S.fseed) S.F = makeField(kind, S.fseed);
      if (S.mode === 'conc') { if (!S.cc) S.cc = { sets: concSets(), F: null, frames: [] }; S.parts = []; concCompute(); }
      else sgdBuild();
      return;
    }
    // Landscape mode: the case (its pool, the loss of each pool point on the grids, R) is built once.
    const k = S.key;
    if (!S.LC || S.LC.key !== k) {
      let C;
      if (k === 'nn') {
        if (!S.nnc) { status('Training 3 small networks in your browser… 0%'); const c = await nnCase(id); if (id !== S.build) return; S.nnc = c; }
        C = S.nnc;
      } else C = pairCase(k);
      if (!C.T) { const t = await landTables(C, id); if (id !== S.build) return; Object.assign(C, t); landRef(C); }
      S.LC = C;
    }
    if (!S.lc) S.lc = { r: rng(S.dseed * 7919 + 77), n: 0, cnt: new Int32Array(POOL), fr: [] };
    landCompute();
  }
  const showN = () => { nOut.textContent = 'n = ' + NS[+nIn.value]; };
  function setMode(m) {
    S.mode = m;
    root.querySelectorAll('.lx-mode').forEach((b) => { const on = b.dataset.mode === m; b.classList.toggle('is-active', on); b.setAttribute('aria-selected', on ? 'true' : 'false'); });
    root.querySelectorAll('[data-modes]').forEach((el) => { el.hidden = !el.dataset.modes.split(' ').includes(m); });
    leadEl.innerHTML = LEAD[m];
    typeset(leadEl);
    if (m !== 'land') {
      // Each mode lists its default population risk first: the first GIF's in Concentration, the random field in SGD.
      for (const v of m === 'sgd' ? ['field', 'circle', 'points'] : ['circle', 'points', 'field']) fieldSel.appendChild(fieldSel.querySelector(`option[value="${v}"]`));
      fieldSel.value = S.fk[m];
    }
    nIn.max = m === 'sgd' ? NS_SGD : NS.length - 1; nIn.value = NS.indexOf(S.nm[m]); showN();
    mapCv.style.cursor = m === 'sgd' ? 'crosshair' : 'default';
    build();
  }

  /* ------------------------------------------------------------ controls */

  root.querySelectorAll('.lx-mode').forEach((b) => b.addEventListener('click', () => { if (b.dataset.mode !== S.mode) setMode(b.dataset.mode); }));
  fieldSel.addEventListener('change', () => { S.fk[S.mode] = fieldSel.value; build(); });
  nIn.addEventListener('input', showN);
  nIn.addEventListener('change', () => {
    S.nm[S.mode] = NS[+nIn.value];
    showN();
    stopPlay();
    if (S.mode === 'conc') concCompute(); else if (S.mode === 'sgd') { stop(); sgdBuild(); } else landCompute();
  });
  playBtn.addEventListener('click', togglePlay);
  $('lx-run').addEventListener('click', () => { if (S.mode === 'sgd') sgdRun(true); });
  $('lx-data').addEventListener('click', () => { S.dseed++; S.cc = null; S.lc = null; build(); });
  $('lx-new').addEventListener('click', () => { S.fseed++; build(); });
  landSel.addEventListener('change', () => { S.key = landSel.value; build(); });

  function startAt(u, v) {
    if (S.mode === 'sgd' && S.L) { S.parts.push(mkSGD(u, v)); status('Running stochastic gradient descent on Rₙ…'); go(); }
  }
  mapCv.addEventListener('click', (e) => {
    const r = mapCv.getBoundingClientRect();
    startAt(clamp1(((e.clientX - r.left) / r.width) * 2 - 1), clamp1(1 - ((e.clientY - r.top) / r.height) * 2));
  });
  let drag=null,rq=0;const req3=()=>{if(!rq)rq=requestAnimationFrame(()=>{rq=0;renderMesh(true);draw();});};
  v3Cv.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY,yaw:S.yaw,pitch:S.pitch,moved:0};v3Cv.setPointerCapture(e.pointerId);v3Cv.style.cursor='grabbing';});
  v3Cv.addEventListener('pointermove',e=>{if(!drag)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;drag.moved=Math.max(drag.moved,Math.hypot(dx,dy));if(drag.moved<4)return;S.yaw=drag.yaw+dx*0.008;S.pitch=Math.max(0.3,Math.min(1.45,drag.pitch+dy*0.006));req3();});
  v3Cv.addEventListener('pointerup',e=>{if(!drag)return;const d=drag;drag=null;v3Cv.style.cursor='grab';if(rq){cancelAnimationFrame(rq);rq=0;}if(d.moved<4)pick(e);else{renderMesh();draw();}});
  v3Cv.addEventListener('pointercancel',()=>{if(drag){drag=null;v3Cv.style.cursor='grab';renderMesh();draw();}});
  function pick(e){if(!S.L||!S.proj)return;const r=v3Cv.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top,{X,Y,Z,M}=S.proj;let b=-1,bz=Infinity;for(let k=0;k<X.length;k++){const dx=X[k]-x,dy=Y[k]-y;if(dx*dx+dy*dy<64&&Z[k]<bz){bz=Z[k];b=k;}}if(b>=0)startAt(-1+2*(b%M)/(M-1),-1+2*Math.floor(b/M)/(M-1));}

  const refresh=()=>{layout();if(S.L){renderMap();renderMesh();draw();}};
  const ro=new ResizeObserver(refresh);ro.observe(v3Cv.parentElement);ro.observe(mapCv.parentElement);
  if (window.MathJax && window.MathJax.startup && window.MathJax.startup.promise) window.MathJax.startup.promise.then(() => typeset(leadEl));

  theme();
  layout();
  setMode('conc');
})();
