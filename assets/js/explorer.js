/*
 * Interactive illustration of the home page (_includes/research.liquid).
 *
 * Same drawing as the GIFs of the Forum MAPI3-SID talk: contour map and low-poly 3D surface,
 * magma palette, blue for the empirical risk J_n and white for the population risk J.
 *  - "conc": the population risk J (fixed) and the global minimizers of J_n for 40 nested data sets,
 *            as in the first GIF (figures/make_gif_minimizers.py): same J, same data model;
 *  - "sgd":  stochastic gradient descent on J_n, against the minimizers of J;
 *  - "land": gradient descent, momentum and Adam on test functions, a random field, or the
 *            loss of a small MLP trained in the browser, with all the points where the gradient is zero.
 *
 * Data models (both give E l(theta, Z) = J(theta)):
 *  - "conc": a data point picks one of 48 waves and a sign s = +-1, l(theta, z) = J(theta) + 7 s cos(k . theta + phase);
 *  - "sgd":  l(theta, z) = J(theta) + sum_k c_k (a_k cos(w_k . theta) + b_k sin(w_k . theta)), where (a_k, b_k) are
 *            Gaussian coordinates of z (mean 0, standard deviation sigma).
 * The J other than the talk's are rescaled to its scale (median minus minimum on the square).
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
  const RUNS = 12, SGD_T = 2500, GRID = 81, MESH = 41, K = 40;
  // Population risk of the first GIF of the talk (figures/make_gif_minimizers.py): J = A B C on [-1,1]^2, with A a
  // ring-shaped valley on the circle (c1, r), B a well at c2 and C > 0 a rugged factor (explorer field of seed 3
  // without its bowl). So J >= 0 and its global minimizers are exactly the circle and the point c2.
  const GIF = { c1: [-0.25, 0.15], r: 0.48, w1: 0.17, c2: [0.62, 0.45], w2: 0.22, c0: 0.8, cb: 0.1, cf: 0.5, seed: 3 };
  // Data of the concentration mode, as in that GIF: a data point picks one of KW waves uniformly and a sign
  // s = +1 or -1; its loss is J(theta) + SIGMA_W s cos(k . theta + phase), so E loss = J. R nested data sets.
  const KW = 48, SIGMA_W = 7, R = 40, CGRID = 121;
  // SGD mode: standard deviation of the Gaussian random part of one data point, in units of the scale of J.
  const SIGMA_SGD = { circle: 1, wells: 1, field: 0.5 };

  const S = {
    mode: 'conc', key: 'field', nnSeed: 1, dirSeed: 1, fieldSeed: 1,
    fk: { conc: 'circle', sgd: 'field' }, nm: { conc: 50, sgd: 50 }, fseed: 1, dseed: 1,
    build: 0, job: 0, L: null, yaw: -0.72, pitch: 0.555, parts: [], multiRun: false, mult: 1, raf: 0,
    nn: null, dpr: 1, mw: 300, w3: 300, h3: 300, proj: null, th: null, landFirst: true,
    F: null, cc: null, cloud: [], coef: null, playing: false, playTimer: 0,
  };

  const LEAD = {
    conc:
      'Each blue cross is the lowest point of \\(J_n\\), the risk computed from \\(n\\) random data points, for 40 ' +
      'independent draws of the data. The surface is the true risk \\(J\\), and white marks where it is lowest. ' +
      'Increase \\(n\\): the crosses gather around it.',
    sgd:
      'Stochastic gradient descent goes down \\(J_n\\) using one data point at a time. Each blue path starts at a small ' +
      'circle and ends at a dot, close to a minimizer of \\(J\\) (white circles).',
    land:
      'Classic test functions, a random field or the loss of a small neural network trained in your browser. White ' +
      'circles: the points where the gradient is zero. Click to drop gradient descent (blue), momentum (white) and Adam (green).',
  };
  const NOTE = {
    nn3: 'Plane through 3 networks trained from different seeds.',
    nnr: 'Two random directions around one trained network.',
    rastrigin: 'Rastrigin: about a hundred local minima on a regular lattice.',
    ackley: 'Ackley: a global funnel covered in ripples.',
    schwefel: 'Schwefel: the best basin sits far from the next-best ones.',
    eggholder: 'Eggholder: irregular ridges and uneven minima.',
    field: 'Random field with a 1/f spectrum plus a weak bowl.',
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
  function loss(net,p,D){let t=0;for(let s=0;s<D.n;s++)t+=bce(fwd(net,p,D.X[2*s],D.X[2*s+1]),D.Y[s]);return t/D.n+wd(net,p,null,D.lam);}
  function lossGrad(net,p,D,g){const{L,A,E}=net,nl=L.length;g.fill(0);let t=0;for(let s=0;s<D.n;s++){const z=fwd(net,p,D.X[2*s],D.X[2*s+1]),y=D.Y[s];t+=bce(z,y);E[nl][0]=(1/(1+Math.exp(-z))-y)/D.n;for(let l=nl-1;l>=0;l--){const{ni,no,w,b}=L[l],a=A[l],d=E[l+1],dp=E[l];dp.fill(0);for(let o=0;o<no;o++){const dv=d[o];g[b+o]+=dv;const r=w+o*ni;for(let i=0;i<ni;i++){g[r+i]+=dv*a[i];dp[i]+=p[r+i]*dv;}}if(l>0)for(let i=0;i<ni;i++)dp[i]*=1-a[i]*a[i];}}return t/D.n+wd(net,p,g,D.lam);}
  function initP(net,seed){const r=rng(seed),p=new Float64Array(net.P);for(const{ni,no,w}of net.L)for(let k=0;k<ni*no;k++)p[w+k]=gauss(r)/Math.sqrt(ni);return p;}
  function fdir(net,p,r){const d=new Float64Array(net.P);for(const{ni,no,w}of net.L)for(let o=0;o<no;o++){const row=w+o*ni;let nd=0,nw=0;for(let i=0;i<ni;i++){const x=gauss(r);d[row+i]=x;nd+=x*x;nw+=p[row+i]*p[row+i];}const s=Math.sqrt(nw/(nd+1e-12));for(let i=0;i<ni;i++)d[row+i]*=s;}return d;}
  function dot(a,b){let s=0;for(let k=0;k<a.length;k++)s+=a[k]*b[k];return s;}
  const FN={rastrigin:[-5.12,5.12,(x,y)=>20+x*x+y*y-10*(Math.cos(TAU*x)+Math.cos(TAU*y))],ackley:[-5,5,(x,y)=>-20*Math.exp(-0.2*Math.sqrt(0.5*(x*x+y*y)))-Math.exp(0.5*(Math.cos(TAU*x)+Math.cos(TAU*y)))+Math.E+20],schwefel:[-500,500,(x,y)=>837.9658-x*Math.sin(Math.sqrt(Math.abs(x)))-y*Math.sin(Math.sqrt(Math.abs(y)))],eggholder:[-512,512,(x,y)=>-(y+47)*Math.sin(Math.sqrt(Math.abs(x/2+y+47)))-x*Math.sin(Math.sqrt(Math.abs(x-y-47)))]};
  function field(seed){const r=rng(seed*7919+3),w=[];let q=0;for(let k=0;k<70;k++){const m=3*Math.pow(10,1.1*r()),a=TAU*r();w.push([m*Math.cos(a),m*Math.sin(a),TAU*r(),1/m]);q+=1/(m*m);}const s=1/Math.sqrt(q/2);return(u,v)=>{let f=0.35*(u*u+v*v);for(const c of w)f+=c[3]*s*Math.cos(c[0]*u+c[1]*v+c[2]);return f;};}
  function lip(T,N){const h=2/(N-1),a=[];for(let j=1;j<N-1;j+=2)for(let i=1;i<N-1;i+=2){const k=j*N+i;a.push((Math.abs(T[k+1]-2*T[k]+T[k-1])+Math.abs(T[k+N]-2*T[k]+T[k-N]))/(h*h));}a.sort((x,y)=>x-y);return a[Math.floor(a.length*0.95)]||1;}
  const later=f=>setTimeout(f,0);
  function trainA(net,D,seed,id,prog){return new Promise(res=>{const P=net.P,p=initP(net,seed),g=new Float64Array(P),m=new Float64Array(P),v=new Float64Array(P),IT=1000,lr=0.03;let t=0;const go=()=>{if(id!==S.build)return;const e=Math.min(IT,t+100);while(t<e){t++;lossGrad(net,p,D,g);const b1=1-Math.pow(0.9,t),b2=1-Math.pow(0.999,t);for(let k=0;k<P;k++){m[k]=0.9*m[k]+0.1*g[k];v[k]=0.999*v[k]+0.001*g[k]*g[k];p[k]-=lr*m[k]/b1/(Math.sqrt(v[k]/b2)+1e-8);}}prog(t/IT);t<IT?later(go):res(p);};go();});}
  function gridA(f,N,id,prog){return new Promise(res=>{const G=new Float64Array(N*N);let j=0;const go=()=>{if(id!==S.build)return;const e=Math.min(N,j+5);for(;j<e;j++)for(let i=0;i<N;i++)G[j*N+i]=f(-1+2*i/(N-1),-1+2*j/(N-1));prog(j/N);j<N?later(go):res(G);};go();});}
  async function getNN(id){if(S.nn&&S.nn.seed===S.nnSeed)return S.nn;const D=moons(120,0.2,7);D.lam=1e-3;const net=makeNet([2,16,16,1]),sols=[];for(let k=0;k<3;k++)sols.push(await trainA(net,D,S.nnSeed*1013+k*101+7,id,f=>status(`Training 3 small networks in your browser… ${Math.round((k+f)*100/3)}%`)));return S.nn={seed:S.nnSeed,D,net,sols};}
  async function nnLand(nn,id,three){const{net,D,sols}=nn,P=net.P,a=sols[0];let d1,d2,X,Y,sc,marks;
  if(three){const b=sols[1],c=sols[2];d1=new Float64Array(P);d2=new Float64Array(P);for(let k=0;k<P;k++){d1[k]=b[k]-a[k];d2[k]=c[k]-a[k];}const n1=Math.sqrt(dot(d1,d1));for(let k=0;k<P;k++)d1[k]/=n1;const pr=dot(d2,d1);for(let k=0;k<P;k++)d2[k]-=pr*d1[k];const n2=Math.sqrt(dot(d2,d2));for(let k=0;k<P;k++)d2[k]/=n2;
  const xs=[0,n1,pr],ys=[0,0,n2],cx=(Math.min(...xs)+Math.max(...xs))/2,cy=(Math.min(...ys)+Math.max(...ys))/2;sc=Math.max(Math.max(...xs)-Math.min(...xs),Math.max(...ys)-Math.min(...ys))*0.675;X=u=>cx+sc*u;Y=v=>cy+sc*v;marks=xs.map((x,i)=>[(x-cx)/sc,(ys[i]-cy)/sc]);}
  else{const r=rng(S.dirSeed*31+5);d1=fdir(net,a,r);d2=fdir(net,a,r);X=u=>u;Y=v=>v;sc=1;marks=[[0,0]];}
  const q=new Float64Array(P),g=new Float64Array(P),setQ=(u,v)=>{const x=X(u),y=Y(v);for(let k=0;k<P;k++)q[k]=a[k]+x*d1[k]+y*d2[k];},val=(u,v)=>(setQ(u,v),loss(net,q,D));
  const N=56,G=await gridA(val,N,id,f=>status(`Evaluating the loss on a ${N}×${N} grid… ${Math.round(f*100)}%`));
  let lo=Infinity,hi=-Infinity;for(const x of G){if(x<lo)lo=x;if(x>hi)hi=x;}const R=hi-lo,l0=Math.log(lo),l1=Math.log(hi);
  const L={nn:true,N,G,M:N,MG:G,tf:x=>Math.min(1,Math.max(0,(Math.log(x)-l0)/(l1-l0))),val,grad:(u,v)=>{setQ(u,v);const f=lossGrad(net,q,D,g);return[f,dot(g,d1)*sc/R,dot(g,d2)*sc/R];},lrA:0.01,momK:1,maxT:1200,spf:3,spfM:2,Hz:0.62,marks,fmt:x=>x.toFixed(3).replace('-','−')};
  L.lrG=1/lip(G.map(x=>(x-lo)/R),N);return L;}
  function anaLand(fu,Hz){const N=200,G=new Float64Array(N*N);let lo=Infinity,hi=-Infinity,am=0;for(let j=0;j<N;j++)for(let i=0;i<N;i++){const k=j*N+i,f=fu(-1+2*i/(N-1),-1+2*j/(N-1));G[k]=f;if(f<lo){lo=f;am=k;}if(f>hi)hi=f;}
  const M=MESH,MG=new Float64Array(M*M);for(let j=0;j<M;j++)for(let i=0;i<M;i++)MG[j*M+i]=fu(-1+2*i/(M-1),-1+2*j/(M-1));
  const R=hi-lo,h=1e-4,L={nn:false,N,G,M,MG,tf:x=>Math.min(1,Math.max(0,(x-lo)/R)),val:fu,grad:(u,v)=>[fu(u,v),(fu(u+h,v)-fu(u-h,v))/(2*h*R),(fu(u,v+h)-fu(u,v-h))/(2*h*R)],lrA:0.01,momK:1,maxT:1500,spf:4,spfM:4,Hz,marks:[[-1+2*(am%N)/(N-1),-1+2*Math.floor(am/N)/(N-1)]],fmt:x=>(Math.abs(x)>=100?x.toFixed(0):x.toFixed(2)).replace('-','−')};
  L.lrG=1/lip(G.map(x=>(x-lo)/R),N);return L;}

  /* ------------------------------------------------- population risks J (conc, sgd) */

  function popRisk(kind, seed) {
    // The J of the talk's first GIF (see GIF above): lowest on the circle (c1, r) and at the point c2.
    if (kind === 'circle') {
      const F0 = field(GIF.seed), g = GIF;
      return {
        J: (u, v) => {
          const du = u - g.c1[0], dv = v - g.c1[1], q = du * du + dv * dv - g.r * g.r, a = q * q;
          const A = a / (a + 4 * g.r * g.r * g.w1 * g.w1);
          const eu = u - g.c2[0], ev = v - g.c2[1], b = eu * eu + ev * ev, B = b / (b + g.w2 * g.w2);
          const C = g.c0 + g.cb * (u * u + v * v) + g.cf * Math.tanh((F0(u, v) - 0.35 * (u * u + v * v)) / 2);
          return A * B * C;
        },
        circle: { c: g.c1, r: g.r },
        point: g.c2,
      };
    }
    if (kind === 'wells') {
      const r = rng(seed * 7919 + 17), rot = TAU * r(), mus = [], ws = [1, 0.8, 0.62];
      for (let k = 0; k < 3; k++) {
        const a = rot + (k * TAU) / 3 + 0.3 * (r() - 0.5), d = 0.5 + 0.08 * r();
        mus.push([d * Math.cos(a), d * Math.sin(a)]);
      }
      return {
        J: (u, v) => {
          let f = 0.25 * (u * u + v * v);
          for (let k = 0; k < 3; k++) { const du = u - mus[k][0], dv = v - mus[k][1]; f -= ws[k] * Math.exp(-(du * du + dv * dv) / 0.0968); }
          return f;
        },
      };
    }
    // Random field with a 1/f spectrum plus a weak bowl (7 to 13 local minima).
    const r = rng(seed * 7919 + 3), w = [];
    let q = 0;
    for (let k = 0; k < 60; k++) {
      const m = 3 * Math.pow(10, 0.85 * r()), a = TAU * r();
      w.push([m * Math.cos(a), m * Math.sin(a), TAU * r(), 1 / m]);
      q += 1 / (m * m);
    }
    const s = 1 / Math.sqrt(q / 2);
    return { J: (u, v) => { let f = 0.2 * (u * u + v * v); for (const c of w) f += c[3] * s * Math.cos(c[0] * u + c[1] * v + c[2]); return f; } };
  }
  function gridOf(f, N) {
    const G = new Float64Array(N * N);
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) G[j * N + i] = f(-1 + (2 * i) / (N - 1), -1 + (2 * j) / (N - 1));
    return G;
  }
  // cos and sin of w_x u_i and w_y v_j on the grid, for cos(a + b) = cos a cos b - sin a sin b.
  function trig(om, N) {
    const cu = new Float64Array(K * N), su = new Float64Array(K * N), cv = new Float64Array(K * N), sv = new Float64Array(K * N);
    for (let k = 0; k < K; k++) {
      for (let i = 0; i < N; i++) {
        const x = -1 + (2 * i) / (N - 1), a = om[k][0] * x, b = om[k][1] * x;
        cu[k * N + i] = Math.cos(a); su[k * N + i] = Math.sin(a); cv[k * N + i] = Math.cos(b); sv[k * N + i] = Math.sin(b);
      }
    }
    return { cu, su, cv, sv };
  }
  // cos(kx u_i), sin(kx u_i), cos(ky v_j + phase), sin(ky v_j + phase): cos(k . theta + phase) = CU CV - SU SV.
  function waveTables(cw, N) {
    const n = cw.length, cu = new Float64Array(n * N), su = new Float64Array(n * N), cv = new Float64Array(n * N), sv = new Float64Array(n * N);
    for (let c = 0; c < n; c++) {
      for (let i = 0; i < N; i++) {
        const x = -1 + (2 * i) / (N - 1), a = cw[c][0] * x, b = cw[c][1] * x + cw[c][2];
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
  // Scale of the talk's J (median minus minimum on the square); the other J are rescaled to it.
  let gifScale = 0;
  function makeField(kind, seed) {
    if (!gifScale) { const s = Float64Array.from(gridOf(popRisk('circle', 1).J, 121)).sort(); gifScale = s[Math.floor(s.length / 2)] - s[0]; }
    const P = popRisk(kind, seed);
    let J = P.J;
    if (kind !== 'circle') {
      const s = Float64Array.from(gridOf(P.J, 121)).sort(), lo = s[0], sc = s[Math.floor(s.length / 2)] - lo || 1;
      J = (u, v) => ((P.J(u, v) - lo) / sc) * gifScale;
    }
    const F = { kind, seed, J, circle: P.circle || null, point: P.point || null };
    const vr = valueRange(J);
    F.lo = vr[0]; F.hi = vr[1];
    F.JG = gridOf(J, GRID); F.JM = gridOf(J, MESH); F.JC = gridOf(J, CGRID);
    // Concentration mode: the KW waves of the data, |k| log-uniform in [2, 12], uniform direction and phase.
    const rw = rng(seed * 104729 + 23);
    F.cw = [];
    for (let c = 0; c < KW; c++) { const m = 2 * Math.pow(6, rw()), a = TAU * rw(); F.cw.push([m * Math.cos(a), m * Math.sin(a), TAU * rw()]); }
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
    F.T = {}; F.T[GRID] = trig(om, GRID); F.T[MESH] = trig(om, MESH);
    F.lr = 0.5 / lip(F.JG, GRID);
    F.mins = jMinima(F);
    return F;
  }
  // J_n = J + sum_k c_k (a_k cos(w_k . theta) + b_k sin(w_k . theta)) on an N x N grid.
  function jnGrid(F, N, a, b) {
    const T = F.T[N], G = Float64Array.from(N === GRID ? F.JG : N === MESH ? F.JM : F.JC);
    for (let k = 0; k < K; k++) {
      const ak = a[k] * F.om[k][2], bk = b[k] * F.om[k][2], o = k * N;
      for (let j = 0; j < N; j++) {
        const cvj = T.cv[o + j], svj = T.sv[o + j], row = j * N;
        for (let i = 0; i < N; i++) {
          const cui = T.cu[o + i], sui = T.su[o + i];
          G[row + i] += ak * (cui * cvj - sui * svj) + bk * (sui * cvj + cui * svj);
        }
      }
    }
    return G;
  }
  function jnVal(F, a, b, u, v) {
    let f = F.J(u, v);
    for (let k = 0; k < K; k++) { const w = F.om[k], t = w[0] * u + w[1] * v; f += w[2] * (a[k] * Math.cos(t) + b[k] * Math.sin(t)); }
    return f;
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
  // Projected gradient descent with backtracking, to refine a minimizer found on a grid.
  function refine(f, g, u, v) {
    let fu = f(u, v), t0 = 0.01;
    for (let it = 0; it < 200; it++) {
      const gr = g(u, v), gn2 = gr[0] * gr[0] + gr[1] * gr[1];
      if (gn2 < 1e-16) break;
      let t = t0, nu = u, nv = v, fn = fu, ok = false;
      for (let b = 0; b < 40; b++) {
        nu = clamp1(u - t * gr[0]); nv = clamp1(v - t * gr[1]); fn = f(nu, nv);
        if (fn < fu - 1e-4 * t * gn2) { ok = true; break; }
        t *= 0.5;
      }
      if (!ok) break;
      const mv = Math.hypot(nu - u, nv - v);
      u = nu; v = nv; fu = fn; t0 = Math.min(1, t * 2);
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
  // Isolated local minimizers of J inside the square, lowest first (the circle of minimizers is drawn apart).
  function jMinima(F) {
    const N = 161, G = gridOf(F.J, N), out = [], g = (u, v) => jGrad(F, u, v);
    for (const c of gridMins(G, N, 80)) {
      const p = refine(F.J, g, c[1], c[2]);
      if (Math.abs(p[0]) > 0.97 || Math.abs(p[1]) > 0.97) continue;
      if (F.circle && distCircle(F, p) < 0.04) continue;
      if (!out.some((q) => Math.hypot(q[0] - p[0], q[1] - p[1]) < 0.01)) out.push(p);
    }
    out.sort((x, y) => x[2] - y[2]);
    return out;
  }
  // Global minimizer of a function known on an N x N grid: the 6 lowest grid minima (the best points of the
  // 6 best basins), each refined by descent (as in figures/make_gif_minimizers.py).
  function globalMin(G, N, f, g) {
    let best = null;
    for (const c of gridMins(G, N, 6)) { const q = refine(f, g, c[1], c[2]); if (!best || q[2] < best[2]) best = q; }
    return best;
  }
  // Distance to the set of global minimizers of J, and to the nearest local minimizer of J.
  function distSet(F, q) {
    if (F.circle) return Math.min(distCircle(F, q), Math.hypot(q[0] - F.point[0], q[1] - F.point[1]));
    const g = F.mins[0];
    return Math.hypot(q[0] - g[0], q[1] - g[1]);
  }
  function distMins(F, q) {
    let d = F.circle ? distCircle(F, q) : Infinity;
    for (const m of F.mins) d = Math.min(d, Math.hypot(q[0] - m[0], q[1] - m[1]));
    return d;
  }
  // Points where the gradient vanishes (Landscape mode): grid cells where both partial derivatives change sign,
  // then Newton's method on the gradient (finite differences) for the analytic landscapes; for the neural
  // network, whose loss is costly, the centre of the cell.
  function critPoints(L) {
    const G = L.G, N = L.N, h = 2 / (N - 1), gx = new Float64Array(N * N), gy = new Float64Array(N * N), out = [], mags = [];
    for (let j = 1; j < N - 1; j++) {
      for (let i = 1; i < N - 1; i++) {
        const k = j * N + i;
        gx[k] = (G[k + 1] - G[k - 1]) / (2 * h); gy[k] = (G[k + N] - G[k - N]) / (2 * h);
        mags.push(Math.hypot(gx[k], gy[k]));
      }
    }
    mags.sort((x, y) => x - y);
    const gscale = mags[Math.floor(mags.length / 2)] || 1;
    const change = (a, b, c, d) => Math.min(a, b, c, d) < 0 && Math.max(a, b, c, d) > 0;
    for (let j = 1; j < N - 2; j++) {
      for (let i = 1; i < N - 2; i++) {
        const k = j * N + i;
        if (!change(gx[k], gx[k + 1], gx[k + N], gx[k + N + 1]) || !change(gy[k], gy[k + 1], gy[k + N], gy[k + N + 1])) continue;
        let p = [-1 + (i + 0.5) * h, -1 + (j + 0.5) * h];
        if (!L.nn) { p = newtonCrit(L.val, p[0], p[1], h, gscale); if (!p) continue; }
        if (Math.abs(p[0]) > 0.985 || Math.abs(p[1]) > 0.985) continue;
        if (!out.some((q) => Math.hypot(q[0] - p[0], q[1] - p[1]) < 0.6 * h)) out.push([p[0], p[1], L.nn ? interp(G, N, p[0], p[1]) : L.val(p[0], p[1])]);
      }
    }
    return out;
  }
  function newtonCrit(f, u0, v0, h, gscale) {
    const e = Math.min(1e-4, h / 20);
    let u = u0, v = v0;
    for (let it = 0; it < 30; it++) {
      const f0 = f(u, v), fp0 = f(u + e, v), fm0 = f(u - e, v), f0p = f(u, v + e), f0m = f(u, v - e);
      const fpp = f(u + e, v + e), fpm = f(u + e, v - e), fmp = f(u - e, v + e), fmm = f(u - e, v - e);
      const gu = (fp0 - fm0) / (2 * e), gv = (f0p - f0m) / (2 * e);
      const huu = (fp0 - 2 * f0 + fm0) / (e * e), hvv = (f0p - 2 * f0 + f0m) / (e * e), huv = (fpp - fpm - fmp + fmm) / (4 * e * e);
      const det = huu * hvv - huv * huv;
      if (!isFinite(det) || det === 0) return null;
      let du = -(hvv * gu - huv * gv) / det, dv = -(huu * gv - huv * gu) / det;
      const st = Math.hypot(du, dv);
      if (st > h) { du *= h / st; dv *= h / st; }
      u += du; v += dv;
      if (st < 1e-10) break;
    }
    if (Math.hypot(u - u0, v - v0) > 2 * h) return null;
    const gu = (f(u + e, v) - f(u - e, v)) / (2 * e), gv = (f(u, v + e) - f(u, v - e)) / (2 * e);
    return Math.hypot(gu, gv) < 1e-3 * gscale ? [u, v] : null;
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
      if (S.mode === 'sgd') F.mins.forEach((q) => { const s = mp(q[0], q[1], L.ival(q[0], q[1])); ring(c, s[0], s[1], 6.5, COL.pop, 1.8); });
      else if (F.point) { const s = mp(F.point[0], F.point[1], L.ival(F.point[0], F.point[1])); disc(c, s[0], s[1], 3.8, COL.pop); }
      else if (F.mins.length) { const q = F.mins[0], s = mp(q[0], q[1], L.ival(q[0], q[1])); ring(c, s[0], s[1], 8, COL.pop, 2.2); }
    } else {
      // All the points where the gradient vanishes; smaller circles when there are many of them.
      const cp = L.crit || [], rr = cp.length > 80 ? 2.4 : cp.length > 30 ? 3.8 : 5.5;
      for (const q of cp) { const s = mp(q[0], q[1], q[2]); ring(c, s[0], s[1], rr, COL.pop, rr > 3 ? 1.6 : 1.2); }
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

  // Signed counts of the R nested data sets, for every n of NS: cc[d][i][c] = (number of s = +1) - (number of
  // s = -1) among the first NS[i] data points of set d that picked wave c. So
  // J_n = J + SIGMA_W sum_c (cc[d][i][c] / n) cos(k_c . theta + phase_c).
  function concCounts() {
    const r = rng(S.dseed * 7919 + 5), out = [];
    for (let d = 0; d < R; d++) {
      const cnt = new Int32Array(KW), fr = [];
      let n0 = 0;
      for (const n of NS) {
        for (let i = n0; i < n; i++) { const x = Math.floor(r() * 2 * KW); if (x < KW) cnt[x]++; else cnt[x - KW]--; }
        n0 = n;
        fr.push(Int32Array.from(cnt));
      }
      out.push(fr);
    }
    return out;
  }
  // Each cross is the global minimizer of J_n for one data set; the surface shown is J, which does not move.
  function concCompute() {
    const F = S.F, i = NS.indexOf(S.nm.conc), n = NS[i], T = F.CT, N = CGRID, cw = F.cw;
    S.cloud = S.cc.map((fr) => {
      const w = Array.from(fr[i], (D) => (SIGMA_W * D) / n), G = Float64Array.from(F.JC);
      for (let c = 0; c < KW; c++) {
        const wc = w[c], o = c * N;
        if (!wc) continue;
        for (let j = 0; j < N; j++) {
          const cvj = T.cv[o + j], svj = T.sv[o + j], row = j * N;
          for (let ii = 0; ii < N; ii++) G[row + ii] += wc * (T.cu[o + ii] * cvj - T.su[o + ii] * svj);
        }
      }
      const f = (u, v) => { let s = F.J(u, v); for (let c = 0; c < KW; c++) if (w[c]) s += w[c] * Math.cos(cw[c][0] * u + cw[c][1] * v + cw[c][2]); return s; };
      const g = (u, v) => {
        const gr = jGrad(F, u, v);
        for (let c = 0; c < KW; c++) if (w[c]) { const s = -w[c] * Math.sin(cw[c][0] * u + cw[c][1] * v + cw[c][2]); gr[0] += s * cw[c][0]; gr[1] += s * cw[c][1]; }
        return gr;
      };
      return globalMin(G, N, f, g);
    });
    if (S.L && S.L.G === F.JG) draw(); else setSurface(F.JG, F.JM, F.lo, F.hi);
    const ds = S.cloud.map((q) => distSet(F, q)).sort((x, y) => x - y);
    status(`n = ${n.toLocaleString('en-US')}. Median distance from a cross to the white set: ${ds[Math.floor(ds.length / 2)].toFixed(3)}.`);
  }
  function stopPlay() {
    if (S.playTimer) clearTimeout(S.playTimer);
    S.playTimer = 0; S.playing = false;
    playBtn.textContent = 'Play';
  }
  // Play: n = 10, 20, 50, ..., 50000, about one second each, as in the first GIF of the talk.
  function togglePlay() {
    if (S.playing) { stopPlay(); return; }
    let i = -1;
    S.playing = true;
    playBtn.textContent = 'Pause';
    const next = () => {
      if (!S.playing || S.mode !== 'conc') return;
      i++;
      S.nm.conc = NS[i]; nIn.value = i; showN();
      concCompute();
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
  function sgdBuild() {
    sgdCoef();
    const c = S.coef;
    setSurface(jnGrid(S.F, GRID, c.ma, c.mb), jnGrid(S.F, MESH, c.ma, c.mb), S.F.lo, S.F.hi);
    sgdRun();
  }
  function mkSGD(u, v) {
    const f = S.L.ival(u, v);
    return { sgd: true, u, v, t: 0, done: false, multi: false, f, col: COL.emp, shape: 0, tr: [[u, v, f]], r: rng((Math.random() * 4294967296) >>> 0) };
  }
  function sgdRun() {
    S.parts = [];
    for (let k = 0; k < RUNS; k++) S.parts.push(mkSGD(1.7 * Math.random() - 0.85, 1.7 * Math.random() - 0.85));
    status('Running stochastic gradient descent on Jₙ…');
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
    const near = S.parts.filter((p) => distMins(S.F, [p.u, p.v]) < 0.1).length;
    status(`${S.parts.length} runs on Jₙ with n = ${S.nm.sgd}: ${near} ended within 0.1 of a minimizer of J.`);
  }

  /* ------------------------------------------- optimizers of the "land" mode */

  function mk(type,u,v,multi){const f=S.L.val(u,v);return{type,u,v,mu:0,mv:0,su:0,sv:0,t:0,still:0,done:false,multi,f,col:[COL.emp,COL.pop,COL.green][type],shape:type,tr:[[u,v,f]]};}
  function step(p){const L=S.L,r=L.grad(p.u,p.v),gu=r[1],gv=r[2];let du,dv;p.t++;
  if(p.type===0){const lr=S.mult*L.lrG;du=-lr*gu;dv=-lr*gv;}else if(p.type===1){const lr=S.mult*L.lrG*L.momK;p.mu=0.9*p.mu+gu;p.mv=0.9*p.mv+gv;du=-lr*p.mu;dv=-lr*p.mv;}
  else{const lr=S.mult*L.lrA,b1=1-Math.pow(0.9,p.t),b2=1-Math.pow(0.999,p.t);p.mu=0.9*p.mu+0.1*gu;p.mv=0.9*p.mv+0.1*gv;p.su=0.999*p.su+0.001*gu*gu;p.sv=0.999*p.sv+0.001*gv*gv;du=-lr*p.mu/b1/(Math.sqrt(p.su/b2)+1e-8);dv=-lr*p.mv/b1/(Math.sqrt(p.sv/b2)+1e-8);}
  const n=Math.hypot(du,dv);if(n>0.06){du*=0.06/n;dv*=0.06/n;}const nu=Math.max(-1,Math.min(1,p.u+du)),nv=Math.max(-1,Math.min(1,p.v+dv));if(nu!==p.u+du)p.mu=0;if(nv!==p.v+dv)p.mv=0;
  const mv=Math.hypot(nu-p.u,nv-p.v);p.u=nu;p.v=nv;const eu=(p.u<=-1&&gu>0)||(p.u>=1&&gu<0)?0:gu,ev=(p.v<=-1&&gv>0)||(p.v>=1&&gv<0)?0:gv;
  p.still=mv<1e-4&&Math.hypot(eu,ev)<2e-3?p.still+1:0;if(p.still>25||p.t>=L.maxT)p.done=true;p.f=L.val(p.u,p.v);p.tr.push([p.u,p.v,p.f]);}
  function trio(u,v){if(!S.L)return;S.multiRun=false;S.parts=[0,1,2].map(t=>mk(t,u,v,false));status(S.L.note);go();}
  function many(){if(!S.L)return;S.multiRun=true;S.parts=[];for(let k=0;k<25;k++)S.parts.push(mk(0,2*Math.random()-1,2*Math.random()-1,true));status('Running gradient descent from 25 random points…');go();}

  /* ------------------------------------------------------------- animation */

  function go(){if(!S.raf)S.raf=requestAnimationFrame(tick);}
  function tick() {
    S.raf = 0;
    const L = S.L;
    if (!L) return;
    const sgd = S.mode === 'sgd', spf = sgd ? 25 : S.multiRun ? L.spfM : L.spf;
    let act = false;
    for (const p of S.parts) {
      for (let k = 0; k < spf && !p.done; k++) (sgd ? sgdStep : step)(p);
      if (!p.done) act = true;
    }
    draw();
    if (act) S.raf = requestAnimationFrame(tick);
    else finish();
  }
  function finish() {
    if (!S.parts.length || !S.L) return;
    if (S.mode === 'sgd') { sgdReport(); return; }
    if (!S.multiRun) { status(S.L.note); return; }
    const c = [];
    for (const p of S.parts) if (!c.some((q) => Math.hypot(q.u - p.u, q.v - p.v) < 0.03)) c.push(p);
    status(`25 gradient-descent runs ended in ${c.length} different minim${c.length === 1 ? 'um' : 'a'}.`);
  }
  function stop() {
    if (S.raf) { cancelAnimationFrame(S.raf); S.raf = 0; }
    S.parts = [];
    S.multiRun = false;
  }

  /* ----------------------------------------------------------- building */

  async function build() {
    const id = ++S.build;
    stop();
    stopPlay();
    if (S.mode !== 'land') {
      const kind = S.fk[S.mode];
      if (!S.F || S.F.kind !== kind || S.F.seed !== S.fseed) S.F = makeField(kind, S.fseed);
      if (S.mode === 'conc') { if (!S.cc) S.cc = concCounts(); S.parts = []; concCompute(); }
      else sgdBuild();
      return;
    }
    const k = S.key;
    let L;
    if (k === 'nn3' || k === 'nnr') {
      status('Training 3 small networks in your browser… 0%');
      const nn = await getNN(id);
      if (id !== S.build) return;
      L = await nnLand(nn, id, k === 'nn3');
    } else if (k === 'field') L = anaLand(field(S.fieldSeed), 0.45);
    else { const [lo, hi, f] = FN[k], m = (hi - lo) / 2, c = (hi + lo) / 2; L = anaLand((u, v) => f(c + m * u, c + m * v), 0.5); }
    if (id !== S.build || S.mode !== 'land') return;
    L.marks = [];
    L.crit = critPoints(L);
    L.note = `${NOTE[k]} White circles: the ${L.crit.length} points where the gradient is zero.`;
    S.L = L;
    prep();
    status(L.note);
    if (S.landFirst) { S.landFirst = false; trio(-0.2, -0.2); }
  }
  const showN = () => { nOut.textContent = 'n = ' + NS[+nIn.value]; };
  function setMode(m) {
    S.mode = m;
    root.querySelectorAll('.lx-mode').forEach((b) => { const on = b.dataset.mode === m; b.classList.toggle('is-active', on); b.setAttribute('aria-selected', on ? 'true' : 'false'); });
    root.querySelectorAll('[data-modes]').forEach((el) => { el.hidden = !el.dataset.modes.split(' ').includes(m); });
    leadEl.innerHTML = LEAD[m];
    typeset(leadEl);
    if (m !== 'land') { fieldSel.value = S.fk[m]; nIn.max = m === 'conc' ? NS.length - 1 : NS_SGD; nIn.value = NS.indexOf(S.nm[m]); showN(); }
    mapCv.style.cursor = m === 'conc' ? 'default' : 'crosshair';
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
    if (S.mode === 'conc') concCompute(); else if (S.mode === 'sgd') { stop(); sgdBuild(); }
  });
  playBtn.addEventListener('click', togglePlay);
  $('lx-run').addEventListener('click', () => { if (S.mode === 'sgd') sgdRun(); });
  $('lx-data').addEventListener('click', () => { S.dseed++; S.cc = null; build(); });
  $('lx-new').addEventListener('click', () => { S.fseed++; build(); });
  $('lx-seed').addEventListener('click', () => { if (S.key === 'nn3') S.nnSeed++; else if (S.key === 'nnr') S.dirSeed++; else S.fieldSeed++; build(); });
  $('lx-one').addEventListener('click', () => trio(1.8 * Math.random() - 0.9, 1.8 * Math.random() - 0.9));
  $('lx-many').addEventListener('click', many);
  landSel.addEventListener('change', () => { S.key = landSel.value; build(); });

  function startAt(u, v) {
    if (S.mode === 'sgd' && S.L) { S.parts.push(mkSGD(u, v)); status('Running stochastic gradient descent on Jₙ…'); go(); }
    else if (S.mode === 'land') trio(u, v);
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
