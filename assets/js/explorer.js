/*
 * Interactive explorer of nonconvex empirical risks (page /explorer/).
 *
 * Three modes share one drawing engine (contour map and rotatable 3D surface,
 * magma palette on a dark panel, as in the GIFs of the Forum MAPI3-SID talk):
 *  - "conc": global minimizer of the empirical risk R_n against the population risk R;
 *  - "sgd":  SGD on R_n (one point of the fixed sample per step) against online SGD
 *            (a fresh data point per step, which is SGD on R);
 *  - "land": the original landscape explorer (gradient descent, momentum and Adam on
 *            test functions, a random field, or a small MLP trained in the browser).
 *
 * Model of "conc" and "sgd": Z in R^2 drawn from a mixture of three Gaussian clusters
 * N(mu_k, s^2 I) with weights w_k, and the Welsch loss
 *     l(theta, z) = 1 - exp(-|theta - z|^2 / (2 sigma^2)).
 * Then, exactly, R(theta) = E l(theta, Z) = 1 - c sum_k w_k exp(-|theta - mu_k|^2 / (2 tau^2))
 * with tau^2 = sigma^2 + s^2 and c = sigma^2 / tau^2, and E R_n = R.
 * Minimizers are located by a grid search refined by mean-shift iterations, which are
 * exact fixed-point iterations for the stationary points of both risks.
 */
(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const root = $('lx');
  if (!root) return;

  const TAU = 2 * Math.PI;
  const mapCv = $('lx-map'), v3Cv = $('lx-3d'), stEl = $('lx-st'), leadEl = $('lx-lead'), legEl = $('lx-legend');
  const sel = $('lx-ls'), lrIn = $('lx-lr'), lrOut = $('lx-lrv'), nIn = $('lx-n'), nOut = $('lx-nv');
  const mapC = document.createElement('canvas'), meshC = document.createElement('canvas');

  const NS = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000];
  const COL = { emp: '#3ec9ee', pop: '#f2f1ec', green: '#9bdc4f', bg: '#111111', txt: '#f2f1ec' };
  const SGD_T = 5000, REPEATS = 50, GRID = 81;

  const S = {
    mode: 'conc', key: 'field', nnSeed: 1, dirSeed: 1, fieldSeed: 1, modelSeed: 1, sampleSeed: 1,
    build: 0, job: 0, L: null, yaw: -0.62, pitch: 0.92, parts: [], multiRun: false, mult: 1, raf: 0,
    nn: null, dpr: 1, mw: 300, w3: 300, h3: 300, proj: null, th: null, landFirst: true,
    surf: 'emp', n: 200, md: null, Z: null, empG: null, popMins: [], empMin: null, cloud: [],
  };

  /* ---------------------------------------------------------------- texts */

  const NOTE = {
    nn3: 'Plane through 3 MLPs trained from different seeds (rings). Shading is log loss.',
    nnr: 'Two random filter-normalized directions around one trained MLP (ring). Shading is log loss.',
    rastrigin: 'Rastrigin: about a hundred local minima on a regular lattice. Ring marks the lowest grid point.',
    ackley: 'Ackley: a global funnel covered in ripples. Ring marks the lowest grid point.',
    schwefel: 'Schwefel: the best basin sits far from the next-best ones. Ring marks the lowest grid point.',
    eggholder: 'Eggholder: irregular ridges and uneven minima. Ring marks the lowest grid point.',
    field: 'Random field with a 1/f spectrum plus a weak bowl. Ring marks the lowest grid point.',
  };

  const LEAD = {
    conc:
      'The data \\(Z_1,\\dots,Z_n\\) are drawn from a mixture of three Gaussian clusters, and the loss ' +
      '\\(\\ell(\\theta,z)=1-e^{-\\|\\theta-z\\|^2/2\\sigma^2}\\) makes both risks nonconvex. As \\(n\\) grows, ' +
      'the global minimizer of the empirical risk \\(R_n\\) concentrates around the global minimizer of the ' +
      'population risk \\(R\\). Press <em>Repeat 50 times</em> to see where it typically lands, then increase \\(n\\).',
    sgd:
      'Stochastic gradient descent on \\(R_n\\) uses one point of the fixed sample at each step, with decreasing ' +
      'step sizes, and settles at a minimizer of \\(R_n\\). Online SGD draws a fresh data point at each step, ' +
      'which is SGD on \\(R\\). Click the map or the surface to start both from the same point.',
    land:
      'Gradient descent, momentum and Adam on classic test functions, a random field, or the loss of a small ' +
      'neural network trained in your browser. Click the map or the surface to start the three optimizers.',
  };

  const SW = {
    ring: '<circle cx="9" cy="9" r="5" fill="none" stroke="#f2f1ec" stroke-width="2"/>',
    smallRing: '<circle cx="9" cy="9" r="3.6" fill="none" stroke="#f2f1ec" stroke-width="1.3"/>',
    cross: '<path d="M5 5L13 13M5 13L13 5" stroke="#3ec9ee" stroke-width="2.2" stroke-linecap="round"/>',
    smallCross: '<path d="M6.5 6.5L11.5 11.5M6.5 11.5L11.5 6.5" stroke="#3ec9ee" stroke-width="1.3" stroke-linecap="round"/>',
    dots:
      '<circle cx="6" cy="6.5" r="1.2" fill="#f2f1ec" fill-opacity=".7"/><circle cx="11.5" cy="8" r="1.2" fill="#f2f1ec" fill-opacity=".7"/>' +
      '<circle cx="8" cy="12" r="1.2" fill="#f2f1ec" fill-opacity=".7"/>',
    empPath: '<path d="M2 14C6 12 7 6 13 5" fill="none" stroke="#3ec9ee" stroke-width="1.8"/><circle cx="13" cy="5" r="2.6" fill="#3ec9ee" stroke="#111" stroke-width="1.2"/>',
    popPath: '<path d="M2 14C6 12 7 6 13 5" fill="none" stroke="#f2f1ec" stroke-width="1.8"/><rect x="10.6" y="2.6" width="4.8" height="4.8" fill="#f2f1ec" stroke="#111" stroke-width="1.2"/>',
    limRing: '<circle cx="9" cy="9" r="5" fill="none" stroke="#3ec9ee" stroke-width="1.6"/>',
    gd: '<circle cx="9" cy="9" r="4" fill="#3ec9ee" stroke="#111" stroke-width="1.5"/>',
    mom: '<rect x="5.2" y="5.2" width="7.6" height="7.6" fill="#f2f1ec" stroke="#111" stroke-width="1.5"/>',
    adam: '<path d="M9 4L14 9L9 14L4 9Z" fill="#9bdc4f" stroke="#111" stroke-width="1.5"/>',
  };
  const key = (sw, label) => '<span class="lx-key"><svg class="lx-sw" viewBox="0 0 18 18" aria-hidden="true">' + sw + '</svg>' + label + '</span>';
  const LEGEND = {
    conc:
      key(SW.ring, 'global minimizer of \\(R\\)') + key(SW.smallRing, 'other local minimizers of \\(R\\)') +
      key(SW.cross, 'global minimizer of \\(R_n\\)') + key(SW.smallCross, 'the same, over repeated samples') +
      key(SW.dots, 'data \\(Z_1,\\dots,Z_n\\)'),
    sgd:
      key(SW.ring, 'minimizers of \\(R\\)') + key(SW.empPath, 'SGD on \\(R_n\\)') + key(SW.limRing, 'its limit point') +
      key(SW.popPath, 'online SGD, i.e. on \\(R\\)'),
    land:
      key(SW.gd, 'Gradient descent <span class="lx-val" id="lx-r0">–</span>') +
      key(SW.mom, 'Momentum <span class="lx-val" id="lx-r1">–</span>') +
      key(SW.adam, 'Adam <span class="lx-val" id="lx-r2">–</span>'),
  };

  function typeset(el) {
    const MJ = window.MathJax;
    if (MJ && MJ.typesetPromise) MJ.typesetPromise([el]).catch(() => {});
  }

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
  function status(t){stEl.textContent=t;}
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
  const M=81,MG=new Float64Array(M*M);for(let j=0;j<M;j++)for(let i=0;i<M;i++)MG[j*M+i]=fu(-1+2*i/(M-1),-1+2*j/(M-1));
  const R=hi-lo,h=1e-4,L={nn:false,N,G,M,MG,tf:x=>Math.min(1,Math.max(0,(x-lo)/R)),val:fu,grad:(u,v)=>[fu(u,v),(fu(u+h,v)-fu(u-h,v))/(2*h*R),(fu(u,v+h)-fu(u,v-h))/(2*h*R)],lrA:0.01,momK:1,maxT:1500,spf:4,spfM:4,Hz,marks:[[-1+2*(am%N)/(N-1),-1+2*Math.floor(am/N)/(N-1)]],fmt:x=>(Math.abs(x)>=100?x.toFixed(0):x.toFixed(2)).replace('-','−')};
  L.lrG=1/lip(G.map(x=>(x-lo)/R),N);return L;}

  /* ------------------------------------------------- statistical model (conc, sgd) */

  // Three cluster centres roughly on a triangle around the origin (radius 0.48 to 0.56):
  // with these values R has exactly three local minimizers (checked for seeds 1 to 30).
  function makeModel(seed) {
    const r = rng(seed * 7919 + 17), rot = TAU * r(), mus = [];
    for (let k = 0; k < 3; k++) {
      const ang = rot + (k * TAU) / 3 + 0.3 * (r() - 0.5), rad = 0.48 + 0.08 * r();
      mus.push([rad * Math.cos(ang), rad * Math.sin(ang)]);
    }
    const sig = 0.25, s = 0.15, tau2 = sig * sig + s * s;
    return { mus, ws: [0.46, 0.34, 0.2], sig, s, a: 1 / (2 * sig * sig), tau2, c: (sig * sig) / tau2 };
  }
  // Random starting points in the disc of radius 0.8, where the loss is never flat.
  function randStart() {
    const ang = TAU * Math.random(), rad = 0.8 * Math.sqrt(Math.random());
    return [rad * Math.cos(ang), rad * Math.sin(ang)];
  }
  function popVal(md, u, v) {
    let f = 0;
    for (let k = 0; k < 3; k++) {
      const du = u - md.mus[k][0], dv = v - md.mus[k][1];
      f += md.ws[k] * Math.exp(-(du * du + dv * dv) / (2 * md.tau2));
    }
    return 1 - md.c * f;
  }
  function drawZ(md, r) {
    const x = r(), k = x < md.ws[0] ? 0 : x < md.ws[0] + md.ws[1] ? 1 : 2;
    return [md.mus[k][0] + md.s * gauss(r), md.mus[k][1] + md.s * gauss(r)];
  }
  // The first n points of a seed do not depend on n: increasing n adds points to the sample.
  function sample(md, n, seed) {
    const r = rng(seed * 104729 + 7), Z = new Float64Array(2 * n);
    for (let i = 0; i < n; i++) {
      const z = drawZ(md, r);
      Z[2 * i] = z[0];
      Z[2 * i + 1] = z[1];
    }
    return Z;
  }
  function empVal(md, Z, u, v) {
    const n = Z.length / 2, a = md.a;
    let f = 0;
    for (let i = 0; i < n; i++) {
      const du = u - Z[2 * i], dv = v - Z[2 * i + 1];
      f += Math.exp(-a * (du * du + dv * dv));
    }
    return 1 - f / n;
  }
  // R_n on an N x N grid of [-1,1]^2, using exp(-a|x|^2) = exp(-a x_1^2) exp(-a x_2^2).
  function empGrid(md, Z, N) {
    const n = Z.length / 2, a = md.a, Ex = new Float64Array(N * n), Ey = new Float64Array(N * n), G = new Float64Array(N * N);
    for (let i = 0; i < N; i++) {
      const u = -1 + (2 * i) / (N - 1);
      for (let s = 0; s < n; s++) {
        const d = u - Z[2 * s], e = u - Z[2 * s + 1];
        Ex[i * n + s] = Math.exp(-a * d * d);
        Ey[i * n + s] = Math.exp(-a * e * e);
      }
    }
    for (let j = 0; j < N; j++) {
      const oy = j * n;
      for (let i = 0; i < N; i++) {
        const ox = i * n;
        let f = 0;
        for (let s = 0; s < n; s++) f += Ex[ox + s] * Ey[oy + s];
        G[j * N + i] = 1 - f / n;
      }
    }
    return G;
  }
  function gridOf(f, N) {
    const G = new Float64Array(N * N);
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) G[j * N + i] = f(-1 + (2 * i) / (N - 1), -1 + (2 * j) / (N - 1));
    return G;
  }
  function interp(G, N, u, v) {
    const gi = Math.min(N - 1.000001, Math.max(0, ((u + 1) / 2) * (N - 1))), gj = Math.min(N - 1.000001, Math.max(0, ((v + 1) / 2) * (N - 1)));
    const i0 = Math.floor(gi), j0 = Math.floor(gj), fx = gi - i0, fy = gj - j0, k = j0 * N + i0;
    return (G[k] * (1 - fx) + G[k + 1] * fx) * (1 - fy) + (G[k + N] * (1 - fx) + G[k + N + 1] * fx) * fy;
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
  // Mean shift for R_n: theta <- sum_i w_i Z_i / sum_i w_i, w_i = exp(-a|theta - Z_i|^2).
  function msEmp(md, Z, u, v) {
    const n = Z.length / 2, a = md.a;
    for (let it = 0; it < 400; it++) {
      let sw = 0, su = 0, sv = 0;
      for (let i = 0; i < n; i++) {
        const zu = Z[2 * i], zv = Z[2 * i + 1], du = u - zu, dv = v - zv, w = Math.exp(-a * (du * du + dv * dv));
        sw += w; su += w * zu; sv += w * zv;
      }
      if (!(sw > 1e-300)) break;
      const nu = su / sw, nv = sv / sw, mv = Math.hypot(nu - u, nv - v);
      u = nu; v = nv;
      if (mv < 1e-7) break;
    }
    return [u, v];
  }
  // The same for R (all clusters have the same tau).
  function msPop(md, u, v) {
    for (let it = 0; it < 1000; it++) {
      let sw = 0, su = 0, sv = 0;
      for (let k = 0; k < 3; k++) {
        const du = u - md.mus[k][0], dv = v - md.mus[k][1], w = md.ws[k] * Math.exp(-(du * du + dv * dv) / (2 * md.tau2));
        sw += w; su += w * md.mus[k][0]; sv += w * md.mus[k][1];
      }
      if (!(sw > 1e-300)) break;
      const nu = su / sw, nv = sv / sw, mv = Math.hypot(nu - u, nv - v);
      u = nu; v = nv;
      if (mv < 1e-10) break;
    }
    return [u, v];
  }
  function popMinima(md) {
    const N = 121, G = gridOf((u, v) => popVal(md, u, v), N), out = [];
    for (const c of gridMins(G, N, 12)) {
      const p = msPop(md, c[1], c[2]), f = popVal(md, p[0], p[1]);
      if (!out.some((q) => Math.hypot(q[0] - p[0], q[1] - p[1]) < 1e-3)) out.push([p[0], p[1], f]);
    }
    out.sort((x, y) => x[2] - y[2]);
    return out;
  }
  function empArgmin(md, Z, G, N) {
    let best = null;
    for (const c of gridMins(G, N, 4)) {
      const p = msEmp(md, Z, c[1], c[2]), f = empVal(md, Z, p[0], p[1]);
      if (!best || f < best[2]) best = [p[0], p[1], f];
    }
    return best;
  }
  function nearestPop(q) {
    let b = 0, bd = Infinity;
    S.popMins.forEach((p, i) => {
      const d = Math.hypot(p[0] - q[0], p[1] - q[1]);
      if (d < bd) { bd = d; b = i; }
    });
    return b;
  }
  // Index of the minimizer of R whose basin (for the mean-shift iteration) contains q.
  function basinOf(q) {
    return nearestPop(msPop(S.md, q[0], q[1]));
  }

  /* ------------------------------------------------------------- landscapes */

  function statLand() {
    const md = S.md, N = GRID, emp = S.surf === 'emp';
    const G = emp ? S.empG : gridOf((u, v) => popVal(md, u, v), N);
    let lo = Infinity, hi = -Infinity;
    for (const x of G) { if (x < lo) lo = x; if (x > hi) hi = x; }
    const R = hi - lo || 1;
    return {
      stat: true, N, G, M: N, MG: G, Hz: 0.5, marks: [], mf: [],
      tf: (x) => Math.min(1, Math.max(0, (x - lo) / R)),
      val: emp ? (u, v) => empVal(md, S.Z, u, v) : (u, v) => popVal(md, u, v),
      ival: (u, v) => interp(G, N, u, v),
      fmt: (x) => x.toFixed(3),
    };
  }
  function resample() {
    S.Z = sample(S.md, S.n, S.sampleSeed);
    S.empG = empGrid(S.md, S.Z, GRID);
    S.empMin = empArgmin(S.md, S.Z, S.empG, GRID);
  }
  function statBuild(newData) {
    if (!S.md) { S.md = makeModel(S.modelSeed); S.popMins = popMinima(S.md); }
    if (newData || !S.Z) resample();
    S.L = statLand();
    prep();
    statStatus();
  }
  // Heavy recomputations run after the status line has been painted.
  function soon(f, msg) {
    S.job++;
    status(msg || 'Computing…');
    setTimeout(f, 30);
  }
  function statStatus() {
    if (S.mode === 'conc') {
      const q = S.empMin, g = S.popMins[0];
      if (!q || !g) return;
      const d = Math.hypot(q[0] - g[0], q[1] - g[1]);
      status(
        basinOf(q) === 0
          ? `n = ${S.n}: the global minimizer of Rₙ (cyan cross) is at distance ${d.toFixed(3)} from that of R (large white ring).`
          : `n = ${S.n}: the global minimizer of Rₙ (cyan cross) lies in another basin of R, at distance ${d.toFixed(3)} from the global minimizer of R.`
      );
    } else if (S.mode === 'sgd') {
      status(`n = ${S.n}. Click the map or the surface to start SGD on Rₙ (cyan) and online SGD on R (white) from the same point.`);
    }
  }

  /* --------------------------------------------------------------- drawing */

  function hex(h){const n=parseInt(h.slice(1),16);return[n>>16&255,n>>8&255,n&255];}
  // Figure palette of the slide GIFs: magma (0.12 to 0.90) on a #111111 panel.
  function theme(){const st=['#1a1042','#2d1161','#420f75','#57157e','#6a1c81','#7e2482','#912b81','#a6317d','#ba3878','#cf4070','#e04c67','#ef5d5e','#f7725c','#fc8961','#fea16e','#feb77e','#fecf92'].map(hex),lut=[];
  for(let i=0;i<256;i++){const x=i/255*(st.length-1),k=Math.min(st.length-2,Math.floor(x)),f=x-k;lut.push([0,1,2].map(c=>st[k][c]*(1-f)+st[k+1][c]*f));}
  S.th={lut,line:[255,255,255,0.14]};}
  function layout(){const dpr=Math.min(2,window.devicePixelRatio||1),r1=mapCv.getBoundingClientRect(),r2=v3Cv.getBoundingClientRect();S.dpr=dpr;S.mw=Math.max(60,Math.round(Math.min(r1.width,r1.height)));S.w3=Math.max(60,Math.round(r2.width));S.h3=Math.max(60,Math.round(r2.height));
  mapCv.width=mapC.width=Math.round(S.mw*dpr);mapCv.height=mapC.height=Math.round(S.mw*dpr);v3Cv.width=meshC.width=Math.round(S.w3*dpr);v3Cv.height=meshC.height=Math.round(S.h3*dpr);}
  function prep(){const L=S.L;L.T=Float32Array.from(L.G,L.tf);L.MT=L.MG===L.G?L.T:Float32Array.from(L.MG,L.tf);L.mf=L.marks.map(m=>L.val(m[0],m[1]));L.ordKey='';renderMap();renderMesh();draw();}
  function renderMap(){const L=S.L;if(!L)return;const n=mapC.width,N=L.N,T=L.T,tv=new Float32Array(n*n),c=mapC.getContext('2d'),img=c.createImageData(n,n),d=img.data,{lut,line}=S.th,K=16,la=line[3];
  for(let py=0;py<n;py++){const gj=(1-(py+0.5)/n)*(N-1),j0=Math.min(N-2,Math.floor(gj)),fy=gj-j0;for(let px=0;px<n;px++){const gi=(px+0.5)/n*(N-1),i0=Math.min(N-2,Math.floor(gi)),fx=gi-i0,k=j0*N+i0;tv[py*n+px]=(T[k]*(1-fx)+T[k+1]*fx)*(1-fy)+(T[k+N]*(1-fx)+T[k+N+1]*fx)*fy;}}
  for(let p=0;p<n*n;p++){const t=tv[p],b=Math.floor(t*K),e=(p%n<n-1&&Math.floor(tv[p+1]*K)!==b)||(p+n<n*n&&Math.floor(tv[p+n]*K)!==b),col=lut[Math.min(255,Math.floor(t*255))],o=4*p;for(let ch=0;ch<3;ch++)d[o+ch]=e?col[ch]*(1-la)+line[ch]*la:col[ch];d[o+3]=255;}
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
    c.lineWidth = lw + 2; c.strokeStyle = 'rgba(17,17,17,0.7)'; c.stroke();
    c.lineWidth = lw; c.strokeStyle = col; c.stroke();
  }
  function cross(c, x, y, r, col, lw, alpha) {
    c.globalAlpha = alpha;
    c.beginPath(); c.moveTo(x - r, y - r); c.lineTo(x + r, y + r); c.moveTo(x - r, y + r); c.lineTo(x + r, y - r);
    c.lineWidth = lw + 2; c.strokeStyle = 'rgba(17,17,17,0.75)'; c.stroke();
    c.lineWidth = lw; c.strokeStyle = col; c.stroke();
    c.globalAlpha = 1;
  }
  function overlay(c, mp, onMap) {
    const L = S.L;
    c.lineJoin = 'round'; c.lineCap = 'round';
    if (L.stat) {
      if (onMap && S.surf === 'emp' && S.Z) {
        const n = S.Z.length / 2, stp = Math.max(1, Math.ceil(n / 1500));
        c.fillStyle = n > 600 ? 'rgba(242,241,236,0.3)' : 'rgba(242,241,236,0.5)';
        for (let i = 0; i < n; i += stp) { const s = mp(S.Z[2 * i], S.Z[2 * i + 1], 0); c.fillRect(s[0] - 1, s[1] - 1, 2, 2); }
      }
      S.popMins.forEach((q, i) => { const s = mp(q[0], q[1], L.ival(q[0], q[1])); ring(c, s[0], s[1], i === 0 ? 7 : 4.5, COL.pop, i === 0 ? 2 : 1.3); });
    } else {
      c.lineWidth = 1.5; c.strokeStyle = COL.txt;
      L.marks.forEach((q, i) => { const s = mp(q[0], q[1], L.mf[i]); c.beginPath(); c.arc(s[0], s[1], 6, 0, TAU); c.stroke(); });
    }
    for (const p of S.parts) {
      c.strokeStyle = p.col; c.globalAlpha = p.multi ? 0.6 : 1; c.lineWidth = p.multi ? 1.1 : 1.8;
      c.beginPath();
      p.tr.forEach((q, i) => { const s = mp(q[0], q[1], q[2]); if (i) c.lineTo(s[0], s[1]); else c.moveTo(s[0], s[1]); });
      c.stroke();
    }
    c.globalAlpha = 1;
    for (const p of S.parts) {
      const s = mp(p.u, p.v, p.f);
      shape(c, p.shape, s[0], s[1], p.multi ? 2.6 : 4.2, p.col, COL.bg);
      if (p.lim && !p.online && !p.multi) { const t = mp(p.lim[0], p.lim[1], L.ival(p.lim[0], p.lim[1])); ring(c, t[0], t[1], 7, COL.emp, 1.6); }
    }
    if (L.stat && S.mode === 'conc') {
      for (const q of S.cloud) { const s = mp(q[0], q[1], L.ival(q[0], q[1])); cross(c, s[0], s[1], 3, COL.emp, 1.3, 0.85); }
      if (S.empMin) { const q = S.empMin, s = mp(q[0], q[1], L.ival(q[0], q[1])); cross(c, s[0], s[1], 5.5, COL.emp, 2.2, 1); }
    }
  }
  function draw() {
    const L = S.L;
    if (!L) return;
    const d = S.dpr, w = S.mw;
    let c = mapCv.getContext('2d');
    c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, mapCv.width, mapCv.height); c.drawImage(mapC, 0, 0); c.setTransform(d, 0, 0, d, 0, 0);
    overlay(c, (u, v) => [((u + 1) / 2) * w, ((1 - v) / 2) * w], true);
    c = v3Cv.getContext('2d');
    c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, v3Cv.width, v3Cv.height); c.drawImage(meshC, 0, 0); c.setTransform(d, 0, 0, d, 0, 0);
    const m = cam();
    overlay(c, (u, v, f) => P3(m, u, v, (L.tf(f) - 0.5) * L.Hz + 0.012), false);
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
  function readouts() {
    for (let t = 0; t < 3; t++) {
      const el = $('lx-r' + t);
      if (!el) continue;
      const p = S.mode === 'land' && !S.multiRun && S.parts[t];
      el.textContent = p ? S.L.fmt(p.f) : '–';
    }
  }

  /* ------------------------------------------------------------ SGD (sgd mode) */

  function mkSGD(u, v, online, multi) {
    const f = S.L.ival(u, v);
    return { u, v, t: 0, done: false, multi, online, f, col: online ? COL.pop : COL.emp, shape: online ? 1 : 0, tr: [[u, v, f]], r: rng((Math.random() * 4294967296) >>> 0), lim: null };
  }
  // One step theta <- theta - gamma_t grad l(theta, z), with z a point of the sample (SGD on R_n)
  // or a fresh draw from the mixture (online SGD, i.e. SGD on R); gamma_t = gamma_0 (1 + t/150)^(-0.7).
  function sgdStep(p) {
    const md = S.md, Z = S.Z, n = Z.length / 2, gam = (S.mult * 0.025) / Math.pow(1 + p.t / 150, 0.7);
    let zu, zv;
    if (p.online) { const z = drawZ(md, p.r); zu = z[0]; zv = z[1]; }
    else { const i = Math.min(n - 1, Math.floor(p.r() * n)); zu = Z[2 * i]; zv = Z[2 * i + 1]; }
    const du = p.u - zu, dv = p.v - zv, e = Math.exp(-md.a * (du * du + dv * dv)) / (md.sig * md.sig);
    let su = -gam * e * du, sv = -gam * e * dv;
    const nr = Math.hypot(su, sv);
    if (nr > 0.08) { su *= 0.08 / nr; sv *= 0.08 / nr; }
    p.u = Math.max(-1, Math.min(1, p.u + su));
    p.v = Math.max(-1, Math.min(1, p.v + sv));
    p.t++;
    if (p.t % 4 === 0 || p.t >= SGD_T) { p.f = S.L.ival(p.u, p.v); p.tr.push([p.u, p.v, p.f]); }
    if (p.t >= SGD_T) {
      // Limit point: the minimizer reached by mean shift from the last iterate. If it is far
      // from the last iterate, the run has stalled on a flat region and has no limit point yet.
      const lim = p.online ? msPop(md, p.u, p.v) : msEmp(md, Z, p.u, p.v);
      p.done = true;
      p.lim = Math.hypot(lim[0] - p.u, lim[1] - p.v) > 0.1 ? null : lim;
    }
  }
  function sgdStart(u, v) {
    if (!S.L) return;
    S.multiRun = false;
    S.parts = [mkSGD(u, v, false, false), mkSGD(u, v, true, false)];
    status('Running SGD on Rₙ (cyan) and online SGD on R (white)…');
    go();
  }
  function sgdMany() {
    if (!S.L) return;
    S.multiRun = true;
    S.parts = [];
    for (let k = 0; k < 25; k++) { const q = randStart(); S.parts.push(mkSGD(q[0], q[1], false, true)); }
    status('Running SGD on Rₙ from 25 random points…');
    go();
  }
  // A minimizer of R_n farther than SPUR from every minimizer of R is reported as created by the sample.
  const SPUR = 0.15;
  function nearestPopDist(q) {
    const g = S.popMins[nearestPop(q)];
    return Math.hypot(q[0] - g[0], q[1] - g[1]);
  }
  function sgdReport() {
    if (S.multiRun) {
      const lims = [];
      let stalled = 0;
      for (const p of S.parts) {
        if (!p.lim) { stalled++; continue; }
        if (!lims.some((q) => Math.hypot(q[0] - p.lim[0], q[1] - p.lim[1]) < 0.02)) lims.push(p.lim);
      }
      const ds = lims.map(nearestPopDist), near = ds.filter((d) => d < SPUR), far = ds.length - near.length;
      let txt = `25 runs of SGD on Rₙ (n = ${S.n}) settled at ${lims.length} minimizer${lims.length === 1 ? '' : 's'} of Rₙ`;
      if (near.length) txt += `, ${near.length === lims.length ? 'each' : near.length + ' of them'} within ${Math.max(...near).toFixed(3)} of a minimizer of R (white rings)`;
      if (far) txt += `; ${far} lie${far === 1 ? 's' : ''} far from every minimizer of R (created by the sample)`;
      txt += '.';
      if (stalled) txt += ` ${stalled} run${stalled === 1 ? '' : 's'} stalled where the loss is almost flat.`;
      status(txt);
      return;
    }
    const e = S.parts.find((p) => !p.online), o = S.parts.find((p) => p.online);
    if (!e) return;
    let txt, near = false;
    if (!e.lim) txt = 'SGD on Rₙ (cyan) stalled: far from the data this loss is almost flat, so its gradient nearly vanishes.';
    else {
      const d = nearestPopDist(e.lim);
      near = d < SPUR;
      txt = near
        ? `SGD on Rₙ (cyan) settles at a minimizer of Rₙ (cyan ring), at distance ${d.toFixed(3)} from the nearest minimizer of R.`
        : 'SGD on Rₙ (cyan) settles at a minimizer of Rₙ (cyan ring) that is far from every minimizer of R: a local minimum created by the sample.';
    }
    if (o) {
      if (!o.lim) txt += e.lim ? ' Online SGD (white) stalled.' : ' Online SGD (white) stalled too.';
      else if (near && nearestPop(o.lim) === nearestPop(e.lim)) txt += ' Online SGD (white) heads to that minimizer of R.';
      else txt += ' Online SGD (white) heads to ' + (near ? 'another' : 'a') + ' minimizer of R.';
    }
    status(txt);
  }

  /* ------------------------------------------- repeated samples (conc mode) */

  function repeat() {
    if (S.mode !== 'conc' || !S.md) return;
    const job = ++S.job, md = S.md, n = S.n, base = (Math.random() * 1e6) | 0;
    S.cloud = [];
    let k = 0;
    const tick = () => {
      if (job !== S.job) return;
      const t0 = performance.now();
      do {
        const Z = sample(md, n, base + 7919 * k), G = empGrid(md, Z, 41);
        S.cloud.push(empArgmin(md, Z, G, 41));
        k++;
      } while (k < REPEATS && performance.now() - t0 < 40);
      draw();
      if (k < REPEATS) { status(`Drawing ${REPEATS} independent samples of size ${n}… ${k}/${REPEATS}`); setTimeout(tick, 0); }
      else cloudStats();
    };
    status(`Drawing ${REPEATS} independent samples of size ${n}…`);
    setTimeout(tick, 30);
  }
  function cloudStats() {
    const g = S.popMins[0], ds = S.cloud.map((q) => Math.hypot(q[0] - g[0], q[1] - g[1])).sort((x, y) => x - y);
    const other = S.cloud.filter((q) => basinOf(q) !== 0).length;
    const med = ds[Math.floor(ds.length / 2)], q90 = ds[Math.floor(0.9 * (ds.length - 1))];
    status(
      `${REPEATS} samples of size ${S.n}: the global minimizer of Rₙ is at median distance ${med.toFixed(3)} from that of R, and within ${q90.toFixed(3)} for 90% of the samples` +
        (other ? `; ${other} of them fell in another basin of R.` : '.')
    );
  }

  /* ------------------------------------------------------------- animation */

  function go(){if(!S.raf)S.raf=requestAnimationFrame(tick);}
  function tick() {
    S.raf = 0;
    const L = S.L;
    if (!L) return;
    const sgd = S.mode === 'sgd', spf = sgd ? (S.multiRun ? 20 : 30) : S.multiRun ? L.spfM : L.spf;
    let act = false;
    for (const p of S.parts) {
      for (let k = 0; k < spf && !p.done; k++) (sgd ? sgdStep : step)(p);
      if (!p.done) act = true;
    }
    draw();
    readouts();
    if (act) S.raf = requestAnimationFrame(tick);
    else finish();
  }
  function finish() {
    if (!S.parts.length || !S.L) return;
    if (S.mode === 'sgd') { sgdReport(); return; }
    if (!S.multiRun) { status(S.L.note); return; }
    const c = [];
    for (const p of S.parts) if (!c.some((q) => Math.hypot(q.u - p.u, q.v - p.v) < 0.03)) c.push(p);
    status(`25 gradient-descent runs ended in ${c.length} different minim${c.length === 1 ? 'um' : 'a'}${S.L.nn ? ' of this slice' : ''}. Best value ${S.L.fmt(Math.min(...S.parts.map((p) => p.f)))}.`);
  }
  function stop() {
    if (S.raf) { cancelAnimationFrame(S.raf); S.raf = 0; }
    S.parts = [];
    S.multiRun = false;
  }

  /* ----------------------------------------------------------- building */

  async function build() {
    const id = ++S.build;
    S.job++;
    stop();
    readouts();
    if (S.mode !== 'land') { statBuild(false); return; }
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
    L.note = NOTE[k];
    S.L = L;
    prep();
    status(L.note);
    if (S.landFirst) { S.landFirst = false; trio(-0.2, -0.2); }
  }

  function setMode(m) {
    S.mode = m;
    root.querySelectorAll('.lx-mode').forEach((b) => { const on = b.dataset.mode === m; b.classList.toggle('is-active', on); b.setAttribute('aria-selected', on ? 'true' : 'false'); });
    root.querySelectorAll('[data-modes]').forEach((el) => { el.hidden = !el.dataset.modes.split(' ').includes(m); });
    leadEl.innerHTML = LEAD[m];
    legEl.innerHTML = LEGEND[m];
    typeset(leadEl);
    typeset(legEl);
    mapCv.style.cursor = m === 'conc' ? 'default' : 'crosshair';
    S.cloud = [];
    build();
  }

  /* ------------------------------------------------------------ controls */

  root.querySelectorAll('.lx-mode').forEach((b) => b.addEventListener('click', () => { if (b.dataset.mode !== S.mode) setMode(b.dataset.mode); }));
  root.querySelectorAll('.lx-surf').forEach((b) =>
    b.addEventListener('click', () => {
      if (b.dataset.surf === S.surf || !S.md) return;
      S.surf = b.dataset.surf;
      root.querySelectorAll('.lx-surf').forEach((x) => x.classList.toggle('is-active', x === b));
      S.L = statLand();
      for (const p of S.parts) { p.tr.forEach((q) => { q[2] = S.L.ival(q[0], q[1]); }); p.f = S.L.ival(p.u, p.v); }
      prep();
    })
  );
  const showN = () => { nOut.textContent = 'n = ' + NS[+nIn.value]; };
  nIn.addEventListener('input', showN);
  nIn.addEventListener('change', () => {
    S.n = NS[+nIn.value];
    showN();
    soon(() => { stop(); S.cloud = []; statBuild(true); });
  });
  lrIn.addEventListener('input',()=>{S.mult=Math.pow(2,+lrIn.value);lrOut.textContent='×'+(+S.mult.toPrecision(2));});
  $('lx-sample').addEventListener('click', () => { S.sampleSeed++; soon(() => { stop(); S.cloud = []; statBuild(true); }); });
  $('lx-model').addEventListener('click', () => {
    S.modelSeed++;
    soon(() => { stop(); S.cloud = []; S.md = makeModel(S.modelSeed); S.popMins = popMinima(S.md); statBuild(true); });
  });
  $('lx-repeat').addEventListener('click', repeat);
  $('lx-one').addEventListener('click', () => {
    if (S.mode === 'sgd') { const q = randStart(); sgdStart(q[0], q[1]); }
    else if (S.mode === 'land') trio(1.8 * Math.random() - 0.9, 1.8 * Math.random() - 0.9);
  });
  $('lx-many').addEventListener('click', () => { if (S.mode === 'sgd') sgdMany(); else if (S.mode === 'land') many(); });
  $('lx-clr').addEventListener('click', () => { stop(); readouts(); draw(); if (S.mode === 'land' && S.L) status(S.L.note); else statStatus(); });
  $('lx-seed').addEventListener('click', () => { if (S.key === 'nn3') S.nnSeed++; else if (S.key === 'nnr') S.dirSeed++; else S.fieldSeed++; build(); });
  sel.addEventListener('change', () => { S.key = sel.value; build(); });

  function startAt(u, v) { if (S.mode === 'sgd') sgdStart(u, v); else if (S.mode === 'land') trio(u, v); }
  mapCv.addEventListener('click', (e) => {
    const r = mapCv.getBoundingClientRect(), cl = (x) => Math.max(-1, Math.min(1, x));
    startAt(cl(((e.clientX - r.left) / r.width) * 2 - 1), cl(1 - ((e.clientY - r.top) / r.height) * 2));
  });
  let drag=null,rq=0;const req3=()=>{if(!rq)rq=requestAnimationFrame(()=>{rq=0;renderMesh(true);draw();});};
  v3Cv.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY,yaw:S.yaw,pitch:S.pitch,moved:0};v3Cv.setPointerCapture(e.pointerId);v3Cv.style.cursor='grabbing';});
  v3Cv.addEventListener('pointermove',e=>{if(!drag)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;drag.moved=Math.max(drag.moved,Math.hypot(dx,dy));if(drag.moved<4)return;S.yaw=drag.yaw+dx*0.008;S.pitch=Math.max(0.3,Math.min(1.45,drag.pitch+dy*0.006));req3();});
  v3Cv.addEventListener('pointerup',e=>{if(!drag)return;const d=drag;drag=null;v3Cv.style.cursor='grab';if(rq){cancelAnimationFrame(rq);rq=0;}if(d.moved<4)pick(e);else{renderMesh();draw();}});
  v3Cv.addEventListener('pointercancel',()=>{if(drag){drag=null;v3Cv.style.cursor='grab';renderMesh();draw();}});
  function pick(e){if(!S.L||!S.proj)return;const r=v3Cv.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top,{X,Y,Z,M}=S.proj;let b=-1,bz=Infinity;for(let k=0;k<X.length;k++){const dx=X[k]-x,dy=Y[k]-y;if(dx*dx+dy*dy<64&&Z[k]<bz){bz=Z[k];b=k;}}if(b>=0)startAt(-1+2*(b%M)/(M-1),-1+2*Math.floor(b/M)/(M-1));}

  const refresh=()=>{layout();if(S.L){renderMap();renderMesh();draw();}};
  const ro=new ResizeObserver(refresh);ro.observe(v3Cv.parentElement);ro.observe(mapCv.parentElement);
  if (window.MathJax && window.MathJax.startup && window.MathJax.startup.promise) window.MathJax.startup.promise.then(() => { typeset(leadEl); typeset(legEl); });

  theme();
  layout();
  showN();
  setMode('conc');
})();
