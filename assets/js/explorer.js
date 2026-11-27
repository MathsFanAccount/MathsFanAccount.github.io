/*
 * Interactive illustration of the home page (_includes/research.liquid).
 *
 * Same drawing as the GIFs of the Forum MAPI3-SID talk: contour map and low-poly 3D surface,
 * magma palette, blue for the empirical risk J_n and white for the population risk J.
 *  - "conc": global minimizers of J_n for 50 independent samples, against the minimizers of J;
 *  - "sgd":  stochastic gradient descent on J_n, against the minimizers of J;
 *  - "land": gradient descent, momentum and Adam on test functions, a random field, or the
 *            loss of a small MLP trained in the browser.
 *
 * Model of "conc" and "sgd": the loss of a data point z is l(theta, z) = J(theta) + xi(theta, z),
 * where xi(theta, z) = sum_k c_k (a_k cos(w_k . theta) + b_k sin(w_k . theta)) and (a_k, b_k) are
 * the Gaussian coordinates of z (mean 0, standard deviation sigma). So E l(theta, Z) = J(theta),
 * and J_n = J + (1/n) sum_i xi(., Z_i), whose random part has standard deviation sigma / sqrt(n).
 * J is rescaled so that its median over the square is 1 above its minimum.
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

  const NS = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000];
  const COL = { emp: '#3ec9ee', pop: '#f2f1ec', green: '#9bdc4f', dark: '#111111' };
  const CLOUD = 50, RUNS = 12, SGD_T = 2500, GRID = 81, MESH = 41, CGRID = 61, K = 40;
  // Standard deviation of the random part of one data point, for each population risk.
  const SIGMA = { circle: 2.5, wells: 1, field: 0.5 };

  const S = {
    mode: 'conc', key: 'field', nnSeed: 1, dirSeed: 1, fieldSeed: 1,
    fk: { conc: 'circle', sgd: 'field' }, nm: { conc: 50, sgd: 50 }, fseed: 1, dseed: 1,
    build: 0, job: 0, L: null, yaw: -0.72, pitch: 0.555, parts: [], multiRun: false, mult: 1, raf: 0,
    nn: null, dpr: 1, mw: 300, w3: 300, h3: 300, proj: null, th: null, landFirst: true,
    F: null, cn: null, cloud: [], coef: null, playing: false, playTimer: 0,
  };

  const LEAD = {
    conc:
      'Each blue cross is the lowest point of \\(J_n\\), the risk computed from \\(n\\) random data points, for 50 ' +
      'independent draws of the data. White marks where the true risk \\(J\\) is lowest. Increase \\(n\\): the crosses ' +
      'gather around it.',
    sgd:
      'Stochastic gradient descent goes down \\(J_n\\) using one data point at a time. Each blue path starts at a small ' +
      'circle and ends at a dot, close to a minimizer of \\(J\\) (white circles).',
    land:
      'The same picture on classic test functions, a random field or the loss of a small neural network trained in your ' +
      'browser. Click to drop gradient descent (blue), momentum (white) and Adam (green).',
  };
  const NOTE = {
    nn3: 'Plane through 3 networks trained from different seeds (rings).',
    nnr: 'Two random directions around one trained network (ring).',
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
    // A circular valley: J is lowest on the whole circle of radius 0.5.
    if (kind === 'circle') return { J: (u, v) => { const d = Math.hypot(u, v) - 0.5; return 1 - Math.exp(-(d * d) / 0.0968); }, circle: 0.5 };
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
  function makeField(kind, seed) {
    const P = popRisk(kind, seed), G0 = gridOf(P.J, 121), srt = Float64Array.from(G0).sort();
    const lo = srt[0], sc = srt[Math.floor(srt.length / 2)] - lo || 1;
    const J = (u, v) => (P.J(u, v) - lo) / sc;
    // Frequencies w_k of the random part (|w_k| from 4 to 20) and weights c_k ~ |w_k|^(-0.3),
    // normalized so that sum_k c_k^2 = 1.
    const r = rng(seed * 104729 + 11), om = [];
    let q = 0;
    for (let k = 0; k < K; k++) {
      const m = 4 * Math.pow(10, 0.7 * r()), a = TAU * r(), c = Math.pow(m, -0.3);
      om.push([m * Math.cos(a), m * Math.sin(a), c]);
      q += c * c;
    }
    for (const w of om) w[2] /= Math.sqrt(q);
    const F = { kind, seed, J, circle: P.circle || 0, om, sig: SIGMA[kind] };
    F.JG = gridOf(J, GRID); F.JM = gridOf(J, MESH); F.JC = gridOf(J, CGRID);
    F.T = {}; F.T[GRID] = trig(om, GRID); F.T[MESH] = trig(om, MESH); F.T[CGRID] = trig(om, CGRID);
    F.lr = 0.5 / lip(F.JG, GRID);
    F.mins = F.circle ? [] : jMinima(F);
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
    for (let it = 0; it < 400; it++) {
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
      if (mv < 1e-9) break;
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
  // Local minimizers of J inside the square, lowest first.
  function jMinima(F) {
    const N = 161, G = gridOf(F.J, N), out = [], g = (u, v) => jGrad(F, u, v);
    for (const c of gridMins(G, N, 60)) {
      const p = refine(F.J, g, c[1], c[2]);
      if (Math.abs(p[0]) > 0.97 || Math.abs(p[1]) > 0.97) continue;
      if (!out.some((q) => Math.hypot(q[0] - p[0], q[1] - p[1]) < 0.01)) out.push(p);
    }
    out.sort((x, y) => x[2] - y[2]);
    return out;
  }
  function argminFrom(G, N, f, g) {
    let best = null;
    for (const c of gridMins(G, N, 4)) { const p = refine(f, g, c[1], c[2]); if (!best || p[2] < best[2]) best = p; }
    return best;
  }
  // Distance to the set of global minimizers of J, and to the nearest local minimizer of J.
  function distSet(F, q) {
    if (F.circle) return Math.abs(Math.hypot(q[0], q[1]) - F.circle);
    const g = F.mins[0];
    return Math.hypot(q[0] - g[0], q[1] - g[1]);
  }
  function distMins(F, q) {
    if (F.circle) return Math.abs(Math.hypot(q[0], q[1]) - F.circle);
    let d = Infinity;
    for (const m of F.mins) d = Math.min(d, Math.hypot(q[0] - m[0], q[1] - m[1]));
    return d;
  }

  /* --------------------------------------------------------------- drawing */

  function interp(G, N, u, v) {
    const gi = Math.min(N - 1.000001, Math.max(0, ((u + 1) / 2) * (N - 1))), gj = Math.min(N - 1.000001, Math.max(0, ((v + 1) / 2) * (N - 1)));
    const i0 = Math.floor(gi), j0 = Math.floor(gj), fx = gi - i0, fy = gj - j0, k = j0 * N + i0;
    return (G[k] * (1 - fx) + G[k + 1] * fx) * (1 - fy) + (G[k + N] * (1 - fx) + G[k + N + 1] * fx) * fy;
  }
  // Surface of J_n: map on the GRID x GRID grid, low-poly mesh on MESH x MESH; colours from the
  // minimum to the 97th percentile, so that a few high corners do not wash out the rest.
  function setSurface(G, MG) {
    const srt = Float64Array.from(G).sort(), lo = srt[0], hi = srt[Math.floor(0.97 * (srt.length - 1))], R = hi - lo || 1;
    S.L = {
      stat: true, N: GRID, G, M: MESH, MG, Hz: 0.45, marks: [],
      tf: (x) => Math.min(1, Math.max(0, (x - lo) / R)),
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
        for (let k = 0; k <= 120; k++) {
          const t = (k / 120) * TAU, x = F.circle * Math.cos(t), y = F.circle * Math.sin(t), s = mp(x, y, L.ival(x, y));
          if (k) c.lineTo(s[0], s[1]); else c.moveTo(s[0], s[1]);
        }
        c.lineWidth = 4.5; c.strokeStyle = 'rgba(17,17,17,0.55)'; c.stroke();
        c.lineWidth = 2.5; c.strokeStyle = COL.pop; c.stroke();
      }
      F.mins.forEach((q, i) => {
        const s = mp(q[0], q[1], L.ival(q[0], q[1]));
        if (S.mode === 'sgd') ring(c, s[0], s[1], 6.5, COL.pop, 1.8);
        else if (i === 0) ring(c, s[0], s[1], 8, COL.pop, 2.2);
        else disc(c, s[0], s[1], 3, COL.pop);
      });
    } else {
      c.lineWidth = 1.5; c.strokeStyle = COL.pop;
      L.marks.forEach((q, i) => { const s = mp(q[0], q[1], L.mf[i]); c.beginPath(); c.arc(s[0], s[1], 6, 0, TAU); c.stroke(); });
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
    if (L.stat && S.mode === 'conc') for (const q of S.cloud) { const s = mp(q[0], q[1], L.ival(q[0], q[1])); cross(c, s[0], s[1], 4.2, COL.emp, 1.9); }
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

  // Standard normal vectors of the 50 samples, kept when n changes: the random part of J_n is
  // sigma g / sqrt(n), which has exactly the law of (1/n) sum_i xi(., Z_i), so each cross
  // moves continuously when n grows.
  function cloudNormals() {
    const r = rng(S.dseed * 7919 + 5), cn = [];
    for (let s = 0; s < CLOUD; s++) {
      const a = new Float64Array(K), b = new Float64Array(K);
      for (let k = 0; k < K; k++) { a[k] = gauss(r); b[k] = gauss(r); }
      cn.push([a, b]);
    }
    return cn;
  }
  function concCompute() {
    const F = S.F, n = S.nm.conc, f = F.sig / Math.sqrt(n), sc = (x) => x.map((t) => t * f);
    S.cloud = S.cn.map(([ga, gb]) => {
      const a = sc(ga), b = sc(gb), G = jnGrid(F, CGRID, a, b);
      return argminFrom(G, CGRID, (u, v) => jnVal(F, a, b, u, v), (u, v) => jnGrad(F, a, b, u, v));
    });
    const a0 = sc(S.cn[0][0]), b0 = sc(S.cn[0][1]);
    setSurface(jnGrid(F, GRID, a0, b0), jnGrid(F, MESH, a0, b0));
    const ds = S.cloud.map((q) => distSet(F, q)).sort((x, y) => x - y);
    status(`n = ${n}. Median distance from a cross to the white ${F.circle ? 'curve' : 'circle'}: ${ds[Math.floor(ds.length / 2)].toFixed(3)}.`);
  }
  function stopPlay() {
    if (S.playTimer) clearTimeout(S.playTimer);
    S.playTimer = 0; S.playing = false;
    playBtn.textContent = 'Play';
  }
  // Play: n = 10, 20, 50, ..., 5000, about one second each, as in the GIFs of the talk.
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
    setSurface(jnGrid(S.F, GRID, c.ma, c.mb), jnGrid(S.F, MESH, c.ma, c.mb));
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
      if (S.mode === 'conc') { if (!S.cn) S.cn = cloudNormals(); S.parts = []; concCompute(); }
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
    L.note = NOTE[k];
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
    if (m !== 'land') { fieldSel.value = S.fk[m]; nIn.value = NS.indexOf(S.nm[m]); showN(); }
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
  $('lx-data').addEventListener('click', () => { S.dseed++; S.cn = null; build(); });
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
