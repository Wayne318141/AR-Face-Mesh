const video=document.querySelector('#camera'), canvas=document.querySelector('#overlay'), ctx=canvas.getContext('2d');
const startButton=document.querySelector('#start'), stopButton=document.querySelector('#stop'), look=document.querySelector('#look');
const statusEl=document.querySelector('#status'), placeholder=document.querySelector('#placeholder');
const texture=new Image(); texture.src='./assets/face_texture.jpg';
let landmarker, sourceLandmarks, stream, raf=0, busy=false, previousTime=-1;

function status(text){statusEl.textContent=text}
function resize(){const r=video.getBoundingClientRect();const d=Math.min(devicePixelRatio||1,2);canvas.width=Math.round(r.width*d);canvas.height=Math.round(r.height*d)}
if('ResizeObserver' in window)new ResizeObserver(resize).observe(video);else window.addEventListener('resize',resize);
resize();

async function loadModel(){
  status('載入臉部追蹤模型…');
  const sources=[
    {module:'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22/vision_bundle.mjs',wasm:'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22/wasm'},
    {module:'https://unpkg.com/@mediapipe/tasks-vision@0.10.22/vision_bundle.mjs',wasm:'https://unpkg.com/@mediapipe/tasks-vision@0.10.22/wasm'}
  ];
  let FaceLandmarker, vision, lastLoadError;
  for(const source of sources){
    try{
      const api=await import(source.module);
      vision=await api.FilesetResolver.forVisionTasks(source.wasm);
      FaceLandmarker=api.FaceLandmarker;
      break;
    }catch(error){
      lastLoadError=error;
      console.warn(`Face Mesh CDN 載入失敗：${source.module}`,error);
    }
  }
  if(!FaceLandmarker||!vision)throw new Error(`Face Mesh 程式庫無法從 jsDelivr 或 unpkg 載入：${lastLoadError?.message||lastLoadError||'未知錯誤'}`);
  const options={runningMode:'VIDEO',numFaces:1,outputFaceBlendshapes:false};
  try{
    landmarker=await FaceLandmarker.createFromOptions(vision,{...options,baseOptions:{modelAssetPath:'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',delegate:'GPU'}});
  }catch(gpuError){
    landmarker=await FaceLandmarker.createFromOptions(vision,{...options,baseOptions:{modelAssetPath:'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',delegate:'CPU'}});
  }
  try{
    await texture.decode();
    await landmarker.setOptions({runningMode:'IMAGE'});
    const detected=landmarker.detect(texture);
    sourceLandmarks=detected.faceLandmarks?.[0]||null;
  }catch(textureError){
    sourceLandmarks=null;
    console.warn('無法分析提供的臉部貼圖，法國三色面具仍可使用。',textureError);
  }finally{
    await landmarker.setOptions({runningMode:'VIDEO'});
  }
}
function describeError(error){
  const name=error?.name||'';
  if(name==='NotAllowedError'||name==='PermissionDeniedError')return 'Safari 未授權相機。請在此網站設定中允許相機後重新整理。';
  if(name==='NotFoundError'||name==='DevicesNotFoundError')return '找不到可用的相機。';
  if(name==='NotReadableError'||name==='TrackStartError')return '相機目前無法讀取，可能正被其他 App 使用；請關閉其他相機 App 後再試。';
  if(name==='OverconstrainedError')return '前鏡頭不支援要求的影像設定，請重新載入頁面再試。';
  if(name==='SecurityError')return '瀏覽器因安全設定阻擋相機。請在 Safari 的 HTTPS 網頁開啟並允許相機。';
  if(name==='AbortError')return '相機啟動被中斷，請再試一次。';
  return error?.message||String(error)||'未知錯誤';
}
async function begin(){
  startButton.disabled=true;
  status('正在請求相機權限…');
  try{
    if(!window.isSecureContext)throw new Error('目前不是安全的 HTTPS 網頁，請使用 GitHub Pages 的 https:// 網址。');
    if(!navigator.mediaDevices?.getUserMedia)throw new Error('請使用 HTTPS 網址，並確認瀏覽器支援相機。');
    stream=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:'user',width:{ideal:1280},height:{ideal:960}}});
    video.muted=true;video.playsInline=true;video.autoplay=true;
    video.setAttribute('playsinline','');video.setAttribute('webkit-playsinline','');
    video.srcObject=stream;
    try{await video.play()}catch(playError){throw new Error(`相機已授權，但 Safari 無法播放即時影像：${describeError(playError)}`)}
    resize();placeholder.hidden=true;stopButton.disabled=false;
    status('攝影機已啟動，正在載入 Face Mesh…');
    try{
      if(!landmarker)await loadModel();
      status('攝影機已啟動，正在尋找臉部…');loop();
    }catch(modelError){
      status(`攝影機已啟動，但 Face Mesh 載入失敗：${describeError(modelError)}`);
    }
  }catch(e){
    stream?.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;
    placeholder.hidden=false;stopButton.disabled=true;startButton.disabled=false;
    status(`相機啟動失敗：${describeError(e)}`);
  }
}
function stopStream(){cancelAnimationFrame(raf);stream?.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;ctx.clearRect(0,0,canvas.width,canvas.height);placeholder.hidden=false;stopButton.disabled=true;startButton.disabled=false;status('尚未啟動')}
function loop(){raf=requestAnimationFrame(loop);if(!landmarker||video.readyState<2||busy||video.currentTime===previousTime)return;previousTime=video.currentTime;busy=true;try{const result=landmarker.detectForVideo(video,performance.now());draw(result.faceLandmarks?.[0])}catch(e){status('臉部追蹤中斷')}finally{busy=false}}

// Delaunay triangulation over facial landmarks, then affine-warp the supplied
// frontal face image onto each live triangle. The flag mode colors those same
// tracked triangles in the three French tricolor bands.
function triangulate(points){
  const pts=points.map(p=>({x:p.x,y:p.y})), n=pts.length;let minX=Infinity,minY=Infinity,maxX=-Infinity,maxY=-Infinity;
  for(const p of pts){minX=Math.min(minX,p.x);minY=Math.min(minY,p.y);maxX=Math.max(maxX,p.x);maxY=Math.max(maxY,p.y)}
  const d=Math.max(maxX-minX,maxY-minY)||1,cx=(minX+maxX)/2,cy=(minY+maxY)/2;
  pts.push({x:cx-20*d,y:cy-10*d},{x:cx,y:cy+20*d},{x:cx+20*d,y:cy-10*d});let tris=[[n,n+1,n+2]];
  const circum=(a,b,c)=>{const A=b.x-a.x,B=b.y-a.y,C=c.x-a.x,D=c.y-a.y,E=A*(a.x+b.x)+B*(a.y+b.y),F=C*(a.x+c.x)+D*(a.y+c.y),G=2*(A*(c.y-b.y)-B*(c.x-b.x));if(Math.abs(G)<1e-12)return null;const x=(D*E-B*F)/G,y=(A*F-C*E)/G;return{x,y,r2:(x-a.x)**2+(y-a.y)**2}};
  for(let i=0;i<n;i++){const bad=[];for(let t=0;t<tris.length;t++){const cc=circum(pts[tris[t][0]],pts[tris[t][1]],pts[tris[t][2]]);if(cc&&(pts[i].x-cc.x)**2+(pts[i].y-cc.y)**2<=cc.r2+1e-9)bad.push(t)}const edges=[];for(const k of bad){const tri=tris[k];for(let j=0;j<3;j++){const a=tri[j],b=tri[(j+1)%3],rev=edges.findIndex(e=>e[0]===b&&e[1]===a);if(rev>=0)edges.splice(rev,1);else edges.push([a,b])}}for(let k=bad.length-1;k>=0;k--)tris.splice(bad[k],1);for(const e of edges)tris.push([e[0],e[1],i])}
  return tris.filter(t=>t.every(i=>i<n));
}
function affineTriangle(src,dst,draw){
  const [s0,s1,s2]=src,[d0,d1,d2]=dst;const den=s0.x*(s1.y-s2.y)+s1.x*(s2.y-s0.y)+s2.x*(s0.y-s1.y);if(Math.abs(den)<1e-9)return;
  const a=(d0.x*(s1.y-s2.y)+d1.x*(s2.y-s0.y)+d2.x*(s0.y-s1.y))/den;
  const c=(d0.x*(s2.x-s1.x)+d1.x*(s0.x-s2.x)+d2.x*(s1.x-s0.x))/den;
  const e=(d0.x*(s1.x*s2.y-s2.x*s1.y)+d1.x*(s2.x*s0.y-s0.x*s2.y)+d2.x*(s0.x*s1.y-s1.x*s0.y))/den;
  const b=(d0.y*(s1.y-s2.y)+d1.y*(s2.y-s0.y)+d2.y*(s0.y-s1.y))/den;
  const d=(d0.y*(s2.x-s1.x)+d1.y*(s0.x-s2.x)+d2.y*(s1.x-s0.x))/den;
  const f=(d0.y*(s1.x*s2.y-s2.x*s1.y)+d1.y*(s2.x*s0.y-s0.x*s2.y)+d2.y*(s0.x*s1.y-s1.x*s0.y))/den;
  ctx.save();ctx.beginPath();ctx.moveTo(d0.x,d0.y);ctx.lineTo(d1.x,d1.y);ctx.lineTo(d2.x,d2.y);ctx.closePath();ctx.clip();ctx.setTransform(a,b,c,d,e,f);draw();ctx.restore();
}
function draw(lm){
  ctx.clearRect(0,0,canvas.width,canvas.height);if(!lm){status('正在尋找臉部…');return}status('臉部追蹤中');
  const w=canvas.width,h=canvas.height;
  const target=lm.slice(0,468).map(p=>({x:p.x*w,y:p.y*h}));const tris=triangulate(lm.slice(0,468));
  const flag=look.value==='flag';
  const minX=Math.min(...target.map(p=>p.x)),maxX=Math.max(...target.map(p=>p.x));
  const source=sourceLandmarks?.slice(0,468).map(p=>({x:p.x*texture.naturalWidth,y:p.y*texture.naturalHeight}));
  for(const tri of tris){const t=tri.map(i=>target[i]);if(flag){const x=(t[0].x+t[1].x+t[2].x)/3;const u=(x-minX)/Math.max(maxX-minX,1);ctx.fillStyle=u<1/3?'#183c9e':u<2/3?'#f5f2e9':'#df2638';ctx.beginPath();ctx.moveTo(t[0].x,t[0].y);ctx.lineTo(t[1].x,t[1].y);ctx.lineTo(t[2].x,t[2].y);ctx.closePath();ctx.fill();}else if(source&&texture.complete&&texture.naturalWidth){affineTriangle(tri.map(i=>source[i]),t,()=>ctx.drawImage(texture,0,0))}}
}
startButton.addEventListener('click',begin);stopButton.addEventListener('click',stopStream);look.addEventListener('change',()=>{if(stream)status('樣式已切換')});window.addEventListener('pagehide',stopStream);
