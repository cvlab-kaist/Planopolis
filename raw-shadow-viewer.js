// Instant shadow masks from the original saved ray-cast samples.
export async function mountShadowViewer(root, url) {
  const response = await fetch(url); if (!response.ok) throw Error('Could not load saved shadow metadata.');
  const meta = await response.json();
  root.innerHTML = `<h3>Shadows over time</h3><p>Saved 10-minute samples, 08:00–16:00 local solar time. These maps show sun visibility on the topmost visible surfaces.</p>
  <div class="shadow-top"><div><div class="shadow-toolbar"><div class="teaser-transport"><button type="button" data-shadow-play>Play</button><button type="button" data-shadow-replay>Replay</button></div><label>Season <select data-shadow-season></select></label><label>Display <select data-shadow-mode><option value="mask">Shadow mask</option><option value="semantic">Semantics + shadows</option></select></label></div><div class="shadow-timebar"><input class="raw-time-range" data-shadow-time type="range" min="0" max="48" value="0" step="1" aria-label="Sun time"><output data-shadow-clock>08:00</output></div><p class="shadow-meta"><span data-shadow-elevation></span><span data-shadow-frame></span></p></div><svg class="shadow-compass" viewBox="0 0 100 100" role="img" aria-label="Sun direction and elevation"><circle cx="50" cy="50" r="34" fill="none" stroke="#d8d0df"/><path d="M16 50h68M50 16v68" fill="none" stroke="#e8e3ed"/><text x="50" y="10" text-anchor="middle">N</text><text x="96" y="54" text-anchor="middle">E</text><text x="50" y="98" text-anchor="middle">S</text><text x="4" y="54" text-anchor="middle">W</text><line data-sun-line x1="50" y1="50" x2="50" y2="50" stroke="#E97132" stroke-width="1.5"/><circle data-sun-dot cx="50" cy="50" r="4" fill="#E97132"/></svg></div>
  <div class="shadow-legend"><span><i class="shadow-lit"></i>Sunlit</span><span><i class="shadow-dark"></i>Shadow</span><span>Surface outlines</span></div><div class="raw-compare shadow-maps"></div><p data-shadow-status class="raw-status" role="status">Loading saved shadow samples…</p><div class="raw-links shadow-downloads"></div>`;
  const $ = selector => root.querySelector(selector);
  const [height,width] = meta.native_grid, rowBytes=meta.packed_row_bytes;
  let index=0,season='winter',mode='mask',playing=false,busy=true,inView=false,last=performance.now(),raf=0,disposed=false;
  const states=[];
  const timeText = value => {const minute=Math.round(value*60);return `${String(Math.floor(minute/60)).padStart(2,'0')}:${String(minute%60).padStart(2,'0')}`;};
  const loadImage = src => new Promise((resolve,reject) => {const image=new Image();image.onload=()=>resolve(image);image.onerror=()=>reject(Error('Could not load '+src));image.src=src;});
  const readData = async src => {const r=await fetch(src);if(!r.ok)throw Error('Could not load '+src);return new Uint8Array(await r.arrayBuffer());};
  for (const item of meta.seasons) {const option=document.createElement('option');option.value=item.id;option.textContent=item.label;$('[data-shadow-season]').append(option);}
  for (const item of meta.cases) {
    const figure=document.createElement('figure'),canvas=document.createElement('canvas'),caption=document.createElement('figcaption');
    canvas.width=width;canvas.height=height;canvas.setAttribute('role','img');canvas.setAttribute('aria-label',item.label+' instantaneous shadows');caption.textContent=item.label;figure.append(canvas,caption);$('.shadow-maps').append(figure);
    const [contextImage,outlines]=await Promise.all([loadImage(item.context),loadImage(item.outlines)]);
    const scratch=document.createElement('canvas');scratch.width=width;scratch.height=height;const sc=scratch.getContext('2d',{willReadFrequently:true});sc.drawImage(contextImage,0,0);
    const context=canvas.getContext('2d');states.push({item,canvas,context,pixels:context.createImageData(width,height),base:sc.getImageData(0,0,width,height).data,outlines,flags:new Map(),sunlit:0});
    for (const s of meta.seasons) {const a=document.createElement('a');a.className='button button-light';a.href=item.movies[s.id];a.textContent=s.label+': '+item.label+' MP4';$('.shadow-downloads').append(a);}
  }
  async function loadSeason(name) {
    await Promise.all(states.map(async state => {
      if(!state.flags.has(name)){const values=await readData(state.item.flags[name]);if(values.length!==meta.frame_count*height*rowBytes)throw Error('Unexpected shadow array length.');state.flags.set(name,values);}
    }));
  }
  function updateControls() {
    $('[data-shadow-play]').textContent=playing?'Pause':'Play';
    $('[data-shadow-time]').value=String(index);$('[data-shadow-time]').style.setProperty('--played',`${100*index/(meta.frame_count-1)}%`);
    $('[data-shadow-time]').setAttribute('aria-valuetext',timeText(meta.hours[index])+' local solar time');
    $('[data-shadow-clock]').textContent=timeText(meta.hours[index]);
    $('[data-shadow-frame]').textContent=`Sample ${index+1} / ${meta.frame_count}`;
    const [east,north,up]=meta.sun_vectors[season][index],altitude=Math.asin(Math.max(-1,Math.min(1,up)))*180/Math.PI;
    const horizon=Math.hypot(east,north)||1,rad=34*(1-Math.max(0,altitude)/90),x=50+east/horizon*rad,y=50-north/horizon*rad;
    $('[data-sun-dot]').setAttribute('cx',x);$('[data-sun-dot]').setAttribute('cy',y);$('[data-sun-line]').setAttribute('x2',x);$('[data-sun-line]').setAttribute('y2',y);
    $('[data-shadow-elevation]').textContent=`Sun elevation ${altitude.toFixed(1)}°`;
    $('.shadow-legend').hidden=mode!=='mask';
  }
  function render() {
    if(busy)return;
    const offset=index*height*rowBytes;
    for(const state of states){
      const source=state.flags.get(season),out=state.pixels.data,base=state.base;let sunlit=0;
      for(let row=0,p=0;row<height;row++)for(let col=0;col<width;col++,p+=4){
        if(!base[p+3]){out[p+3]=0;continue;}
        const lit=(source[offset+row*rowBytes+(col>>3)]>>(7-(col&7)))&1;sunlit+=lit;
        if(mode==='mask'){const color=lit?meta.colors.sunlit:meta.colors.shadow;out[p]=color[0];out[p+1]=color[1];out[p+2]=color[2];}
        else{const shade=lit?1:.3;out[p]=base[p]*shade;out[p+1]=base[p+1]*shade;out[p+2]=base[p+2]*shade;}
        out[p+3]=255;
      }
      state.sunlit=sunlit;state.context.putImageData(state.pixels,0,0);
      if(mode==='mask')state.context.drawImage(state.outlines,0,0);
      state.canvas.dataset.shadowSample=String(index);state.canvas.dataset.shadowSeason=season;
    }
    updateControls();
  }
  function seek(value){index=Math.max(0,Math.min(meta.frame_count-1,Math.round(value)));playing=false;render();}
  function play(){playing=true;last=performance.now();updateControls();}
  function pause(){playing=false;updateControls();}
  async function setSeason(name){
    if(!meta.seasons.some(s=>s.id===name))throw Error('Unknown season.');
    busy=true;$('[data-shadow-status]').hidden=false;$('[data-shadow-season]').disabled=true;
    try{await loadSeason(name);season=name;$('[data-shadow-season]').value=name;}
    finally{busy=false;$('[data-shadow-status]').hidden=true;$('[data-shadow-season]').disabled=false;last=performance.now();}
    render();
  }
  $('[data-shadow-play]').addEventListener('click',()=>playing?pause():play());
  $('[data-shadow-replay]').addEventListener('click',()=>{index=0;render();play();});
  $('[data-shadow-time]').addEventListener('input',e=>seek(Number(e.target.value)));
  $('[data-shadow-season]').addEventListener('change',e=>setSeason(e.target.value).catch(error=>{pause();$('[data-shadow-status]').hidden=false;$('[data-shadow-status]').textContent=error.message;}));
  $('[data-shadow-mode]').addEventListener('change',e=>{mode=e.target.value;render();});
  const observer=new IntersectionObserver(([entry])=>{inView=entry.isIntersecting;last=performance.now();},{threshold:.05});observer.observe(root);
  const motion=matchMedia('(prefers-reduced-motion: reduce)');motion.addEventListener('change',()=>{if(motion.matches)pause();});
  function tick(now){if(disposed)return;raf=requestAnimationFrame(tick);if(!playing||!inView||document.hidden||busy){last=now;return;}const steps=Math.floor((now-last)/(1000/meta.playback_fps));if(steps){index=(index+steps)%meta.frame_count;last=now;render();}}
  await loadSeason(season);busy=false;render();$('[data-shadow-status]').hidden=true;root.dataset.ready='true';raf=requestAnimationFrame(tick);
  const controller={seek,play,pause,setSeason,setMode:name=>{if(!['mask','semantic'].includes(name))throw Error('Unknown display.');mode=name;$('[data-shadow-mode]').value=name;render();},getState:()=>({ready:!busy,index,hour:meta.hours[index],season,mode,playing,sunlit_counts:states.map(s=>s.sunlit),frame_count:meta.frame_count,source_samples_only:true}),dispose:()=>{disposed=true;cancelAnimationFrame(raf);observer.disconnect();}};
  return controller;
}
const root=document.querySelector('#sun-shadow');
if(root)mountShadowViewer(root,'assets/applications/raw/urban-analysis/shadow-time/manifest.json').then(controller=>{window.rawShadowViewer=controller;}).catch(error=>{root.textContent='Shadow viewer: '+error.message;});
