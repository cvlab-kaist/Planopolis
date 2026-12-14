import * as THREE from './assets/vendor/three.module.js';

const descriptions = [
  ['Layout inputs', 'A semantic map specifies the city. A height map specifies the observed surface heights.'],
  ['Lifted conditions', 'Height pixels rise first. Semantic pixels move to the matching heights, then become occupied surface voxels.'],
  ['Generated semantic voxels', 'The model generates a sparse 3D structure and predicts semantic distributions for its occupied voxels.'],
  ['Semantic mesh', 'Voxel semantics guide shape generation. The shape and semantic decoders produce detailed geometry with face-aligned labels.']
];
const smooth = (a, b, x) => THREE.MathUtils.smoothstep(x, a, b);
const lerp = THREE.MathUtils.lerp;

export async function mountMethodAnimation(root, { autoplay = true } = {}) {
  const $ = (s) => root.querySelector(s);
  const stage = $('.method-stage'), canvas = $('canvas');
  const meta=await fetch('assets/method/scene.json').then(r=>{if(!r.ok)throw Error('Missing method assets');return r.json();});
  const names=['condition','surface','voxels','mesh-positions','mesh-indices','mesh-classes'];
  if(meta.continuity_assets)names.push('voxel-reveal','condition-handoff','surface-snap');
  const buffers=await Promise.all(names.map(name=>fetch(`assets/method/${name}.bin`).then(r=>{if(!r.ok)throw Error(name);return r.arrayBuffer();})));
  const renderer = new THREE.WebGLRenderer({canvas, antialias: true, alpha: false, powerPreference: 'high-performance'});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.6));
  renderer.setClearColor('#f9f8fb', 1);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.NoToneMapping;
  renderer.toneMappingExposure = 1;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const scene = new THREE.Scene();
  const extent=meta.extent_m, width=meta.width_m || meta.crop_world_xy_m[2]-meta.crop_world_xy_m[0], depth=meta.depth_m || meta.crop_world_xy_m[3]-meta.crop_world_xy_m[1];
  const fixedCamera=meta.camera || {position_m:[110,108,125],target_m:[0,meta.mesh_height_m*.29,0],vertical_span_m:90,aspect:16/9};
  const camera = new THREE.OrthographicCamera(-100,100,50,-50,.1,10000);
  camera.position.fromArray(fixedCamera.position_m);camera.up.set(0,1,0);camera.lookAt(new THREE.Vector3(...fixedCamera.target_m));
  const hemisphere = new THREE.HemisphereLight('#ffffff', '#e1d9e7', 2.15); scene.add(hemisphere);
  const sun = new THREE.DirectionalLight('#fff4e9', 3.2); sun.position.set(-extent*.73,extent*1.47,extent*.73); sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048); sun.shadow.camera.left = sun.shadow.camera.bottom = -extent*1.55; sun.shadow.camera.right = sun.shadow.camera.top = extent*1.55;
  sun.shadow.camera.near = 1; sun.shadow.camera.far = extent*6; sun.shadow.normalBias = .25; sun.shadow.bias = -.0008; sun.shadow.radius = 3;
  scene.add(sun); scene.add(sun.target);
  const fill = new THREE.DirectionalLight('#e8ddff', .7); fill.position.set(extent*.67,extent*.6,-extent*.93); scene.add(fill);
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(extent*4,extent*4), new THREE.ShadowMaterial({opacity: .12})); floor.rotation.x = -Math.PI/2; floor.position.y = -.48; floor.receiveShadow = true; scene.add(floor);
  const grid = new THREE.GridHelper(extent*2.8,56, '#d7cfdd', '#e5e0eb'); grid.position.y = -.45; grid.material.transparent = true; grid.material.opacity = .35; scene.add(grid);
  const palette = meta.class_colors.map((c) => new THREE.Color(`rgb(${c.join(',')})`));
  const unknownColor = new THREE.Color('#a89eaf');
  const cell = meta.cell_m;
  const conditions = new Float32Array(buffers[0]), surfaces = new Float32Array(buffers[1]), voxels = new Float32Array(buffers[2]);
  const revealRanks=meta.continuity_assets ? new Float32Array(buffers[6]) : null, handoffRanks=meta.continuity_assets ? new Float32Array(buffers[7]) : null;
  const transferTiming={start:.435,end:.545,waveFraction:.20};
  const handoffTiming={start:.50,end:transferTiming.end};
  const transferProgress=()=>THREE.MathUtils.clamp((progress-transferTiming.start)/(transferTiming.end-transferTiming.start),0,1);
  const transferLifts=()=>[0,.25,.5,.75,1].map(distance=>{
    const delay=distance*transferTiming.waveFraction;
    return smooth(delay,1-transferTiming.waveFraction+delay,transferProgress());
  });

  // Fit both input supports and the raised height field from the same view
  // direction. This temporary focus never changes the saved native mesh view.
  const viewRight=new THREE.Vector3(1,0,0).applyQuaternion(camera.quaternion);
  const viewUp=new THREE.Vector3(0,1,0).applyQuaternion(camera.quaternion);
  const savedTarget=new THREE.Vector3(...fixedCamera.target_m),viewTarget=savedTarget.clone();
  const liftBounds={left:Infinity,right:-Infinity,bottom:Infinity,top:-Infinity};
  function includeLiftPoint(x,y,z){
    const point=new THREE.Vector3(x,y,z).sub(savedTarget),horizontal=point.dot(viewRight),vertical=point.dot(viewUp);
    liftBounds.left=Math.min(liftBounds.left,horizontal);liftBounds.right=Math.max(liftBounds.right,horizontal);
    liftBounds.bottom=Math.min(liftBounds.bottom,vertical);liftBounds.top=Math.max(liftBounds.top,vertical);
  }
  for(const x of [-width/2,width/2])for(const z of [-depth/2,depth/2])includeLiftPoint(-width*.27+x*.47,.08,z*.47);
  for(let i=0;i<surfaces.length;i+=4)includeLiftPoint(width*.27+surfaces[i]*.47,surfaces[i+1]*.47,surfaces[i+2]*.47);
  let liftFocusWeight=0,effectiveVerticalSpan=fixedCamera.vertical_span_m;

  function growingVoxels(data, kind) {
    const count = data.length / 4;
    const edge=cell*(kind==='condition' ? .91 : .935);
    const geometry = new THREE.BoxGeometry(edge,edge,edge);
    const ranks = new Float32Array(count), heights = new Float32Array(count), handoffs=new Float32Array(count);
    const reveal = {value: 0}, lift = {value: 1}, dissolve = {value: 0}, transfer={value:0};
    const material = new THREE.MeshBasicMaterial({toneMapped:false});
    const depth = new THREE.MeshDepthMaterial({depthPacking: THREE.RGBADepthPacking});
    const prepare = (shader) => {
      Object.assign(shader.uniforms, {uReveal: reveal, uLift: lift, uDissolve: dissolve,uTransfer:transfer});
      shader.vertexShader = 'attribute float aRank; attribute float aHeight; attribute float aHandoff; uniform float uReveal, uLift, uDissolve, uTransfer;\n' + shader.vertexShader;
      shader.vertexShader = shader.vertexShader.replace('#include <begin_vertex>', `
        float born = smoothstep(aRank, aRank + .12, uReveal);
        float handedOff=smoothstep(aHandoff+.13,aHandoff+.27,uTransfer);
        vec3 transformed = vec3(position) * max(.00001, born * (1. - uDissolve) * (1. - handedOff));
        transformed.y -= aHeight * (1. - uLift);
      `);
    };
    material.onBeforeCompile = shader => {
      prepare(shader);
      shader.vertexShader='varying vec2 vVoxelFaceUv;\n'+shader.vertexShader;
      shader.vertexShader=shader.vertexShader.replace('#include <uv_vertex>','#include <uv_vertex>\nvVoxelFaceUv=uv;');
      shader.fragmentShader='varying vec2 vVoxelFaceUv;\n'+shader.fragmentShader;
      shader.fragmentShader=shader.fragmentShader.replace('#include <color_fragment>',`#include <color_fragment>
        vec2 toEdge=min(vVoxelFaceUv,vec2(1.)-vVoxelFaceUv);
        vec2 pixelWidth=max(fwidth(vVoxelFaceUv),vec2(.00001));
        float edgeDistance=min(toEdge.x/pixelWidth.x,toEdge.y/pixelWidth.y);
        float edgeLine=1.-smoothstep(.1,.65,edgeDistance);
        diffuseColor.rgb=mix(diffuseColor.rgb,vec3(0.),edgeLine*.34);
      `);
    };
    depth.onBeforeCompile = prepare;
    material.customProgramCacheKey = () => `planopolis-growing-voxels-${kind}-v3`; depth.customProgramCacheKey = () => `planopolis-growing-voxels-depth-${kind}-v2`;
    const mesh = new THREE.InstancedMesh(geometry, material, count); mesh.customDepthMaterial = depth;
    mesh.castShadow = true; mesh.receiveShadow = false; mesh.frustumCulled = false;
    const matrix = new THREE.Matrix4();
    for (let i=0; i<count; i++) {
      const x=data[i*4], y=data[i*4+1], z=data[i*4+2], label=Math.round(data[i*4+3]);
      matrix.makeTranslation(x,y,z); mesh.setMatrixAt(i,matrix); mesh.setColorAt(i,palette[label] || unknownColor);
      heights[i]=y;
      const hash=(Math.sin(x*12.9898+z*78.233+y*17.183)*43758.5453)%1;
      ranks[i]=kind==='condition' ? 0 : (meta.continuity_assets ? revealRanks[i] : .7*Math.abs(hash));
      handoffs[i]=kind==='condition' && meta.continuity_assets ? handoffRanks[i] : 1000;
    }
    geometry.setAttribute('aRank',new THREE.InstancedBufferAttribute(ranks,1));
    geometry.setAttribute('aHeight',new THREE.InstancedBufferAttribute(heights,1));
    geometry.setAttribute('aHandoff',new THREE.InstancedBufferAttribute(handoffs,1));
    mesh.instanceMatrix.needsUpdate=true; mesh.instanceColor.needsUpdate=true; scene.add(mesh);
    return {mesh,reveal,lift,dissolve,transfer,count};
  }
  const condition = growingVoxels(conditions,'condition');
  const generated = growingVoxels(voxels,'generated');

  // Disconnected, horizontal pixel tiles: no side walls or solid columns.
  // Every aSurfaceHeight comes directly from a selected input height-map pixel.
  const surfaceGeometry = new THREE.PlaneGeometry(meta.surface_tile_m,meta.surface_tile_m);
  surfaceGeometry.rotateX(-Math.PI/2);
  const surfaceHeights=new Float32Array(surfaces.length/4),travelDelays=new Float32Array(surfaces.length/4);
  const diagonal=Math.hypot(width,depth);
  let waveDelayMin=Infinity,waveDelayMax=0;
  for(let i=0;i<surfaceHeights.length;i++){
    surfaceHeights[i]=surfaces[i*4+1];
    // Start on the +X edge facing the height map, at its front-right corner.
    // Adjacent pixels
    // receive adjacent start times, without hashed patches or timing bands.
    const distance=THREE.MathUtils.clamp(Math.hypot(width/2-surfaces[i*4],depth/2-surfaces[i*4+2])/diagonal,0,1);
    const delay=distance*transferTiming.waveFraction;
    travelDelays[i]=delay;waveDelayMin=Math.min(waveDelayMin,delay);waveDelayMax=Math.max(waveDelayMax,delay);
  }
  surfaceGeometry.setAttribute('aSurfaceHeight',new THREE.InstancedBufferAttribute(surfaceHeights,1));
  surfaceGeometry.setAttribute('aSurfaceSnap',new THREE.InstancedBufferAttribute(meta.continuity_assets ? new Float32Array(buffers[8]) : new Float32Array(surfaceHeights.length*3),3));
  surfaceGeometry.setAttribute('aTravelDelay',new THREE.InstancedBufferAttribute(travelDelays,1));
  function pixelField(kind) {
    const lift={value:0},snap={value:0},transfer={value:0},travelX={value:0},baseY={value:0};
    const stagger={value:kind==='semantic'?transferTiming.waveFraction:0};
    const material=new THREE.MeshBasicMaterial({side:THREE.DoubleSide,transparent:true,opacity:0,toneMapped:false,
      polygonOffset:kind==='semantic',polygonOffsetFactor:-2,polygonOffsetUnits:-2});
    material.forceSinglePass=true;
    const customDepth=new THREE.MeshDepthMaterial({depthPacking:THREE.RGBADepthPacking,side:THREE.DoubleSide});
    const patch=shader=>{
      shader.uniforms.uSurfaceLift=lift;shader.uniforms.uSurfaceSnap=snap;
      Object.assign(shader.uniforms,{uPixelTransfer:transfer,uPixelStagger:stagger,uPixelTravelX:travelX,uPixelBaseY:baseY});
      shader.vertexShader='attribute float aSurfaceHeight,aTravelDelay; attribute vec3 aSurfaceSnap; uniform float uSurfaceLift,uSurfaceSnap,uPixelTransfer,uPixelStagger,uPixelTravelX,uPixelBaseY;\n'+shader.vertexShader;
      shader.vertexShader=shader.vertexShader.replace('#include <begin_vertex>',`
        float pixelLift=uPixelStagger>0. ? smoothstep(aTravelDelay,1.-uPixelStagger+aTravelDelay,uPixelTransfer) : uSurfaceLift;
        float liftDifference=pixelLift-uSurfaceLift;
        vec3 transformed=vec3(position);
        transformed.y += aSurfaceHeight*pixelLift + .09*(1.-pixelLift) - uPixelBaseY*liftDifference;
        transformed.x += uPixelTravelX*liftDifference;
        transformed += aSurfaceSnap*uSurfaceSnap;
      `);
    };
    material.onBeforeCompile=patch;customDepth.onBeforeCompile=patch;
    material.customProgramCacheKey=()=>`planopolis-${kind}-pixels-v5`;
    customDepth.customProgramCacheKey=()=>`planopolis-${kind}-pixel-depth-v5`;
    const mesh=new THREE.InstancedMesh(surfaceGeometry,material,surfaceHeights.length),matrix=new THREE.Matrix4();
    for(let i=0;i<surfaceHeights.length;i++){
      matrix.makeTranslation(surfaces[i*4],0,surfaces[i*4+2]);mesh.setMatrixAt(i,matrix);
      mesh.setColorAt(i,kind==='height' ? new THREE.Color('#ffffff') : palette[Math.round(surfaces[i*4+3])] || unknownColor);
    }
    mesh.customDepthMaterial=customDepth;mesh.castShadow=kind==='semantic';mesh.receiveShadow=false;
    mesh.frustumCulled=false;mesh.renderOrder=kind==='height'?4:5;
    mesh.instanceMatrix.needsUpdate=true;mesh.instanceColor.needsUpdate=true;scene.add(mesh);
    return {mesh,material,lift,snap,transfer,travelX,baseY};
  }
  const heightPixels=pixelField('height'),semanticPixels=pixelField('semantic');
  const surfaceTiles=semanticPixels.mesh,surfaceMaterial=semanticPixels.material,surfaceLift=semanticPixels.lift,surfaceSnap=semanticPixels.snap;

  const meshGeometry = new THREE.BufferGeometry();
  const meshPositions = new Float32Array(buffers[3]), meshIndices = new Uint32Array(buffers[4]), meshClasses = new Uint8Array(buffers[5]);
  const meshColors = new Float32Array(meshClasses.length*3);
  for(let i=0;i<meshClasses.length;i++){const c=palette[meshClasses[i]] || unknownColor; c.toArray(meshColors,i*3);}
  meshGeometry.setAttribute('position',new THREE.BufferAttribute(meshPositions,3)); meshGeometry.setAttribute('color',new THREE.BufferAttribute(meshColors,3));
  meshGeometry.setIndex(new THREE.BufferAttribute(meshIndices,1)); meshGeometry.computeVertexNormals();
  const meshMaterial=new THREE.MeshBasicMaterial({vertexColors:true,side:THREE.DoubleSide,transparent:true,opacity:0,toneMapped:false});
  const finalMesh=new THREE.Mesh(meshGeometry,meshMaterial); finalMesh.castShadow=true; finalMesh.receiveShadow=false; finalMesh.frustumCulled=false; scene.add(finalMesh);

  const loader=new THREE.TextureLoader();
  let nativeScene=null,nativeCamera=null,nativePlane=null,nativeMaterial=null,nativePalette=false,nativeMeshShadows=false;
  let nativeEdgeInfo=null,nativeEdgePlane=null,nativeEdgeMaterial=null;
  if(meta.native_mesh_render){
    let nativeImage=meta.native_mesh_render;
    if(meta.native_palette_render){
      const colors=await fetch('assets/method/'+meta.native_palette_render).then(r=>{if(!r.ok)throw Error('Missing semantic mesh colors');return r.json();});
      nativePalette=JSON.stringify(colors.region)===JSON.stringify(meta.crop_world_xy_m)
        && Object.keys(meta.camera).every(key=>JSON.stringify(colors.camera[key])===JSON.stringify(meta.camera[key]))
        && JSON.stringify(colors.class_colors)===JSON.stringify(meta.class_colors)
        && colors.reference_image===meta.native_mesh_render;
      if(!nativePalette)throw Error('Semantic mesh colors do not match the selected camera and region');
      nativeImage=colors.image;nativeEdgeInfo=colors.edge_overlay;
    }
    if(meta.native_shaded_render){
      const shaded=await fetch('assets/method/'+meta.native_shaded_render).then(r=>{if(!r.ok)throw Error('Missing semantic mesh shadows');return r.json();});
      const matches=JSON.stringify(shaded.region)===JSON.stringify(meta.crop_world_xy_m)
        && Object.keys(meta.camera).every(key=>JSON.stringify(shaded.camera[key])===JSON.stringify(meta.camera[key]))
        && JSON.stringify(shaded.class_colors)===JSON.stringify(meta.class_colors)
        && shaded.source_faces===meta.native_render_faces;
      if(!matches)throw Error('Semantic mesh shadows do not match the selected camera and region');
      nativeImage=shaded.image;nativeMeshShadows=Boolean(shaded.shading&&shaded.cast_shadows);nativeEdgeInfo=null;
    }
    const texture=await loader.loadAsync('assets/method/'+nativeImage);texture.colorSpace=THREE.SRGBColorSpace;
    nativeScene=new THREE.Scene();nativeCamera=new THREE.OrthographicCamera(-1,1,1,-1,0,2);nativeCamera.position.z=1;
    nativeMaterial=new THREE.MeshBasicMaterial({map:texture,transparent:true,opacity:0,depthTest:false,depthWrite:false,toneMapped:false});
    nativePlane=new THREE.Mesh(new THREE.PlaneGeometry(2,2),nativeMaterial);nativeScene.add(nativePlane);
    if(nativeEdgeInfo?.image){
      const edges=await loader.loadAsync('assets/method/'+nativeEdgeInfo.image);edges.colorSpace=THREE.SRGBColorSpace;
      nativeEdgeMaterial=new THREE.MeshBasicMaterial({map:edges,transparent:true,opacity:0,depthTest:false,depthWrite:false,toneMapped:false});
      nativeEdgePlane=new THREE.Mesh(new THREE.PlaneGeometry(2,2),nativeEdgeMaterial);nativeEdgePlane.renderOrder=1;nativeScene.add(nativeEdgePlane);
    }
  }
  const [semanticTexture,heightTexture]=await Promise.all(['layout.png','height.png'].map((file)=>loader.loadAsync('assets/method/'+file)));
  semanticTexture.colorSpace=THREE.SRGBColorSpace; heightTexture.colorSpace=THREE.SRGBColorSpace;
  // Sample the displayed height map at exactly the same XY support as the
  // semantic pixels, keeping the grayscale map-to-pixel handoff color stable.
  const heightImage=document.createElement('canvas');heightImage.width=heightTexture.image.width;heightImage.height=heightTexture.image.height;
  const heightContext=heightImage.getContext('2d',{willReadFrequently:true});heightContext.drawImage(heightTexture.image,0,0);
  const heightRGB=heightContext.getImageData(0,0,heightImage.width,heightImage.height).data,heightColor=new THREE.Color();
  for(let i=0;i<surfaceHeights.length;i++){
    const x=Math.min(heightImage.width-1,Math.max(0,Math.floor((surfaces[i*4]/width+.5)*heightImage.width)));
    const y=Math.min(heightImage.height-1,Math.max(0,Math.floor((surfaces[i*4+2]/depth+.5)*heightImage.height)));
    const at=(y*heightImage.width+x)*4;
    heightColor.setRGB(heightRGB[at]/255,heightRGB[at+1]/255,heightRGB[at+2]/255,THREE.SRGBColorSpace);
    heightPixels.mesh.setColorAt(i,heightColor);
  }
  heightPixels.mesh.instanceColor.needsUpdate=true;
  semanticTexture.magFilter=THREE.NearestFilter; heightTexture.magFilter=THREE.LinearFilter;
  semanticTexture.minFilter=THREE.NearestMipmapLinearFilter;
  for(const texture of [semanticTexture,heightTexture])texture.anisotropy=renderer.capabilities.getMaxAnisotropy();
  const mapMaterials=[semanticTexture,heightTexture].map((map)=>new THREE.MeshBasicMaterial({map,transparent:true,depthWrite:false,side:THREE.DoubleSide,toneMapped:false,polygonOffset:true,polygonOffsetFactor:-1,polygonOffsetUnits:-1}));
  const maps=mapMaterials.map((material,i)=>{material.forceSinglePass=true;const mesh=new THREE.Mesh(new THREE.PlaneGeometry(width,depth),material);mesh.rotation.x=-Math.PI/2;mesh.position.y=.08;mesh.receiveShadow=false;mesh.renderOrder=2+i;scene.add(mesh);return mesh;});
  const boardMaterial=new THREE.MeshBasicMaterial({color:'#ffffff',transparent:true,depthWrite:false,side:THREE.DoubleSide,toneMapped:false});
  const boards=[0,1].map((i)=>{const mesh=new THREE.Mesh(new THREE.PlaneGeometry(width,depth),boardMaterial.clone());mesh.position.y=-.5+i*extent*.015;mesh.castShadow=false;mesh.receiveShadow=false;mesh.renderOrder=i;scene.add(mesh);return mesh;});
  function layoutBottom(mesh){
    const x=new THREE.Vector3(1,0,0).applyQuaternion(mesh.quaternion),y=new THREE.Vector3(0,1,0).applyQuaternion(mesh.quaternion);
    return mesh.position.y-(Math.abs(x.y)*width*mesh.scale.x+Math.abs(y.y)*depth*mesh.scale.y)/2;
  }
  const flatLayoutQuaternion=new THREE.Quaternion().setFromEuler(new THREE.Euler(-Math.PI/2,0,0));
  const motion=matchMedia('(prefers-reduced-motion: reduce)');
  let progress=motion.matches ? 1 : 0, playing=autoplay && !motion.matches, visible=false, needsRender=true, lastTime=performance.now(), currentPhase=-1, disposed=false;
  let raf=0, aspect=2, hasStarted=false, endHold=0, loopCount=0;
  const slider=$('#method-timeline'), playButton=$('#method-play'), replay=$('#method-replay');
  function phaseAt(p){return p<.28 ? 0 : p<.70 ? 1 : p<.885 ? 2 : 3;}
  let currentCopy='';
  function copyAt(p){
    if(phaseAt(p)!==1)return descriptions[phaseAt(p)];
    if(p<.42)return ['Lift height pixels','Height pixels rise to their observed surface heights.'];
    if(p<.56)return ['Lift semantic pixels','Each semantic pixel moves to its matching height position.'];
    if(p<.64)return ['Lifted semantic pixels','The lifted surface keeps the input semantic colors.'];
    return ['Lifted conditions','Lifted pixels become occupied surface voxels. The space below remains unknown.'];
  }
  function updateUI(){
    const phase=phaseAt(progress),copy=copyAt(progress);
    if(copy[0]!==currentCopy){currentCopy=copy[0];$('#method-phase-title').textContent=copy[0];$('#method-phase-description').textContent=copy[1];}
    if(phase!==currentPhase){currentPhase=phase;for(const step of document.querySelectorAll('[data-method-step]')){const active=Number(step.dataset.methodStep)===phase;step.classList.toggle('active',active);step.querySelector('button')?.setAttribute('aria-pressed',String(active));if(active)step.setAttribute('aria-current','step');else step.removeAttribute('aria-current');}}
    slider.value=Math.round(progress*1000);slider.style.setProperty('--played',`${progress*100}%`);
    slider.setAttribute('aria-valuetext',`${Math.round(progress*meta.duration_seconds)} of ${meta.duration_seconds} seconds: ${copy[0]}`);
    playButton.textContent=playing ? 'Pause' : (progress>=1 ? 'Play again' : 'Play');
    playButton.setAttribute('aria-label',playing?'Pause method animation':'Play method animation');
    $('#method-time').textContent=`0:${String(Math.floor(progress*meta.duration_seconds+1e-6)).padStart(2,'0')} / 0:${meta.duration_seconds}`;
  }
  function framing(){
    const baseSpan=fixedCamera.vertical_span_m*Math.max(1,fixedCamera.aspect/aspect);
    // Begin in the close view. Restore native framing only while the field
    // grows into its full scene coordinates, using the exact same easing.
    liftFocusWeight=1-smooth(handoffTiming.start,handoffTiming.end,progress);
    const focusSpan=Math.max((liftBounds.top-liftBounds.bottom)/.82,(liftBounds.right-liftBounds.left)/(aspect*.88));
    const span=lerp(baseSpan,Math.min(baseSpan,focusSpan),liftFocusWeight);effectiveVerticalSpan=span;
    camera.left=-span*aspect/2;camera.right=span*aspect/2;camera.top=span/2;camera.bottom=-span/2;camera.zoom=1;camera.updateProjectionMatrix();
    const offset=viewRight.clone().multiplyScalar((liftBounds.left+liftBounds.right)/2*liftFocusWeight)
      .addScaledVector(viewUp,(liftBounds.bottom+liftBounds.top)/2*liftFocusWeight);
    viewTarget.copy(savedTarget).add(offset);camera.position.fromArray(fixedCamera.position_m).add(offset);camera.lookAt(viewTarget);
  }
  function updateScene(){
    const heightLift=smooth(.30,.415,progress),semanticLift=smooth(transferTiming.start,transferTiming.end,progress),recenter=smooth(handoffTiming.start,handoffTiming.end,progress);
    const assemble=smooth(.70,.865,progress),resolve=smooth(.895,.985,progress);
    const move3D=smooth(.10,.24,progress);
    const span=camera.top-camera.bottom,viewWidth=camera.right-camera.left;
    const right=new THREE.Vector3(1,0,0).applyQuaternion(camera.quaternion),up=new THREE.Vector3(0,1,0).applyQuaternion(camera.quaternion);
    const viewBack=camera.position.clone().sub(viewTarget).normalize();
    const initialScale=Math.min(viewWidth*.40/width,span*.60/depth);
    for(let i=0;i<2;i++){
      const start=viewTarget.clone().addScaledVector(right,(i===0?-.245:.245)*viewWidth).addScaledVector(up,span*.06);
      const initialBottom=start.y-(Math.abs(right.y)*width+Math.abs(up.y)*depth)*initialScale*.5125-extent*.002;
      // Orthographic view-axis motion preserves the initial 2D placement
      // while keeping the card and backing above the floor.
      start.addScaledVector(viewBack,Math.max(0,grid.position.y+.05-initialBottom)/Math.max(.01,viewBack.y));
      const finish=new THREE.Vector3((i===0?-1:1)*width*.27,.08,0);
      maps[i].position.copy(start).lerp(finish,move3D);maps[i].quaternion.copy(camera.quaternion).slerp(flatLayoutQuaternion,move3D);
      maps[i].scale.setScalar(lerp(initialScale,.47,move3D));
    }
    const opacity0=1-smooth(.408,.43,progress),opacity1=1-smooth(.28,.30,progress);
    mapMaterials[0].opacity=opacity0;mapMaterials[1].opacity=opacity1;
    for(let i=0;i<2;i++){
      boards[i].position.copy(maps[i].position).add(new THREE.Vector3(0,0,-extent*.001).applyQuaternion(maps[i].quaternion));
      boards[i].quaternion.copy(maps[i].quaternion);boards[i].scale.copy(maps[i].scale).multiplyScalar(1.025);
      // Keep the complete rotating card, including its white backing, above the grid.
      // Interpolating only its centre otherwise swings the lower edge through the floor.
      const clearance=grid.position.y+.025;
      const rise=Math.max(0,clearance-Math.min(layoutBottom(maps[i]),layoutBottom(boards[i])));
      maps[i].position.y+=rise;boards[i].position.y+=rise;
      boards[i].material.opacity=i===0?opacity0:opacity1;boards[i].visible=boards[i].material.opacity>.001;maps[i].visible=mapMaterials[i].opacity>.001;
    }
    grid.material.opacity=.35*smooth(.10,.25,progress);grid.visible=progress>.10;floor.material.opacity=.12*smooth(.10,.25,progress);floor.visible=progress>.10;
    const fieldScale=lerp(maps[1].scale.x,1,recenter);
    heightPixels.mesh.position.set(maps[1].position.x*(1-recenter),maps[1].position.y*(1-heightLift),0);heightPixels.mesh.scale.setScalar(fieldScale);
    heightPixels.lift.value=heightLift;
    heightPixels.material.opacity=smooth(.27,.285,progress)*(1-smooth(.52,.55,progress));
    heightPixels.mesh.visible=heightPixels.material.opacity>.001;heightPixels.material.depthWrite=heightPixels.material.opacity>.98;
    surfaceTiles.position.set(lerp(lerp(maps[0].position.x,maps[1].position.x,semanticLift),0,recenter),maps[0].position.y*(1-semanticLift),0);
    surfaceTiles.scale.setScalar(lerp(maps[0].scale.x,1,recenter));
    surfaceLift.value=semanticLift;surfaceSnap.value=smooth(.63,.67,progress);
    semanticPixels.transfer.value=transferProgress();
    semanticPixels.travelX.value=(maps[1].position.x-maps[0].position.x)*(1-recenter)/surfaceTiles.scale.x;
    semanticPixels.baseY.value=maps[0].position.y/surfaceTiles.scale.x;
    surfaceMaterial.opacity=smooth(.40,.415,progress)*(1-smooth(.674,.69,progress));
    surfaceTiles.visible=surfaceMaterial.opacity>.001;surfaceMaterial.depthWrite=surfaceMaterial.opacity>.98;
    condition.reveal.value=.12*smooth(.645,.685,progress);condition.lift.value=1;
    condition.dissolve.value=resolve;condition.transfer.value=assemble*1.2;condition.mesh.visible=progress>.645&&progress<.99;
    generated.reveal.value=assemble*1.2;generated.dissolve.value=resolve;generated.mesh.visible=progress>.70&&progress<.99;
    meshMaterial.opacity=smooth(.895,.985,progress);meshMaterial.depthWrite=meshMaterial.opacity>.97;finalMesh.visible=!nativePlane&&meshMaterial.opacity>.001;
    if(nativeMaterial)nativeMaterial.opacity=meshMaterial.opacity;
    if(nativeEdgeMaterial)nativeEdgeMaterial.opacity=meshMaterial.opacity*(nativeEdgeInfo.opacity??1);
    const labelOpacity=1-smooth(.10,.16,progress);
    for(const id of ['#method-semantic-label','#method-height-label']){$(id).hidden=labelOpacity<=0;$(id).style.opacity=labelOpacity;}
    renderer.shadowMap.needsUpdate=true;
    updateUI();needsRender=true;
  }
  function resize(){const w=stage.clientWidth,h=stage.clientHeight;aspect=w/h;renderer.setSize(w,h,false);framing();if(nativePlane){const a=fixedCamera.aspect;nativePlane.scale.set(aspect>a ? a/aspect : 1,aspect<a ? aspect/a : 1,1);if(nativeEdgePlane)nativeEdgePlane.scale.copy(nativePlane.scale);}needsRender=true;}
  function render(){
    for(const [i,id] of [[0,'#method-semantic-label'],[1,'#method-height-label']]){
      const point=maps[i].localToWorld(new THREE.Vector3(0,-depth/2,0)).project(camera);
      const x=(point.x*.5+.5)*stage.clientWidth,y=Math.min(stage.clientHeight-36,(-point.y*.5+.5)*stage.clientHeight+8);
      $(id).style.left=x+'px';$(id).style.top=y+'px';
    }
    renderer.render(scene,camera);if(nativeScene&&nativeMaterial.opacity>0){renderer.autoClear=false;renderer.render(nativeScene,nativeCamera);renderer.autoClear=true;}needsRender=false;}
  function play(){if(progress>=1)progress=0;endHold=0;playing=true;hasStarted=true;framing();updateScene();}
  function pause(){playing=false;updateUI();}
  function seek(p){progress=Math.min(1,Math.max(0,p));endHold=0;playing=false;hasStarted=true;framing();updateScene();render();}
  playButton.addEventListener('click',()=>playing?pause():play());
  slider.addEventListener('input',()=>seek(Number(slider.value)/Number(slider.max)));
  replay.addEventListener('click',()=>{resetView();progress=0;play();});
  function resetView(){framing();needsRender=true;}
  const observer=new IntersectionObserver(([entry])=>{visible=entry.isIntersecting;if(visible&&!hasStarted&&autoplay&&!motion.matches){playing=true;hasStarted=true;updateUI();}needsRender=true;},{threshold:.08});observer.observe(stage);
  const sizeObserver=new ResizeObserver(resize);sizeObserver.observe(stage);
  motion.addEventListener('change',()=>{if(motion.matches)pause();});
  function tick(now){
    if(disposed)return;raf=requestAnimationFrame(tick);const delta=Math.min((now-lastTime)/1000,.08);lastTime=now;
    if(!visible||document.hidden)return;
    if(playing){
      if(progress>=1){
        endHold-=delta;
        if(endHold<=0){progress=0;loopCount++;}
      }else{
        progress=Math.min(1,progress+delta/meta.duration_seconds);
        if(progress>=1)endHold=1.4;
      }
      framing();updateScene();
    }
    if(needsRender||playing)render();
  }
  resize();updateScene();render();
  $('#method-loading').hidden=true;$('.method-poster').hidden=true;canvas.hidden=false;
  root.dataset.ready='true';for(const button of root.querySelectorAll('button,input'))button.disabled=false;raf=requestAnimationFrame(tick);
  const controller={seek,play,pause,resetView,meta,getState:()=>({progress,playing,loopCount,looping:true,phase:phaseAt(progress),voxelCount:generated.count,conditionCount:condition.count,surfaceCount:surfaceHeights.length,surfaceLift:surfaceLift.value,heightPixelLift:heightPixels.lift.value,heightPixelsVisible:heightPixels.mesh.visible,heightPixelOpacity:heightPixels.material.opacity,heightPixelPosition:heightPixels.mesh.position.toArray(),heightPixelScale:heightPixels.mesh.scale.x,semanticPixelLift:surfaceLift.value,semanticPixelPosition:surfaceTiles.position.toArray(),semanticPixelScale:surfaceTiles.scale.x,surfaceVisible:surfaceTiles.visible,surfaceSnap:surfaceSnap.value,conditionVisible:condition.mesh.visible,conditionReveal:condition.reveal.value,generatedReveal:generated.reveal.value,generatedVisible:generated.mesh.visible,surfaceOpacity:surfaceMaterial.opacity,meshOpacity:meshMaterial.opacity,nativeMeshRender:Boolean(nativePlane),nativePalette,nativeGeometryEdges:Boolean(nativeEdgePlane),nativeMeshShadows,semanticColorMode:nativeMeshShadows&&meshMaterial.opacity>0?'input palette with neutral mesh shadows':'unlit input palette',mapOpacities:mapMaterials.map(m=>m.opacity),mapElevations:maps.map(m=>m.position.y),layoutQuaternions:maps.map(m=>m.quaternion.toArray()),layout3DTransition:smooth(.10,.24,progress),layoutBottoms:maps.map((m,i)=>Math.min(layoutBottom(m),layoutBottom(boards[i]))),groundHeight:grid.position.y,textureAnisotropy:semanticTexture.anisotropy,fillDirection:meta.voxel_fill_direction,inputLabelsVisible:!$('#method-semantic-label').hidden,unknownRendered:false,meshFaces:meta.mesh_faces,camera:camera.position.toArray(),savedCameraTarget:[...fixedCamera.target_m],verticalSpan:effectiveVerticalSpan,cameraTarget:viewTarget.toArray(),liftFocusWeight,liftZoomFactor:fixedCamera.vertical_span_m*Math.max(1,fixedCamera.aspect/aspect)/effectiveVerticalSpan,cameraDirectionFixed:true,fixedCamera:liftFocusWeight===0,semanticTransfer:{pattern:'continuous corner wave',originCorner:'front-right',originEdge:'facing the height map (+X)',distanceSamples:[0,.25,.5,.75,1],waveLifts:transferLifts(),waveSweepSeconds:(transferTiming.end-transferTiming.start)*meta.duration_seconds*transferTiming.waveFraction,delayRange:[waveDelayMin,waveDelayMax],startProgress:transferTiming.start,endProgress:transferTiming.end,extraDurationSeconds:0},handoffProgress:smooth(handoffTiming.start,handoffTiming.end,progress),apparentPixelScale:surfaceTiles.scale.x/effectiveVerticalSpan,ready:true}),
    capture:()=>{render();return canvas.toDataURL('image/png');},
    dispose:()=>{disposed=true;cancelAnimationFrame(raf);observer.disconnect();sizeObserver.disconnect();renderer.dispose();}};
  window.planopolisMethod=controller;return controller;
}
