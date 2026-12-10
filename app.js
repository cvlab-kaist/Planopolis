'use strict';
const $ = (selector) => document.querySelector(selector);
const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
const saveData = Boolean(navigator.connection?.saveData);
let modalOpen = false;
const mediaGalleries = [];

const comparison = $('#world-comparison');
const reveal = $('#reveal');
reveal.addEventListener('input', () => {
  comparison.style.setProperty('--reveal', `${reveal.value}%`);
  reveal.setAttribute('aria-valuetext', `${100 - Number(reveal.value)} percent semantic mesh`);
});

// One decoded frame and one clock serve every panel in a gallery.
function mountAtlasGallery({ manifest, root, source, toggle, status, renderItem, playLabel, pauseLabel, onFrame }) {
  let meta = null, loaded = false, loading = null, inView = false;
  let userPaused = false, manual = false, frameTime = 0;
  const panels = [];
  const button = () => {
    toggle.textContent = source.paused ? playLabel : pauseLabel;
    toggle.setAttribute('aria-label', toggle.textContent);
  };
  const canPlay = () => inView && !modalOpen && !document.hidden && !userPaused && (manual || (!reduceMotion.matches && !saveData));
  function draw(time = source.currentTime) {
    if (!meta || source.readyState < 2) return;
    frameTime = time;
    for (const panel of panels) {
      if (!panel.context) continue;
      const x = (panel.index % meta.columns) * meta.tile_width;
      const y = Math.floor(panel.index / meta.columns) * meta.tile_height;
      const [dx, dy, width, height] = panel.sourceRect;
      panel.context.drawImage(source, x + dx, y + dy, width, height, 0, 0, panel.canvas.width, panel.canvas.height);
      panel.canvas.hidden = false;
      panel.poster.hidden = true;
      panel.canvas.dataset.frameTime = String(time);
    }
    onFrame?.(meta, time);
  }
  function nextFrame() {
    if ('requestVideoFrameCallback' in source) source.requestVideoFrameCallback((_, info) => { draw(info.mediaTime); nextFrame(); });
    else requestAnimationFrame(() => { if (!source.paused) draw(); nextFrame(); });
  }
  async function ensureLoaded() {
    if (loaded) return;
    if (loading) return loading;
    loading = new Promise((resolve, reject) => {
      source.addEventListener('loadeddata', () => { loaded = true; draw(); nextFrame(); resolve(); }, { once: true });
      source.addEventListener('error', () => reject(Error('Playback is unavailable. The saved previews are shown.')), { once: true });
      source.preload = 'auto'; source.src = meta.video; source.load();
    });
    return loading;
  }
  async function resume() {
    if (!meta) return;
    if (canPlay()) {
      try { await ensureLoaded(); if (canPlay()) await source.play(); }
      catch (error) { status.hidden = false; status.textContent = error.message; }
    } else source.pause();
    button();
  }
  const ready = fetch(manifest).then(r => {
    if (!r.ok) throw Error('The examples could not be loaded.');
    return r.json();
  }).then(data => {
    meta = data;
    (meta.items || meta.panels).forEach((item, index) => {
      const view = renderItem(item, index, meta);
      panels.push({ ...view, index: item.atlas_index ?? index });
    });
    onFrame?.(meta, 0);
    toggle.disabled = false; status.hidden = true; resume();
  }).catch(error => { status.hidden = false; status.textContent = error.message; });
  new IntersectionObserver(([entry]) => { inView = entry.isIntersecting; resume(); }, { threshold: .05 }).observe(root);
  toggle.addEventListener('click', async () => {
    manual = true;
    userPaused = loaded && !source.paused;
    await resume();
  });
  source.addEventListener('play', button);
  source.addEventListener('pause', button);
  source.addEventListener('seeked', () => draw());
  const controller = {
    resume,
    getState: () => ({ ready: loaded, count: panels.length, playing: !source.paused, time: source.currentTime, frameTime,
      frameTimes: panels.filter(p => p.canvas).map(p => Number(p.canvas.dataset.frameTime || 0)), sharedVideo: true }),
    seek: async t => {
      await ready; await ensureLoaded(); userPaused = true; source.pause();
      t = Math.min(Math.max(0, t), Math.max(0, source.duration - .001));
      if (Math.abs(source.currentTime - t) > .0001) await new Promise(resolve => { source.addEventListener('seeked', resolve, { once: true }); source.currentTime = t; });
      draw();
    },
    play: async () => { await ready; manual = true; userPaused = false; await resume(); },
    pause: () => { userPaused = true; source.pause(); },
    meta: () => meta
  };
  mediaGalleries.push(controller);
  return controller;
}
function atlasPanel(item, meta, alt) {
  const box = document.createElement('div'); box.className = 'atlas-panel';
  const sourceRect = item.source_rect || [0, 0, meta.tile_width, meta.tile_height];
  if (item.available === false) {
    box.classList.add('panel-placeholder'); box.textContent = 'Not available';
    return { box, canvas: null, poster: null, context: null };
  }
  const poster = document.createElement('img'); poster.src = item.poster;
  poster.alt = alt; poster.loading = 'lazy'; poster.width = sourceRect[2]; poster.height = sourceRect[3];
  const canvas = document.createElement('canvas'); canvas.width = sourceRect[2]; canvas.height = sourceRect[3];
  canvas.hidden = true; canvas.setAttribute('role', 'img'); canvas.setAttribute('aria-label', alt);
  box.append(poster, canvas);
  return { box, poster, canvas, sourceRect, context: canvas.getContext('2d', { alpha: false }) };
}
window.planopolisGallery = mountAtlasGallery({
  manifest: 'assets/orbits/gallery.json', root: $('#orbit-gallery'), source: $('#orbit-source'), toggle: $('#orbit-toggle'), status: $('#orbit-status'),
  playLabel: 'Play rotation', pauseLabel: 'Pause rotation',
  renderItem(item, index, meta) {
    const card = document.createElement('div'); card.className = 'city-card';
    card.setAttribute('role', 'group'); card.setAttribute('aria-label', `Semantic mesh example ${index + 1}`);
    const inputs = document.createElement('div'); inputs.className = 'city-inputs';
    for (const [key, label] of [['input_semantic', 'Semantic'], ['input_height', 'Height']]) {
      const figure = document.createElement('figure');
      if (item[key]) { const image = document.createElement('img'); image.src = item[key]; image.alt = `${label} input layout`; image.loading = 'lazy'; image.width = image.height = 256; figure.append(image); }
      else { const placeholder = document.createElement('div'); placeholder.className = 'input-placeholder'; placeholder.textContent = 'Not available'; figure.append(placeholder); }
      const caption = document.createElement('figcaption'); caption.textContent = label; figure.append(caption); inputs.append(figure);
    }
    const view = atlasPanel({ ...item, poster: item.poster || `assets/orbits/${item.id}.webp` }, meta, 'Generated semantic mesh');
    view.box.classList.add('city-orbit'); card.append(inputs, view.box); $('#city-grid').append(card);
    return view;
  }
});
const videoSceneRows = new Map();
window.planopolisVideos = mountAtlasGallery({
  manifest: 'assets/video-panels.json', root: $('#appearance-gallery'), source: $('#appearance-source'), toggle: $('#appearance-toggle'), status: $('#appearance-status'),
  playLabel: 'Play videos', pauseLabel: 'Pause videos',
  renderItem(item, _, meta) {
    const sceneId = item.scene_id || meta.sample_id || 'scene';
    let row = videoSceneRows.get(sceneId);
    if (!row) {
      const element = document.createElement('div'); element.className = 'appearance-scene'; element.dataset.sceneId = sceneId;
      const styleCount = meta.scenes?.find(scene => scene.id === sceneId)?.style_panel_indices?.length || 8;
      element.setAttribute('role', 'group'); element.setAttribute('aria-label', `Matched scene inputs and ${styleCount} style variants`);
      const inputs = document.createElement('div'); inputs.className = 'appearance-scene-inputs';
      const outputs = document.createElement('div'); outputs.className = 'appearance-scene-results';
      element.append(inputs, outputs); $('#appearance-scenes').append(element);
      row = { inputs, outputs }; videoSceneRows.set(sceneId, row);
    }
    const figure = document.createElement('figure'); figure.className = 'appearance-panel'; figure.dataset.panelId = item.id;
    if (item.kind === 'style') figure.dataset.styleId = item.style_id || item.id;
    const view = atlasPanel(item, meta, item.kind === 'style' ? `${item.label} video generation` : item.label);
    const caption = document.createElement('figcaption');
    if (item.kind === 'style') { const italic = document.createElement('i'); italic.textContent = `"${item.label}"`; caption.append(italic); }
    else caption.textContent = item.label;
    figure.append(view.box, caption); (item.kind === 'style' ? row.outputs : row.inputs).append(figure);
    return view;
  }
});

function alignDrivingPanels(element, sensors, results) {
  function resize() {
    const result=results.querySelector('.atlas-panel'),caption=sensors.querySelector('figcaption');
    if(!result || !caption)return;
    const gap=parseFloat(getComputedStyle(sensors).rowGap),captionHeight=caption.getBoundingClientRect().height;
    const sideGap=parseFloat(getComputedStyle(sensors).columnGap);
    const height=matchMedia('(max-width:900px)').matches
      ? Math.min(220,(element.clientWidth-sideGap+(captionHeight+gap)*8/9)/(1+8/9))
      : result.getBoundingClientRect().height;
    element.style.setProperty('--driving-media-height',`${height}px`);
    element.style.setProperty('--driving-input-width',`${Math.max(1,(height-captionHeight-gap)*8/9)}px`);
  }
  new ResizeObserver(resize).observe(results);
  document.fonts.ready.then(resize);
}
function alignUrbanPanels(body,inputs) {
  function resize() {
    if(matchMedia('(max-width:760px)').matches){body.style.removeProperty('--urban-input-size');return;}
    const caption=inputs.querySelector('figcaption');if(!caption)return;
    const gutter=parseFloat(getComputedStyle(body).columnGap),gap=parseFloat(getComputedStyle(inputs).rowGap);
    const size=(body.getBoundingClientRect().width-gutter-gap-caption.getBoundingClientRect().height)/3;
    body.style.setProperty('--urban-input-size',`${size}px`);
  }
  new ResizeObserver(resize).observe(body);
  document.fonts.ready.then(resize);
}
const drivingRows = new Map();
window.planopolisDriving = mountAtlasGallery({
  manifest: 'assets/applications/driving.json', root: $('#driving-gallery'), source: $('#driving-source'), toggle: $('#driving-toggle'), status: $('#driving-status'),
  playLabel: 'Play videos', pauseLabel: 'Pause videos',
  renderItem(item, _, meta) {
    let row = drivingRows.get(item.clip_id);
    if (!row) {
      const element = document.createElement('div'); element.className = 'driving-scene'; element.dataset.clipId = item.clip_id;
      const title = document.createElement('h4'); title.className = 'driving-clip-title'; title.textContent = `Clip ${item.clip_index + 1}`;
      const sensors = document.createElement('div'); sensors.className = 'driving-sensors';
      const results = document.createElement('div'); results.className = 'driving-results';
      element.append(title, sensors, results); $('#driving-scenes').append(element);
      alignDrivingPanels(element,sensors,results);
      row = { sensors, results }; drivingRows.set(item.clip_id, row);
    }
    const figure = document.createElement('figure'); figure.className = 'appearance-panel driving-panel'; figure.dataset.panelId = item.id;
    if (item.kind === 'sensor') figure.dataset.sensor = item.sensor_type;
    else figure.dataset.styleId = item.style_id;
    const view = atlasPanel(item, meta, `${item.label}, driving clip ${item.clip_index + 1}`);
    if (view.sourceRect?.[2] === view.sourceRect?.[3]) figure.classList.add('driving-lidar');
    const caption = document.createElement('figcaption');
    if (item.kind === 'style') { const italic = document.createElement('i'); italic.textContent = `"${item.label}"`; caption.append(italic); }
    else caption.textContent = item.label;
    figure.append(view.box, caption); (item.kind === 'sensor' ? row.sensors : row.results).append(figure);
    return view;
  }
});

const urbanTimeline = $('#urban-timeline'), urbanTime = $('#urban-time');
function updateUrbanTime(meta, seconds) {
  const index = Math.min(meta.hours.length - 1, Math.max(0, Math.floor(seconds * meta.fps + .00001)));
  const minutes = Math.round(meta.hours[index] * 60);
  urbanTime.textContent = `${String(Math.floor(minutes / 60)).padStart(2, '0')}:${String(minutes % 60).padStart(2, '0')}`;
  urbanTimeline.value = String(index); urbanTimeline.max = String(meta.hours.length - 1); urbanTimeline.disabled = false;
  urbanTimeline.style.setProperty('--played', `${index / (meta.hours.length - 1) * 100}%`);
  urbanTimeline.setAttribute('aria-valuetext', `${urbanTime.textContent} local solar time`);
  $('#urban-replay').disabled = false;
}
function renderUrbanDetails(meta) {
  for (const plot of meta.plots) {
    const figure = document.createElement('figure'); figure.className = 'urban-plot'; figure.dataset.plotId = plot.id;
    const button = document.createElement('button'); button.className = 'figure-expand'; button.type = 'button';
    button.dataset.image = plot.image; button.dataset.caption = plot.label; button.setAttribute('aria-label', `Enlarge ${plot.label.toLowerCase()}`);
    const image = document.createElement('img'); image.src = plot.image; image.alt = plot.label; image.loading = 'lazy'; image.width = image.height = 665; button.append(image);
    const caption = document.createElement('figcaption'); caption.textContent = plot.label;
    const legend = document.createElement('div'); legend.className = 'urban-legend';
    const colorbar = document.createElement('img'); colorbar.src = plot.colorbar; colorbar.alt = ''; colorbar.loading = 'lazy'; colorbar.width = 512; colorbar.height = 16;
    const ticks = document.createElement('div');
    for (const value of [plot.limits[0], 0 < plot.limits[0] || plot.limits[0] === 0 ? (plot.limits[0] + plot.limits[1]) / 2 : 0, plot.limits[1]]) {
      const label = document.createElement('span'); label.textContent = `${value > 0 && plot.limits[0] < 0 ? '+' : ''}${value}${plot.units === 'h' ? ' h' : ''}`; ticks.append(label);
    }
    legend.append(colorbar, ticks); figure.append(button, caption, legend); $('#urban-plots').append(figure);
  }
  const metrics = meta.metrics;
  for (const [value, label] of [
    [`${Math.round(metrics.public_m2_gain_ge1h).toLocaleString()} m²`, 'Public space gaining at least 1 hour of winter sun'],
    [`${metrics.public_mean_svf_before.toFixed(2)} → ${metrics.public_mean_svf_after.toFixed(2)}`, 'Mean sky view factor · before → after']
  ]) {
    const item = document.createElement('div'), number = document.createElement('strong'), description = document.createElement('span');
    number.textContent = value; description.textContent = label; item.append(number, description); $('#urban-metrics').append(item);
  }
}
window.planopolisUrban = mountAtlasGallery({
  manifest: 'assets/applications/urban-analysis.json', root: $('#urban-gallery'), source: $('#urban-source'), toggle: $('#urban-toggle'), status: $('#urban-status'),
  playLabel: 'Play', pauseLabel: 'Pause', onFrame: updateUrbanTime,
  renderItem(item, index, meta) {
    if (index === 0) renderUrbanDetails(meta);
    const card = document.createElement('div'); card.className = 'urban-case'; card.dataset.caseId = item.id;
    const title = document.createElement('h4'); title.textContent = item.label;
    const body = document.createElement('div'); body.className = 'urban-case-body';
    const inputs = document.createElement('div'); inputs.className = 'urban-inputs';
    for (const [key, label] of [['semantic', 'Semantic'], ['height', 'Height']]) {
      const figure = document.createElement('figure'), image = document.createElement('img'), caption = document.createElement('figcaption');
      image.src = meta.layouts[item.id][key]; image.alt = `${item.label} ${label.toLowerCase()} input layout`; image.loading = 'lazy'; image.width = image.height = 256;
      const map = document.createElement('div'); map.className = 'urban-input-map'; map.append(image);
      const outline = meta.masks.edit.outline;
      if (outline) {
        const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
        svg.setAttribute('viewBox', outline.view_box.join(' ')); svg.classList.add('urban-edit-outline');
        svg.setAttribute('role', 'img'); svg.setAttribute('aria-label', 'Removed building footprint');
        const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
        path.setAttribute('d', outline.path_d); path.setAttribute('fill', 'none'); path.setAttribute('stroke', outline.stroke);
        path.setAttribute('stroke-width', outline.stroke_width); path.setAttribute('vector-effect', 'non-scaling-stroke'); path.setAttribute('stroke-linejoin', 'round');
        svg.append(path); map.append(svg);
      }
      caption.textContent = label; figure.append(map, caption); inputs.append(figure);
    }
    const figure = document.createElement('figure'); figure.className = 'appearance-panel urban-shadow';
    const view = atlasPanel(item, meta, `${item.label}: semantic scene with winter shadows`);
    const caption = document.createElement('figcaption'); caption.textContent = 'Semantics + winter shadows'; figure.append(view.box, caption);
    body.append(inputs, figure); card.append(title, body); $('#urban-cases').append(card);alignUrbanPanels(body,inputs);return view;
  }
});
let requestedUrbanFrame = null, urbanSeeking = false;
urbanTimeline.addEventListener('input', async () => {
  requestedUrbanFrame = Number(urbanTimeline.value);
  if (urbanSeeking) return;
  urbanSeeking = true;
  try {
    while (requestedUrbanFrame !== null) {
      const frame = requestedUrbanFrame; requestedUrbanFrame = null;
      await window.planopolisUrban.seek(frame / window.planopolisUrban.meta().fps);
    }
  } finally { urbanSeeking = false; }
});
$('#urban-replay').addEventListener('click', async () => { await window.planopolisUrban.seek(0); await window.planopolisUrban.play(); });

// Load the 3D engine only when the method section is near the viewport.
const methodRoot = $('#method-animation');
let methodPromise = null, methodController = null;
async function loadMethodAnimation() {
  if (methodPromise) return methodPromise;
  methodPromise = import('./method-animation.js').then(({ mountMethodAnimation }) => mountMethodAnimation(methodRoot, { autoplay: !saveData })).then(controller => {
    methodController = controller; return controller;
  }).catch(error => {
    console.warn('3D method preview:', error);
    $('#method-loading').textContent = 'Static view · 3D preview unavailable';
    $('#method-phase-title').textContent = 'Semantic mesh';
    $('#method-phase-description').textContent = 'A generated semantic mesh from the matching neighborhood.';
    for (const label of methodRoot.querySelectorAll('.method-map-label')) label.hidden = true;
    for (const button of document.querySelectorAll('#method-animation button,[data-method-seek]')) button.disabled = true;
    return null;
  });
  return methodPromise;
}
const methodObserver = new IntersectionObserver(([entry]) => {
  if (!entry.isIntersecting || saveData) return;
  methodObserver.disconnect(); loadMethodAnimation();
}, { rootMargin: '180px', threshold: 0 });
methodObserver.observe(methodRoot);
$('#method-play').addEventListener('click', async () => {
  if (methodController) return;
  const controller = await loadMethodAnimation(); if (controller) controller.play();
});
for (const button of document.querySelectorAll('[data-method-seek]')) button.addEventListener('click', async () => {
  const controller = await loadMethodAnimation();
  if (controller) controller.seek(Number(button.dataset.methodSeek));
});

// A timeline below the teaser; the image itself toggles playback.
const teaser = $('#teaser-video'), teaserTimeline = $('#teaser-timeline'), teaserTime = $('#teaser-time');
const teaserPlay = $('#teaser-play'), teaserReplay = $('#teaser-replay');
let teaserInView = false, teaserUserPaused = false, teaserManual = false, teaserScrubbing = false;
const formatTime = seconds => `${Math.floor(Math.max(0, seconds) / 60)}:${String(Math.floor(Math.max(0, seconds) % 60)).padStart(2, '0')}`;
function updateTeaserTime() {
  const duration = Number.isFinite(teaser.duration) ? teaser.duration : 0;
  teaserTimeline.max = String(duration); teaserTimeline.disabled = duration <= 0;
  teaserReplay.disabled = duration <= 0;
  if (!teaserScrubbing) teaserTimeline.value = String(teaser.currentTime || 0);
  const time = teaserScrubbing ? Number(teaserTimeline.value) : teaser.currentTime || 0;
  teaserTimeline.style.setProperty('--played', `${duration > 0 ? Math.min(100, Math.max(0, time / duration * 100)) : 0}%`);
  teaserTime.textContent = `${formatTime(time)} / ${formatTime(duration)}`;
  teaserTimeline.setAttribute('aria-valuetext', `${formatTime(time)} of ${formatTime(duration)}`);
}
function teaserPlaybackLabel() {
  teaserPlay.textContent = teaser.paused ? 'Play' : 'Pause';
  teaserPlay.setAttribute('aria-label', `${teaser.paused ? 'Play' : 'Pause'} teaser video`);
  teaser.setAttribute('aria-label', `Planopolis teaser video. Click or press Space to ${teaser.paused ? 'play' : 'pause'}.`);
}
function resumeTeaser() {
  if (teaserInView && !modalOpen && !document.hidden && !teaserUserPaused && (teaserManual || (!reduceMotion.matches && !saveData))) teaser.play().catch(teaserPlaybackLabel);
  else teaser.pause();
}
new IntersectionObserver(([entry]) => { teaserInView = entry.isIntersecting; resumeTeaser(); }, { threshold: .12 }).observe(teaser);
function toggleTeaser() { teaserManual = true; teaserUserPaused = !teaser.paused; resumeTeaser(); }
teaserPlay.addEventListener('click', toggleTeaser);
teaserReplay.addEventListener('click', () => { teaserManual = true; teaserUserPaused = false; teaserScrubbing = false; teaser.currentTime = 0; updateTeaserTime(); resumeTeaser(); });
teaser.addEventListener('click', toggleTeaser);
teaser.addEventListener('keydown', event => { if (event.code === 'Space' || event.code === 'Enter') { event.preventDefault(); toggleTeaser(); } });
teaser.addEventListener('play', teaserPlaybackLabel); teaser.addEventListener('pause', teaserPlaybackLabel);
for (const event of ['loadedmetadata', 'durationchange', 'timeupdate', 'seeked']) teaser.addEventListener(event, updateTeaserTime);
teaserTimeline.addEventListener('pointerdown', () => { teaserScrubbing = true; });
teaserTimeline.addEventListener('input', () => { teaser.currentTime = Number(teaserTimeline.value); updateTeaserTime(); });
for (const event of ['change', 'pointerup', 'pointercancel']) teaserTimeline.addEventListener(event, () => { teaserScrubbing = false; updateTeaserTime(); });

const galleryDialog = $('#gallery-dialog'), bibtexDialog = $('#bibtex-dialog');
function resumeAllMedia() { resumeTeaser(); for (const gallery of mediaGalleries) gallery.resume(); }
function openDialog(dialog) { modalOpen = true; teaser.pause(); for (const source of document.querySelectorAll('.atlas-source')) source.pause(); dialog.showModal(); }
document.addEventListener('click', event => {
  const button = event.target.closest('.figure-expand');
  if (!button) return;
  $('#gallery-image').src = button.dataset.image; $('#gallery-image').alt = button.dataset.caption;
  $('#gallery-caption').textContent = button.dataset.caption; openDialog(galleryDialog);
});
for (const dialog of [galleryDialog, bibtexDialog]) {
  dialog.querySelector('.dialog-close').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', event => {
    if (event.target !== dialog) return;
    const r = dialog.getBoundingClientRect();
    if (event.clientX < r.left || event.clientX > r.right || event.clientY < r.top || event.clientY > r.bottom) dialog.close();
  });
  dialog.addEventListener('close', () => { modalOpen = false; resumeAllMedia(); });
}
for (const button of document.querySelectorAll('[data-open-bibtex]')) button.addEventListener('click', () => openDialog(bibtexDialog));
for (const button of document.querySelectorAll('.copy-bibtex')) button.addEventListener('click', async () => {
  const text = $('.bibtex code').textContent;
  try {
    if (navigator.clipboard && window.isSecureContext) await navigator.clipboard.writeText(text);
    else {
      const area = document.createElement('textarea'); area.value = text; area.style.cssText = 'position:fixed;left:-9999px;top:0';
      (bibtexDialog.open ? bibtexDialog : document.body).append(area); area.focus(); area.select();
      const copied = document.execCommand('copy'); area.remove(); if (!copied) throw Error('Copy unavailable');
    }
    button.textContent = 'Copied'; $('#copy-status').textContent = 'BibTeX copied to clipboard.';
    setTimeout(() => button.textContent = 'Copy BibTeX', 1800);
  } catch { button.textContent = 'Select text to copy'; $('#copy-status').textContent = 'Select the citation and copy it manually.'; }
});
for (const button of document.querySelectorAll('[data-comparison]')) button.addEventListener('click', () => {
  for (const tab of document.querySelectorAll('[data-comparison]')) {
    const active = tab === button; tab.classList.toggle('selected', active); tab.setAttribute('aria-pressed', String(active));
    $('#comparison-' + tab.dataset.comparison).hidden = !active;
  }
});
document.addEventListener('visibilitychange', resumeAllMedia);
reduceMotion.addEventListener('change', resumeAllMedia);
