// The "Composite" tab: pick two images, trace the curves, place the real necklace.
// Points are stored in the pixels of the original images.
const blankComposite = () => ({
  portrait:"", necklace:"", guide:"", neckCurve:[], necklaceCurve:[], hidden:[], box:null, mode:"curve",
  zoom:{neck:520, lace:520}, size:1, match_guide_colour:0.3, shadow:0.45, hair_darkness:70, end_fade:0.04, end_shade:0, side_narrow:0, soften:0, grain:0, pendant:[], laceMode:"curve", pixel_scale:0, min_brightness:40, keep_red:false, fine_chain:false, result:null
});
let comp = blankComposite();

function choices(key, extra){
  const seen = new Map();
  if(key === "guide") DB.runs.forEach(r => r.output && r.model !== "Composite (real photo)" && seen.set(r.output, `Output of R${r.id}`));
  else {
    DB.cases.forEach(c => c[key] && seen.set(c[key], c.name));
    DB.composites.forEach(c => { const f = c[key === "person" ? "portrait" : "necklace"]; if(f && !seen.has(f)) seen.set(f, c.name); });
  }
  if(extra && !seen.has(extra)) seen.set(extra, "Uploaded just now");
  return [...seen];
}

function compositeView(){
  const select = (id,label,key,value,empty) => `<label>${label}<select id="${id}"><option value="">${empty}</option>${opts(choices(key,value), value)}</select></label>`;
  const upl = (id,label) => `<label>${label}<input type="file" id="${id}" accept="image/png,image/jpeg,image/webp"></label>`;
  const slider = (k,label,min,max,step) => `<label>${label}: <output id="o_${k}">${comp[k]}</output><input type="range" data-k="${k}" min="${min}" max="${max}" step="${step}" value="${comp[k]}"></label>`;
  const editor = (id,title,help,tools) => `<fieldset style="flex:1 1 480px;min-width:0"><legend>${title}</legend><small>${help}</small>
    <div class="row" style="align-items:center">${tools}<button type="button" data-undo="${id}">Undo point</button><button type="button" data-clear="${id}">Clear</button>
    <label>Zoom<input type="range" data-zoom="${id}" min="360" max="1800" step="20" value="${comp.zoom[id]}"></label></div>
    <div style="overflow:auto;max-height:640px"><canvas id="c_${id}" style="touch-action:none;cursor:crosshair"></canvas></div></fieldset>`;
  return `<p>Puts the <b>real necklace photo</b> on a portrait. No AI redraws it and it uses no GPU. Works with gold pieces on a plain grey background.</p>
  <fieldset><legend>1. Images</legend>
    <div class="row">${select("cp","Portrait","person",comp.portrait,"choose")}${upl("up","or upload a portrait")}</div>
    <div class="row">${select("cn","Necklace","product",comp.necklace,"choose")}${upl("un","or upload a necklace")}</div>
    <div class="row">${select("cg","Match gold colour to (optional)","guide",comp.guide,"keep product colour")}
      <label>Saved setups<select id="cs"><option value="">load one...</option>${opts(DB.composites.map(c=>[c.id,c.name]))}</select></label></div>
  </fieldset>
  <div class="row">
    ${editor("lace","2. Trace the necklace","Click 6 or more points from one clasp to the other, along the middle of the band or chain. Start at the LEFT clasp. Pendant piece? Choose 'Pendant outline' and click around the pendant (leave the chain outside).",
      `<button type="button" data-lace="curve" class="${comp.laceMode==="curve"?"on":""}">Trace</button><button type="button" data-lace="pendant" class="${comp.laceMode==="pendant"?"on":""}">Pendant outline</button>`)}
    ${editor("neck","3. Draw where it sits","Click from the LEFT side of the neck, down across the chest, up to the right side. 'Hide area': click around a spot where the necklace should be hidden (behind neck or hair).",
      `<button type="button" data-mode="curve" class="${comp.mode==="curve"?"on":""}">Neck curve</button><button type="button" data-mode="hide" class="${comp.mode==="hide"?"on":""}">Hide area</button>`)}
  </div>
  <fieldset><legend>4. Adjust and generate</legend>
    <div class="row">${slider("size","Thickness",0.6,1.5,0.05)}${slider("shadow","Shadow",0,0.9,0.05)}${slider("match_guide_colour","Colour match",0,1,0.05)}
      ${slider("hair_darkness","Hair in front (0 = off)",0,150,5)}${slider("end_fade","Fade at ends",0,0.15,0.01)}${slider("end_shade","Darken sides",0,0.7,0.05)}${slider("side_narrow","Narrow sides",0,0.6,0.05)}${slider("pixel_scale","Real size (0 = fit whole necklace to curve)",0,1.5,0.05)}${slider("min_brightness","Remove dark background",40,160,5)}</div>
    <label style="flex-direction:row;align-items:center"><input type="checkbox" id="red" ${comp.keep_red?"checked":""}> Keep red stones</label>
    <label style="flex-direction:row;align-items:center"><input type="checkbox" id="fine" ${comp.fine_chain?"checked":""}> Thin chain</label>
    <button type="button" class="primary" id="go">Generate</button> <span id="status"></span>
  </fieldset>
  <div id="result">${resultHtml()}</div>`;
}

function resultHtml(){
  const r = comp.result;
  if(!r) return "";
  return `<h2>Result</h2><div class="grid">
    <div class="card">${img(r.closeup,"Close-up")}<small>Close-up</small></div>
    <div class="card">${img(r.output,"Full portrait")}<small>Full portrait</small></div>
    <div class="card">${img(r.cutout,"Necklace cut-out")}<small>Cut-out (check nothing is missing)</small></div>
    <div class="card">${img(comp.necklace,"Product photo")}<small>Product photo</small></div></div>
    <p class="row"><a href="/images/${esc(r.output)}" download="composite-full.jpg">Download full</a> <a href="/images/${esc(r.closeup)}" download="composite-closeup.png">Download close-up</a></p>
    <p><button type="button" id="saveSetup">Save this setup</button> <button type="button" id="saveRun">Add to experiment log</button></p>`;
}

function curvePath(ctx, p){
  ctx.beginPath(); ctx.moveTo(...p[0]);
  for(let i = 0; i < p.length-1; i++){
    const a = p[i-1] || p[i], b = p[i], c = p[i+1], d = p[i+2] || c;
    ctx.bezierCurveTo(b[0]+(c[0]-a[0])/6, b[1]+(c[1]-a[1])/6, c[0]-(d[0]-b[0])/6, c[1]-(d[1]-b[1])/6, c[0], c[1]);
  }
  ctx.stroke();
}

const loaded = {};
function picture(file){
  if(!file) return Promise.resolve(null);
  return loaded[file] ||= new Promise((ok,no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = "/images/" + file; });
}

async function draw(id){
  const canvas = $("#c_" + id);
  const file = id === "lace" ? comp.necklace : comp.portrait;
  const image = await picture(file);
  if(!canvas?.isConnected) return;
  if(!image){ canvas.width = canvas.height = 0; return; }
  const k = comp.zoom[id] / image.naturalWidth;
  canvas.width = comp.zoom[id]; canvas.height = Math.round(image.naturalHeight * k);
  const ctx = canvas.getContext("2d");
  ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
  const scaled = list => list.map(([x,y]) => [x*k, y*k]);
  const line = (list,color,closed) => {
    const p = scaled(list);
    ctx.strokeStyle = color; ctx.lineWidth = 2;
    if(p.length > 1){
      if(closed){ ctx.beginPath(); p.forEach((q,i) => i ? ctx.lineTo(...q) : ctx.moveTo(...q)); ctx.closePath(); ctx.fillStyle = "#f004"; ctx.fill(); ctx.stroke(); }
      else curvePath(ctx, p);
    }
    p.forEach((q,i) => { ctx.fillStyle = i ? color : "#fff"; ctx.beginPath(); ctx.arc(q[0], q[1], 4, 0, 7); ctx.fill(); ctx.stroke(); });
  };
  if(id === "lace"){
    line(comp.necklaceCurve, "#00e5ff");
    if(comp.pendant.length) line(comp.pendant, "#fc0", comp.pendant.length > 2);
  }
  else { comp.hidden.forEach(h => line(h, "#f33", true)); line(comp.neckCurve, "#00e5ff"); }
}

const activeList = id => {
  if(id === "lace") return comp.necklaceCurve;
  if(comp.mode === "curve") return comp.neckCurve;
  if(!comp.hidden.length) comp.hidden.push([]);
  return comp.hidden.at(-1);
};

function wireEditor(id){
  const canvas = $("#c_" + id);
  let dragging = null;
  const at = async e => {
    const image = await picture(id === "lace" ? comp.necklace : comp.portrait);
    const box = canvas.getBoundingClientRect(), k = image.naturalWidth / box.width;
    return {p:[Math.round((e.clientX-box.left)*k), Math.round((e.clientY-box.top)*k)], near:8*k};
  };
  canvas.onpointerdown = async e => {
    canvas.setPointerCapture(e.pointerId);
    const {p,near} = await at(e);
    if(id === "lace" && comp.laceMode === "pendant"){
      comp.pendant.push(p); changed(id); return;
    }
    const lists = id === "lace" ? [comp.necklaceCurve] : comp.mode === "curve" ? [comp.neckCurve] : comp.hidden;
    for(const list of lists){
      const hit = list.find(q => Math.hypot(q[0]-p[0], q[1]-p[1]) < near);
      if(hit){ dragging = hit; return; }
    }
    activeList(id).push(p); dragging = activeList(id).at(-1);
    changed(id);
  };
  canvas.onpointermove = async e => {
    if(!dragging) return;
    const target = dragging, {p} = await at(e);
    target[0] = p[0]; target[1] = p[1];
    changed(id);
  };
  canvas.onpointerup = () => dragging = null;
}

function changed(id){
  if(id === "neck" && comp.mode === "curve") comp.box = null;   // recompute the crop
  draw(id);
}

// A square crop around the neck curve, kept inside the portrait.
function cropBox(image){
  const xs = comp.neckCurve.map(p=>p[0]), ys = comp.neckCurve.map(p=>p[1]);
  const w = Math.max(...xs)-Math.min(...xs), h = Math.max(...ys)-Math.min(...ys);
  const side = Math.round(Math.min(Math.max(w,h)*1.6, image.naturalWidth, image.naturalHeight));
  const clamp = (v,max) => Math.round(Math.max(0, Math.min(v, max)));
  const x = clamp((Math.max(...xs)+Math.min(...xs))/2 - side/2, image.naturalWidth-side);
  const y = clamp((Math.max(...ys)+Math.min(...ys))/2 - side/2, image.naturalHeight-side);
  return [x, y, x+side, y+side];
}

async function generate(){
  if(!comp.portrait || !comp.necklace) throw new Error("Choose a portrait and a necklace.");
  if(comp.necklaceCurve.length < 4 || comp.neckCurve.length < 4) throw new Error("Both curves need at least 4 points.");
  const person = await picture(comp.portrait), lace = await picture(comp.necklace);
  const box = comp.box || cropBox(person);
  const shift = ([x,y]) => [x-box[0], y-box[1]];
  const ys = comp.neckCurve.map(p=>p[1]-box[1]);
  const top = Math.min(...ys), height = Math.max(...ys)-top;
  comp.result = await api("/api/composite", JSON.stringify({
    portrait:comp.portrait, necklace:comp.necklace, guide:comp.guide,
    neck_box:box, neck_curve:comp.neckCurve.map(shift), hidden_areas:comp.hidden.filter(h=>h.length>2).map(h=>h.map(shift)),
    necklace_width:lace.naturalWidth, necklace_curve:comp.necklaceCurve,
    size:comp.size, shadow:comp.shadow, match_guide_colour:comp.match_guide_colour,
    hair_darkness:comp.hair_darkness, hair_limit:Math.round(top + 0.35*height), end_fade:comp.end_fade,
    end_shade:comp.end_shade, side_narrow:comp.side_narrow, soften:comp.soften, grain:comp.grain,
    pixel_scale:comp.pixel_scale, min_brightness:comp.min_brightness, keep_red:comp.keep_red,
    pendant:comp.pendant.length > 2 ? comp.pendant : null, fine_chain:comp.fine_chain
  }));
  comp.box = box;
}

function setupRecord(name){
  const {portrait,necklace,guide,neckCurve,necklaceCurve,hidden,box,size,match_guide_colour,shadow,hair_darkness,end_fade,end_shade,side_narrow,soften,grain,pendant,pixel_scale,min_brightness,keep_red,fine_chain,result} = comp;
  return {name,portrait,necklace,guide,neckCurve,necklaceCurve,hidden,box,size,match_guide_colour,shadow,hair_darkness,end_fade,end_shade,side_narrow,soften,grain,pendant,pixel_scale,min_brightness,keep_red,fine_chain,result};
}

async function addToLog(){
  let found = DB.cases.find(c => c.person === comp.portrait && c.product === comp.necklace);
  let case_id = found?.id;
  if(!case_id){
    const name = prompt("Name for the new test case:");
    if(!name) return false;
    case_id = await store("cases", {name, product_type:"Necklace", hard:"", person:comp.portrait, product:comp.necklace});
  }
  const id = await store("runs", {case_id:+case_id, prompt_id:"", output:comp.result.output,
    date:new Date().toLocaleDateString("en-CA"), model:"Composite (real photo)", where:"Other",
    seed:"", resolution:"original", steps:"", time_sec:"", rewritten:"", keep:"", next:"",
    notes:"Real product photo placed by code (no AI).", s_product:"", s_face:"", s_body:"", s_real:""});
  alert("Added as run R" + id + ". Add your scores under All runs > Edit.");
  return true;
}

function wireComposite(){
  const redraw = () => { draw("lace"); draw("neck"); };
  const setImage = (key, file) => {
    if(key === "portrait"){ comp.portrait = file; comp.neckCurve = []; comp.hidden = []; comp.box = null; }
    else {
      comp.necklace = file;
      // Reuse the tracing done earlier for this necklace.
      const earlier = DB.composites.findLast(c => c.necklace === file);
      comp.necklaceCurve = structuredClone(earlier?.necklaceCurve || []);
      comp.pendant = structuredClone(earlier?.pendant || []);
    }
    comp.result = null; render();
  };
  $("#cp").onchange = e => setImage("portrait", e.target.value);
  $("#cn").onchange = e => setImage("necklace", e.target.value);
  $("#cg").onchange = e => comp.guide = e.target.value;
  $("#up").onchange = async e => e.target.files[0] && setImage("portrait", await upload(e.target.files[0]));
  $("#un").onchange = async e => e.target.files[0] && setImage("necklace", await upload(e.target.files[0]));
  $("#cs").onchange = e => {
    const saved = find("composites", e.target.value);
    if(!saved.id) return;
    const {id,name,...values} = structuredClone(saved);
    comp = {...blankComposite(), ...values}; render();
  };
  document.querySelectorAll("[data-mode]").forEach(b => b.onclick = () => {
    comp.mode = b.dataset.mode;
    if(comp.mode === "hide") comp.hidden.push([]);
    document.querySelectorAll("[data-mode]").forEach(x => x.classList.toggle("on", x === b));
  });
  document.querySelectorAll("[data-lace]").forEach(b => b.onclick = () => {
    comp.laceMode = b.dataset.lace;
    document.querySelectorAll("[data-lace]").forEach(x => x.classList.toggle("on", x === b));
  });
  $("#red").onchange = e => comp.keep_red = e.target.checked;
  $("#fine").onchange = e => comp.fine_chain = e.target.checked;
  document.querySelectorAll("[data-undo]").forEach(b => b.onclick = () => {
    const id = b.dataset.undo;
    if(id === "neck" && comp.mode === "hide"){
      while(comp.hidden.length && !comp.hidden.at(-1).length) comp.hidden.pop();
      comp.hidden.at(-1)?.pop();
    } else if(id === "lace" && comp.laceMode === "pendant") comp.pendant.pop();
    else activeList(id).pop();
    changed(id);
  });
  document.querySelectorAll("[data-clear]").forEach(b => b.onclick = () => {
    const id = b.dataset.clear;
    if(id === "lace"){ if(comp.laceMode === "pendant") comp.pendant = []; else comp.necklaceCurve = []; } else if(comp.mode === "hide") comp.hidden = []; else comp.neckCurve = [];
    changed(id);
  });
  document.querySelectorAll("[data-zoom]").forEach(z => z.oninput = () => { comp.zoom[z.dataset.zoom] = +z.value; draw(z.dataset.zoom); });
  document.querySelectorAll("[data-k]").forEach(s => s.oninput = () => { comp[s.dataset.k] = +s.value; $("#o_" + s.dataset.k).textContent = s.value; });
  wireEditor("lace"); wireEditor("neck"); redraw();

  const wireResult = () => {
    if(!comp.result) return;
    $("#saveSetup").onclick = async () => {
      const name = prompt("Name this setup:");
      if(!name) return;
      await store("composites", setupRecord(name)); await load();
    };
    $("#saveRun").onclick = async e => {
      e.target.disabled = true;
      if(await addToLog()) await load(); else e.target.disabled = false;
    };
  };
  $("#go").onclick = async () => {
    const button = $("#go"), status = $("#status");
    button.disabled = true; status.textContent = "Working... this can take up to a minute.";
    try{ await generate(); $("#result").innerHTML = resultHtml(); wireResult(); status.textContent = "Done."; }
    catch(err){ status.textContent = err.message; }
    button.disabled = false;
  };
  wireResult();
}
