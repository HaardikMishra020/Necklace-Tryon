// The "Boxes" tab: drag each bounding box on its crop, then save it as approved for testing.
// Boxes are [top, left, bottom, right] on a 0-1000 scale of the crop, as Klein reads them.
let boxKey = "", draft = null;

const boxRecord = () => DB.boxes.find(b => b.key === boxKey) || DB.boxes[0];

function boxesView(){
  if(!DB.boxes.length) return "<p>No boxes yet. Run composite/option_test/seed_boxes.py first.</p>";
  const rec = boxRecord();
  if(!draft || draft.key !== rec.key){ draft = structuredClone(rec); boxKey = rec.key; }
  const done = DB.boxes.filter(b => b.approved).length;
  return `<small>${done} of ${DB.boxes.length} boxes approved. Only approved boxes go into the next test.</small>
  <label>Case<select id="bk">${opts(DB.boxes.map(b => [b.key, (b.approved ? "✓ " : "○ ") + b.label]), rec.key)}</select></label>
  <div class="row" style="align-items:flex-start">
    <canvas id="bc" width="1000" height="1000" style="width:700px;max-width:100%;touch-action:none;border-radius:6px"></canvas>
    <div style="flex:1 1 240px">
      <p><small>Drag inside the box to move it. Drag an edge or corner to resize it.</small></p>
      <div class="row">${["Top","Left","Bottom","Right"].map((n,i) =>
        `<label style="flex:1 1 90px">${n}<input type="number" min="0" max="1000" data-edge="${i}" value="${draft.box[i]}"></label>`).join("")}</div>
      <p id="bsize"></p>
      <label style="flex-direction:row;align-items:center"><input type="checkbox" id="bends" ${draft.ends?"checked":""}> Tell Klein both ends go behind the neck</label>
      <label style="flex-direction:row;align-items:center"><input type="checkbox" id="bshow" checked> Show the other boxes and neck points</label>
      <p><small><span style="color:#2bd">Cyan</span>: your box. <span style="color:#36f">Blue</span>: the planner's.
        <span style="color:#f90">Orange</span>: my calculation. Pink and green dots: my neck points and notch.</small></p>
      <p><button id="bplan">Start from planner's</button> <button id="bcalc">Start from calculated</button> <button id="bundo">Undo changes</button></p>
      <p><button class="primary" id="bsave">Save and approve</button> <button id="bnext">Next case</button></p>
      <p id="bstatus">${rec.approved ? "Approved." : "Not approved yet."}</p>
    </div>
  </div>`;
}

function wireBoxes(){
  const canvas = $("#bc"); if(!canvas) return;
  const ctx = canvas.getContext("2d"), photo = new Image();
  const rect = (b, colour, width) => { ctx.strokeStyle = colour; ctx.lineWidth = width; ctx.strokeRect(b[1], b[0], b[3]-b[1], b[2]-b[0]); };
  const draw = () => {
    ctx.clearRect(0,0,1000,1000);
    ctx.drawImage(photo, 0, 0, 1000, 1000);
    if($("#bshow").checked){
      rect(draft.planner, "#36f", 3); rect(draft.calc, "#f90", 3);
      for(const [name, colour] of [["left","#f0f"],["right","#f0f"],["notch","#0d0"]]){
        ctx.fillStyle = colour; ctx.beginPath(); ctx.arc(...draft.points[name], 7, 0, 7); ctx.fill();
      }
    }
    const [t,l,b,r] = draft.box;
    rect(draft.box, "#000", 7); rect(draft.box, "#2bd", 4);
    ctx.fillStyle = "#2bd";
    for(const x of [l,(l+r)/2,r]) for(const y of [t,(t+b)/2,b]) if(x !== (l+r)/2 || y !== (t+b)/2) ctx.fillRect(x-8, y-8, 16, 16);
    const cm = v => (v * 0.022).toFixed(1);
    $("#bsize").textContent = `About ${cm(r-l)} cm wide and ${cm(b-t)} cm tall (estimate).`;
  };
  const changed = () => {
    document.querySelectorAll("[data-edge]").forEach(i => { if(i !== document.activeElement) i.value = draft.box[i.dataset.edge]; });
    $("#bstatus").textContent = "Changed, not saved yet.";
    draw();
  };
  photo.onload = draw;
  photo.src = `/crops/${draft.person}-crop.jpg`;

  const at = e => { const r = canvas.getBoundingClientRect(); return [(e.clientX-r.left)*1000/r.width, (e.clientY-r.top)*1000/r.height]; };
  let drag = null;
  canvas.onpointerdown = e => {
    const [x,y] = at(e), [t,l,b,r] = draft.box, near = 20;
    const within = x > l-near && x < r+near && y > t-near && y < b+near;
    if(!within) return;
    const edges = [Math.abs(y-t) < near, Math.abs(x-l) < near, Math.abs(y-b) < near, Math.abs(x-r) < near];
    drag = {x, y, box:[...draft.box], edges: edges.some(Boolean) ? edges : null};
    canvas.setPointerCapture(e.pointerId);
  };
  canvas.onpointermove = e => {
    if(!drag) return;
    const [x,y] = at(e), move = [y-drag.y, x-drag.x, y-drag.y, x-drag.x];
    let next;
    if(drag.edges) next = drag.box.map((v,i) => Math.round(Math.min(1000, Math.max(0, v + (drag.edges[i] ? move[i] : 0)))));
    else {
      const [t,l,b,r] = drag.box, dy = Math.round(Math.min(1000-b, Math.max(-t, move[0]))), dx = Math.round(Math.min(1000-r, Math.max(-l, move[1])));
      next = [t+dy, l+dx, b+dy, r+dx];
    }
    if(next[2]-next[0] >= 20 && next[3]-next[1] >= 20){ draft.box = next; changed(); }
  };
  canvas.onpointerup = canvas.onpointercancel = () => drag = null;

  document.querySelectorAll("[data-edge]").forEach(i => i.onchange = () => {
    const next = [...draft.box]; next[i.dataset.edge] = Math.round(Math.min(1000, Math.max(0, +i.value)));
    if(next[2]-next[0] >= 20 && next[3]-next[1] >= 20) draft.box = next;
    i.value = draft.box[i.dataset.edge]; changed();
  });
  $("#bshow").onchange = draw;
  $("#bends").onchange = e => { draft.ends = e.target.checked; changed(); };
  $("#bk").onchange = e => { boxKey = e.target.value; draft = null; render(); };
  $("#bplan").onclick = () => { draft.box = [...draft.planner]; changed(); };
  $("#bcalc").onclick = () => { draft.box = [...draft.calc]; changed(); };
  $("#bundo").onclick = () => { draft = null; render(); };
  $("#bnext").onclick = () => { const i = DB.boxes.findIndex(b => b.key === boxKey); boxKey = DB.boxes[(i+1) % DB.boxes.length].key; draft = null; render(); };
  $("#bsave").onclick = async () => {
    try{ await store("boxes", {...draft, approved:true}); draft = null; await load(); }
    catch(err){ $("#bstatus").textContent = "Not saved: " + err.message + " (restart server.py if it was already running)"; }
  };
}
