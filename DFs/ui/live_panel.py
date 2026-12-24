"""Live-scan panel: ONE self-contained HTML/JS block (rendered with st.components.v1.html).

The browser pulls the MJPEG stream and polls the verdict straight from the local engine (src/live.py), so Streamlit
reruns never touch the video and the page animates the verdict itself (letters re-drop and the card flashes whenever the
verdict changes; ring, bars and numbers glide with CSS transitions)."""
from __future__ import annotations
import json

PANEL = r"""
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@500;800&family=Rajdhani:wght@400;600&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box}html,body{margin:0;background:transparent;color:#f6e7c1;font-family:'Rajdhani',system-ui,sans-serif}
.wrap{display:grid;grid-template-columns:minmax(0,3fr) minmax(0,2fr);gap:14px}
@media(max-width:760px){.wrap{grid-template-columns:1fr}}
.cam{position:relative;border:1px solid rgba(255,194,71,.45);border-radius:14px;overflow:hidden;background:#07010a;line-height:0;box-shadow:0 0 22px rgba(255,194,71,.18)}
.cam img{width:100%;height:auto;display:block;min-height:200px;background:#07010a}
.live{position:absolute;left:10px;bottom:10px;line-height:1;font:600 13px 'Rajdhani';background:rgba(10,4,8,.75);padding:5px 10px;border-radius:999px;border:1px solid rgba(255,42,61,.7)}
.live i{display:inline-block;width:9px;height:9px;border-radius:50%;background:#ff2a3d;box-shadow:0 0 10px #ff2a3d;margin-right:6px;animation:b 1s infinite}
@keyframes b{50%{opacity:.25}}
.card{--vc:#8a8a99;position:relative;border:1px solid var(--vc);border-radius:14px;padding:14px 16px;overflow:hidden;
  background:linear-gradient(135deg,rgba(255,42,61,.08),rgba(255,194,71,.05));transition:border-color .35s,box-shadow .35s;box-shadow:0 0 16px color-mix(in srgb,var(--vc) 30%,transparent)}
.card.flash{animation:fl .9s ease}
@keyframes fl{0%{box-shadow:0 0 0 0 var(--vc)}35%{box-shadow:0 0 44px 6px var(--vc)}100%{box-shadow:0 0 16px 0 transparent}}
.row{display:flex;align-items:center;gap:14px}
.ring{position:relative;width:96px;height:96px;flex:0 0 96px}.ring svg{width:100%;height:100%;transform:rotate(-90deg)}
.ring circle{fill:none;stroke-width:9}.ring .t{stroke:rgba(255,255,255,.09)}
.ring .a{stroke:var(--vc);stroke-linecap:round;filter:drop-shadow(0 0 5px var(--vc));transition:stroke-dashoffset .5s ease,stroke .35s}
.ring b{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font:800 20px Orbitron,sans-serif;color:var(--vc)}
.v{font:800 clamp(1.2rem,3.3vw,1.9rem) Orbitron,sans-serif;letter-spacing:.08em;color:var(--vc);text-shadow:0 0 12px var(--vc),0 0 30px var(--vc);line-height:1.15}
.v span{display:inline-block;animation:drop .5s cubic-bezier(.2,.9,.3,1.2) both;white-space:pre}
@keyframes drop{0%{opacity:0;transform:translateY(-22px) scale(1.4);filter:blur(5px)}100%{opacity:1;transform:none;filter:none}}
.reason{margin-top:10px;font-size:1.0rem;line-height:1.35;min-height:2.7em;transition:opacity .25s}
.bar{margin:5px 0}.bar div:first-child{display:flex;justify-content:space-between;font-size:.88rem}
.trk{height:9px;border-radius:7px;background:rgba(255,255,255,.08);overflow:hidden}.fill{height:100%;border-radius:7px;width:0;box-shadow:0 0 8px currentColor;transition:width .45s ease}
.people{margin-top:8px;display:flex;flex-wrap:wrap;gap:5px}
.person{display:inline-flex;align-items:center;gap:6px;padding:3px 10px;border:1px solid var(--pc);border-radius:999px;font-size:.84rem;background:rgba(255,255,255,.04)}
.person i{width:8px;height:8px;border-radius:50%;background:var(--pc);box-shadow:0 0 6px var(--pc)}
.chips{margin-top:8px}.chip{display:inline-block;padding:2px 9px;border:1px solid rgba(255,194,71,.45);border-radius:999px;margin:2px 4px 2px 0;font-size:.8rem}
.cam2{margin-top:10px;display:none}.cam2 img{width:100%;max-width:190px;border-radius:10px;border:1px solid rgba(255,194,71,.4);display:block;animation:fadein .5s}
@keyframes fadein{from{opacity:0}to{opacity:1}}
.snd{position:absolute;right:10px;bottom:10px;line-height:1;font:600 13px 'Rajdhani';color:#f6e7c1;cursor:pointer;background:rgba(10,4,8,.75);padding:5px 10px;border-radius:999px;border:1px solid rgba(255,194,71,.6)}
.snd:hover{background:rgba(255,194,71,.25)}
.err{display:none;margin-top:10px;padding:8px 12px;border:1px solid #ff2a3d;border-radius:10px;background:rgba(255,42,61,.12)}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
<div class="wrap">
 <div class="cam"><img id="vid" alt="live camera"><div class="live"><i></i>SCAN ACTIVE</div><button class="snd" id="snd" type="button" title="Mute / unmute the scanner sounds">&#128266; SOUND</button></div>
 <div>
  <div class="card" id="card"><div class="row">
    <div class="ring"><svg viewBox="0 0 100 100"><circle class="t" cx="50" cy="50" r="42"/><circle class="a" id="arc" cx="50" cy="50" r="42" stroke-dasharray="263.9" stroke-dashoffset="263.9"/></svg><b id="pct"></b></div>
    <div><div class="v" id="verdict">SCANNING</div></div></div>
   <div class="reason" id="reason">Scanning for a human face...</div>
   <div id="bars"></div>
   <div class="people" id="people"></div>
   <div class="chips"><span class="chip" id="c_fps"></span><span class="chip" id="c_ai"></span><span class="chip" id="c_lat"></span><span class="chip" id="c_faces"></span></div>
   <div class="cam2" id="cam2"><div style="font-size:.8rem;opacity:.8;margin-bottom:4px">LIVE GRAD-CAM</div><img id="camimg" alt="grad-cam"></div>
  </div>
  <div class="err" id="err"></div>
 </div>
</div>
<script>
const BASE=__BASE__, CLASSES=__CLASSES__, NAMES=__NAMES__, COLORS=__COLORS__;
const $=id=>document.getElementById(id);
$('vid').src=BASE+'/stream.mjpg';
$('bars').innerHTML=CLASSES.map(c=>`<div class="bar" style="color:${COLORS[c]}"><div><span>${NAMES[c]}</span><b id="p_${c}">0%</b></div><div class="trk"><div class="fill" id="f_${c}" style="background:${COLORS[c]}"></div></div></div>`).join('');
let last='', lastCam=-1, fails=0, lastReason='', muted=false;
const AUD=()=>{ try{ return window.parent.__dfdAudio||null; }catch(e){ return null; } };
$('snd').onclick=()=>{ muted=!muted; $('snd').innerHTML=muted?'&#128263; MUTED':'&#128266; SOUND'; const A=AUD(); if(A) A.exec({ev:'live_mute',value:muted}); };
function setVerdict(t){ $('verdict').innerHTML=[...t].map((ch,i)=>`<span style="animation-delay:${i*45}ms">${ch.replace('<','&lt;')}</span>`).join(''); }
async function tick(){
  try{
    const r=await fetch(BASE+'/state.json',{cache:'no-store'}); const s=await r.json(); fails=0;
    const card=$('card'); card.style.setProperty('--vc',s.color);
    { const A=AUD(); if(A){ if(s.running) A.exec({ev:'live_tick',value:{verdict:s.verdict,n_faces:s.n_faces}}); else A.exec({ev:'live_stop'}); } }
    if(s.label!==last){ setVerdict(s.label); card.classList.remove('flash'); void card.offsetWidth; card.classList.add('flash'); last=s.label; }
    $('arc').style.strokeDashoffset=263.9*(1-(s.confidence||0)); $('pct').textContent=s.confidence?Math.round(s.confidence*100)+'%':'';
    if(s.reason!==lastReason){ const el=$('reason'); el.style.opacity=0; setTimeout(()=>{el.textContent=s.reason; el.style.opacity=1;},120); lastReason=s.reason; }
    CLASSES.forEach(c=>{const v=(s.probs&&s.probs[c])||0; $('f_'+c).style.width=(v*100).toFixed(1)+'%'; $('p_'+c).textContent=(v*100).toFixed(1)+'%';});
    $('people').innerHTML=(s.faces||[]).map(f=>`<span class="person" style="--pc:${f.color}"><i></i>P${f.id} · ${String(f.label).replace(/</g,'&lt;')}${f.confidence?' '+Math.round(f.confidence*100)+'%':''}</span>`).join('');
    $('c_fps').textContent='video '+s.fps+' fps'; $('c_ai').textContent='AI '+s.ai_fps+' fps'; $('c_lat').textContent='latency '+Math.round(s.latency_ms)+' ms'; $('c_faces').textContent='faces '+s.n_faces;
    if(s.cam_seq>=0 && s.cam_seq!==lastCam && s.probs){ lastCam=s.cam_seq; $('camimg').src=BASE+'/cam.jpg?'+s.cam_seq; $('cam2').style.display='block'; } else if(!s.probs){ $('cam2').style.display='none'; }
    const e=$('err'); if(s.error && s.error!=='idle'){ e.style.display='block'; e.textContent=s.error; } else if(!s.running){ e.style.display='block'; e.textContent='Scanner stopped. Toggle ACTIVATE off and on to restart.'; } else e.style.display='none';
  }catch(x){ if(++fails>6){ const A=AUD(); if(A) A.exec({ev:'live_stop'}); const e=$('err'); e.style.display='block'; e.textContent='Lost connection to the scanner. Toggle ACTIVATE off and on to restart.'; } }
  setTimeout(tick, 250);
}
window.addEventListener('pagehide',()=>{ const A=AUD(); if(A) A.exec({ev:'live_stop'}); });
tick();
</script>
"""


def live_panel_html(engine) -> str:
    from utils.config import CLASSES, COLORS, DISPLAY
    base = f"http://127.0.0.1:{engine.port}/{engine.token}"
    return (PANEL.replace("__BASE__", json.dumps(base)).replace("__CLASSES__", json.dumps(CLASSES))
            .replace("__NAMES__", json.dumps({c: DISPLAY[c] for c in CLASSES}))
            .replace("__COLORS__", json.dumps({c: COLORS[c] for c in CLASSES})))
