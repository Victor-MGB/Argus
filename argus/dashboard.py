"""Self-contained HTML dashboard for the Argus live monitoring and testing.

No build tools, no npm — pure inline CSS + vanilla JS.  Served by
``argus.api`` at ``GET /``.
"""


def dashboard_html() -> str:
    return _HTML


_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Argus Dashboard</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#f5f5f5;color:#333;font-family:Arial,Helvetica,sans-serif;font-size:14px;height:100vh;overflow:hidden}

.header{background:#fff;border-bottom:1px solid #ddd;padding:12px 20px;display:flex;justify-content:space-between;align-items:center}
.header h1{font-size:16px;font-weight:600;color:#333}
.conn{font-size:12px;color:#999}
.conn.on{color:#4a9}
.conn.off{color:#c55}

.tabs{display:flex;gap:0;margin:0;padding:0 20px;background:#fff;border-bottom:1px solid #ddd}
.tab{padding:10px 18px;font-size:13px;color:#666;cursor:pointer;border-bottom:2px solid transparent;background:none}
.tab:hover{color:#333}
.tab.active{color:#333;border-bottom-color:#333;font-weight:600}

.main{height:calc(100vh - 90px);overflow:hidden}
.pane{display:none;width:100%;height:100%;overflow-y:auto}
.pane.active{display:flex}

/* live */
.live-wrap{display:grid;grid-template-columns:1fr 300px;width:100%;height:100%}
.cam{background:#111;display:flex;align-items:center;justify-content:center;position:relative;flex-direction:column}
.cam img{max-width:100%;max-height:100%;object-fit:contain}
.cam-info{position:absolute;top:12px;left:12px;background:rgba(0,0,0,.6);color:#fff;padding:6px 12px;border-radius:3px;font-size:12px}
.side{background:#fff;border-left:1px solid #ddd;overflow-y:auto;padding:16px}

/* upload zone */
.upload-zone{border:2px dashed #ccc;border-radius:8px;padding:40px 20px;text-align:center;cursor:pointer;transition:border-color .2s,background .2s;max-width:400px}
.upload-zone:hover{border-color:#999;background:#fafafa}
.upload-zone.dragover{border-color:#4a9;background:#f0faf5}
.upload-zone h3{font-size:14px;font-weight:600;color:#555;margin-bottom:6px}
.upload-zone p{font-size:12px;color:#999}
.upload-zone input{display:none}

/* processing bar */
.proc-bar{background:#fff;border:1px solid #ddd;border-radius:4px;padding:10px 14px;margin-top:12px;max-width:400px;font-size:12px}
.proc-bar .row{display:flex;justify-content:space-between;margin-bottom:4px}
.proc-bar .label{color:#888}
.proc-bar .val{font-weight:600}
.proc-bar .bar{height:4px;background:#eee;border-radius:2px;margin-top:6px;overflow:hidden}
.proc-bar .bar-fill{height:100%;background:#4a9;transition:width .3s}

/* sections */
.sec{margin-bottom:20px}
.sec h3{font-size:13px;font-weight:600;color:#555;margin-bottom:8px;text-transform:uppercase;letter-spacing:.5px}
.stat-row{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:12px}
.stat{background:#f9f9f9;border:1px solid #eee;padding:8px 10px;border-radius:3px}
.stat .k{font-size:11px;color:#888}
.stat .v{font-size:16px;font-weight:600;color:#333}

/* two-col */
.two{display:grid;grid-template-columns:1fr 1fr;width:100%;height:100%}
.two-l{border-right:1px solid #ddd;overflow-y:auto;padding:20px}
.two-r{overflow-y:auto;padding:20px}

/* forms */
label{font-size:12px;color:#666;display:block;margin-bottom:4px}
input[type=text],input[type=number]{width:100%;padding:7px 10px;border:1px solid #ccc;font-size:13px;border-radius:3px;margin-bottom:10px;background:#fff}
input:focus{outline:none;border-color:#999}
input[type=file]{font-size:12px;margin-bottom:10px}
.btn{padding:8px 16px;border:1px solid #ccc;border-radius:3px;cursor:pointer;font-size:13px;background:#fff;color:#333}
.btn:hover{background:#f0f0f0}
.btn:active{background:#e0e0e0}
.btn:disabled{opacity:.4;cursor:not-allowed}
.btn.primary{background:#333;color:#fff;border-color:#333}
.btn.primary:hover{background:#444}
.btn.green{background:#4a9;color:#fff;border-color:#4a9}
.btn.green:hover{background:#3a8}
.btn.red{background:#c55;color:#fff;border-color:#c55}
.btn.red:hover{background:#b44}

/* result box */
.out{background:#fff;border:1px solid #ddd;border-radius:3px;padding:12px;margin-top:10px;font-size:12px;max-height:400px;overflow-y:auto;white-space:pre-wrap;word-break:break-all;line-height:1.6;font-family:'Courier New',monospace}
.out .ok{color:#4a9}
.out .err{color:#c55}
.out .info{color:#888}

/* log entries */
.log-row{padding:5px 0;border-bottom:1px solid #f0f0f0;font-size:12px;line-height:1.4}
.log-row .t{color:#999}
.tag{display:inline-block;padding:1px 6px;border-radius:2px;font-size:10px;font-weight:600;margin:0 2px}
.tag.face{background:#e8f5e9;color:#2e7d32}
.tag.object{background:#ffebee;color:#c62828}
.tag.animal{background:#fff3e0;color:#e65100}
.no{color:#bbb;font-style:italic;font-size:12px}

/* notifications (bell) */
.notif{position:relative;display:flex;align-items:center}
.notif .bell{font-size:18px;cursor:pointer;padding:6px;border-radius:4px;user-select:none}
.notif .bell:hover{background:#f0f0f0}
.notif .badge{position:absolute;top:-2px;right:-4px;background:#c55;color:#fff;font-size:10px;font-weight:700;border-radius:8px;min-width:16px;height:16px;line-height:16px;text-align:center;padding:0 4px}
.notif-panel{display:none;position:absolute;right:0;top:34px;width:340px;max-height:420px;background:#fff;border:1px solid #ddd;border-radius:4px;box-shadow:0 4px 16px rgba(0,0,0,.12);z-index:1000;flex-direction:column}
.notif-panel.open{display:flex}
.notif-head{display:flex;justify-content:space-between;align-items:center;padding:10px 12px;border-bottom:1px solid #eee;font-weight:600;font-size:13px}
.notif-list{overflow-y:auto;max-height:360px}
.notif-item{padding:9px 12px;border-bottom:1px solid #f4f4f4;font-size:12px;line-height:1.4}
.notif-item.unread{background:#fef7f7}
.notif-item .t{color:#999;font-size:10px}
.notif-item .sev{display:inline-block;padding:1px 6px;border-radius:2px;font-size:9px;font-weight:700;margin-right:4px}
.notif-item .sev.high{background:#c62828;color:#fff}
.notif-item .sev.medium{background:#fb8c00;color:#fff}
.notif-item .sev.info{background:#1565c0;color:#fff}
.notif-empty{color:#bbb;font-style:italic;font-size:12px;padding:16px 12px;text-align:center}

.prev{max-width:100%;max-height:280px;border-radius:3px;margin:8px 0;display:none;border:1px solid #ddd}

#reconnecting{display:none;position:fixed;inset:0;background:rgba(0,0,0,.7);z-index:999;align-items:center;justify-content:center;flex-direction:column;color:#fff}
#reconnecting.show{display:flex}
.spin{width:30px;height:30px;border:3px solid #555;border-top-color:#fff;border-radius:50%;animation:sp .8s linear infinite}
@keyframes sp{to{transform:rotate(360deg)}}
</style>
</head>
<body>

<div class="header">
  <h1>Argus</h1>
  <div style="display:flex;align-items:center;gap:16px">
    <span class="conn" id="conn">connecting...</span>
    <div class="notif">
      <span class="bell" id="bell" onclick="toggleNotifs(event)" title="Notifications">&#128276;<span class="badge" id="notif-badge" style="display:none">0</span></span>
      <div class="notif-panel" id="notif-panel">
        <div class="notif-head">
          <span>Notifications</span>
          <button class="btn" onclick="markNotifsRead()" style="font-size:11px;padding:2px 8px">Mark all read</button>
        </div>
        <div class="notif-list" id="notif-list"><div class="notif-empty">No notifications</div></div>
      </div>
    </div>
  </div>
</div>
<div class="tabs">
  <div class="tab active" onclick="go('live')">Live</div>
  <div class="tab" onclick="go('detect')">Detect</div>
  <div class="tab" onclick="go('face')">Enroll Face</div>
  <div class="tab" onclick="go('logs')">Logs</div>
  <div class="tab" onclick="go('health')">Health</div>
  <div class="tab" onclick="go('behaviour')">Behaviour</div>
</div>

<div class="main">

<!-- LIVE -->
<div class="pane active" id="p-live">
  <div class="live-wrap">
    <div class="cam" id="cam-area">
      <img id="feed" alt="" style="display:none"/>
      <video id="live-cam" autoplay playsinline style="display:none;width:100%;max-height:100%;object-fit:contain;background:#000"></video>
      <canvas id="live-cam-cvs" style="display:none"></canvas>
      <div id="upload-area">
        <div style="display:flex;gap:8px;margin-bottom:16px;justify-content:center">
          <button class="btn primary" id="mode-upload" onclick="switchMode('upload')" style="font-weight:600">Upload Video</button>
          <button class="btn" id="mode-camera" onclick="switchMode('camera')">Use Camera</button>
        </div>

        <!-- upload mode -->
        <div id="mode-upload-area">
          <div class="upload-zone" id="drop-zone" onclick="document.getElementById('vid-file').click()">
            <h3>Upload a video</h3>
            <p>MP4, AVI, MKV, MOV, WebM</p>
            <p style="margin-top:4px">or drag and drop here</p>
            <input type="file" id="vid-file" accept="video/*"/>
          </div>
          <div class="proc-bar" id="proc-bar" style="display:none">
            <div class="row"><span class="label">File</span><span class="val" id="p-file">--</span></div>
            <div class="row"><span class="label">Resolution</span><span class="val" id="p-res">--</span></div>
            <div class="row"><span class="label">Duration</span><span class="val" id="p-dur">--</span></div>
            <div class="row"><span class="label">Frames</span><span class="val" id="p-frames">--</span></div>
            <div class="bar"><div class="bar-fill" id="p-bar" style="width:0%"></div></div>
          </div>
        </div>

        <!-- camera mode -->
        <div id="mode-camera-area" style="display:none">
          <div class="upload-zone" id="cam-start-zone" onclick="startLiveCam()">
            <h3>Start Camera</h3>
            <p>Click to enable your webcam or phone camera</p>
          </div>
          <div id="cam-controls" style="display:none;margin-top:12px;text-align:center">
            <button class="btn green" id="cam-snap-btn" onclick="camSnapDetect()">Snap &amp; Detect</button>
            <button class="btn red" id="cam-stop-btn" onclick="stopLiveCam()" style="margin-left:4px">Stop Camera</button>
          </div>
          <div class="proc-bar" id="cam-proc" style="display:none;margin-top:12px">
            <div class="row"><span class="label">Mode</span><span class="val">Camera</span></div>
            <div class="row"><span class="label">Frames processed</span><span class="val" id="cam-count">0</span></div>
            <div class="row"><span class="label">Detections</span><span class="val" id="cam-dets">0</span></div>
          </div>
        </div>
      </div>
      <div class="cam-info" id="overlay" style="display:none"></div>
    </div>
    <div class="side">
      <div class="sec">
        <h3>Pipeline</h3>
        <div class="stat-row">
          <div class="stat"><div class="k">FPS</div><div class="v" id="s-fps">--</div></div>
          <div class="stat"><div class="k">Uptime</div><div class="v" id="s-uptime">--</div></div>
          <div class="stat"><div class="k">Frames</div><div class="v" id="s-frames">--</div></div>
          <div class="stat"><div class="k">Skip</div><div class="v" id="s-skip">--</div></div>
        </div>
      </div>
      <div class="sec">
        <h3>Behaviour</h3>
        <div class="stat-row">
          <div class="stat"><div class="k">Tracks</div><div class="v" id="s-tracks">--</div></div>
          <div class="stat"><div class="k">Occupancy</div><div class="v" id="s-occ">--</div></div>
          <div class="stat"><div class="k">Footfall In/Out</div><div class="v" id="s-foot">--</div></div>
          <div class="stat"><div class="k">Loitering</div><div class="v" id="s-loiter">--</div></div>
        </div>
      </div>
      <div class="sec">
        <h3>Latency</h3>
        <div id="lat-list" class="no">upload a video to start</div>
      </div>
      <div class="sec" style="flex:1;overflow-y:auto">
        <h3>Recent Detections</h3>
        <div id="log-list" class="no">upload a video to start</div>
      </div>
    </div>
  </div>
</div>

<!-- DETECT -->
<div class="pane" id="p-detect">
  <div class="two">
    <div class="two-l">
      <h2 style="font-size:15px;margin-bottom:10px">Object / Face Detection</h2>
      <p style="font-size:12px;color:#888;margin-bottom:14px">Upload an image to detect faces, persons, animals, and objects.</p>

      <label>Select Image</label>
      <input type="file" id="det-file" accept="image/*"/>
      <img id="det-prev" class="prev" alt=""/>
      <button class="btn primary" id="det-btn" onclick="doDetect()" disabled>Detect</button>
      <div id="det-out" class="out" style="display:none"></div>
    </div>
    <div class="two-r">
      <div class="sec">
        <h3>How it works</h3>
        <div style="font-size:12px;line-height:1.7;color:#666">
          <p><span class="tag face">face</span> YuNet ONNX model detects faces with confidence scores</p>
          <p style="margin-top:6px"><span class="tag object">object</span> YOLOv8n detects persons, animals, and 80 COCO classes</p>
          <p style="margin-top:14px">Each detection returns:</p>
          <ul style="margin-left:18px;margin-top:4px">
            <li><b>bbox</b> -- bounding box coordinates</li>
            <li><b>confidence</b> -- 0.0 to 1.0</li>
            <li><b>label</b> -- class name</li>
            <li><b>kind</b> -- face / object / animal</li>
            <li><b>source</b> -- which model detected it</li>
          </ul>
        </div>
      </div>
    </div>
  </div>
</div>

<!-- ENROLL FACE -->
<div class="pane" id="p-face">
  <div class="two">
    <div class="two-l">
      <h2 style="font-size:15px;margin-bottom:10px">Enroll Face in Watchlist</h2>
      <p style="font-size:12px;color:#888;margin-bottom:14px">Upload a photo of a person's face, give it a name, and enroll it.</p>

      <label>Select Image</label>
      <input type="file" id="face-file" accept="image/*"/>
      <img id="face-prev" class="prev" alt=""/>

      <label>Name</label>
      <input type="text" id="face-label" placeholder="e.g. John"/>

      <button class="btn green" id="face-btn" onclick="doEnroll()" disabled>Enroll Face</button>
      <div id="face-out" class="out" style="display:none"></div>
    </div>
    <div class="two-r">
      <div class="sec">
        <h3>How it works</h3>
        <div style="font-size:12px;line-height:1.7;color:#666">
          <p>1. YuNet detects the face bounding box</p>
          <p>2. ArcFace extracts a 512-dimensional embedding</p>
          <p>3. Embedding is saved as a .npz file</p>
          <p style="margin-top:14px"><b>Tips:</b></p>
          <ul style="margin-left:18px;margin-top:4px">
            <li>Face the camera directly</li>
            <li>Good lighting, no sunglasses</li>
            <li>One face visible at a time</li>
          </ul>
        </div>
      </div>
      <div class="sec" style="margin-top:20px">
        <h3>Enrolled Identities</h3>
        <button class="btn" onclick="loadWL()" style="margin-bottom:8px;font-size:11px">Refresh</button>
        <div id="wl-view" class="out">Click refresh to load...</div>
      </div>
    </div>
  </div>
</div>

<!-- LOGS -->
<div class="pane" id="p-logs">
  <div class="two">
    <div class="two-l">
      <h2 style="font-size:15px;margin-bottom:10px">Detection Logs</h2>
      <p style="font-size:12px;color:#888;margin-bottom:14px">View recent detection events.</p>

      <label>Entries</label>
      <input type="number" id="logs-n" value="30" min="1" max="500" style="width:100px"/>

      <button class="btn primary" onclick="loadLogs()">Load</button>
      <button class="btn" onclick="toggleAuto()" id="auto-btn" style="margin-left:4px">Auto: off</button>

      <div id="logs-out" class="out" style="display:none;margin-top:12px"></div>
    </div>
    <div class="two-r">
      <div class="sec">
        <h3>Alerts</h3>
        <button class="btn" onclick="loadAlerts()" style="margin-bottom:8px;font-size:11px">Load Alerts</button>
        <div id="alert-out" class="out">Click to load...</div>
      </div>
    </div>
  </div>
</div>

<!-- HEALTH -->
<div class="pane" id="p-health">
  <div class="two">
    <div class="two-l">
      <h2 style="font-size:15px;margin-bottom:10px">System Health</h2>

      <button class="btn primary" onclick="doHealth()" style="margin-bottom:10px">Check Health</button>
      <button class="btn primary" onclick="doStats()" style="margin-bottom:10px;margin-left:4px">Get Stats</button>

      <div id="health-out" class="out" style="display:none"></div>

      <div class="sec" style="margin-top:20px">
        <h3>Environment</h3>
        <div style="font-size:12px;line-height:1.8;color:#666">
          <p><b>Version:</b> <span id="env-ver">--</span></p>
        </div>
      </div>
    </div>
    <div class="two-r">
      <div class="sec">
        <h3>Quick Test</h3>
        <div style="font-size:12px;line-height:1.8;color:#666">
          <p>Run these from a terminal:</p>
          <div class="out" style="margin-top:8px;font-size:11px">
<span class="info"># Detect objects in an image</span>
curl -X POST http://localhost:8000/detect -F "file=@photo.jpg"

<span class="info"># Upload a video</span>
curl -X POST http://localhost:8000/upload -F "file=@video.mp4"

<span class="info"># Enroll a face</span>
curl -X POST http://localhost:8000/verify-face -F "file=@face.jpg" -F "label=Alice"

<span class="info"># Behaviour summary (loitering / footfall / occupancy)</span>
curl http://localhost:8000/behaviour

<span class="info"># Dashboard notifications</span>
curl http://localhost:8000/notifications

<span class="info"># Check health</span>
curl http://localhost:8000/health

<span class="info"># Pipeline stats</span>
curl http://localhost:8000/stats
          </div>
        </div>
      </div>
    </div>
  </div>
</div>

<!-- BEHAVIOUR -->
<div class="pane" id="p-behaviour">
  <div class="two">
    <div class="two-l">
      <h2 style="font-size:15px;margin-bottom:10px">Behaviour Analytics</h2>
      <p style="font-size:12px;color:#888;margin-bottom:14px">Loitering, line-crossing footfall and occupancy derived from tracked objects.</p>

      <button class="btn primary" onclick="loadBehaviour()" style="margin-bottom:8px">Refresh</button>
      <button class="btn green" onclick="setBehaviourDefaults()" style="margin-bottom:8px">Load Default Zones/Line</button>
      <button class="btn red" onclick="resetBehaviour()" style="margin-bottom:8px">Reset Counters</button>

      <div class="stat-row" style="margin-top:10px">
        <div class="stat"><div class="k">Occupancy</div><div class="v" id="b-occ">--</div></div>
        <div class="stat"><div class="k">Footfall In / Out</div><div class="v" id="b-foot">--</div></div>
        <div class="stat"><div class="k">Loitering</div><div class="v" id="b-loiter">--</div></div>
        <div class="stat"><div class="k">Dwell Threshold</div><div class="v" id="b-dwell">--</div></div>
      </div>

      <div id="bhv-out" class="out" style="display:none;margin-top:10px"></div>
    </div>
    <div class="two-r">
      <div class="sec">
        <h3>Configured Zones &amp; Lines</h3>
        <div id="bhv-config" class="out">No analytics configured yet.</div>
      </div>
      <div class="sec" style="margin-top:20px">
        <h3>Recent Behaviour Events</h3>
        <div id="bhv-events" class="out">No events yet.</div>
      </div>
    </div>
  </div>
</div>

</div>

<div id="reconnecting"><div class="spin"></div><p style="margin-top:12px;font-size:13px">Reconnecting...</p></div>

<script>
/* --- tab switching --- */
function go(n){
  document.querySelectorAll('.tab').forEach(function(t){t.classList.remove('active')});
  document.querySelectorAll('.pane').forEach(function(p){p.classList.remove('active')});
  var m={live:0,detect:1,face:2,logs:3,health:4,behaviour:5};
  document.querySelectorAll('.tab')[m[n]].classList.add('active');
  document.getElementById('p-'+n).classList.add('active');
  if(n==='behaviour')loadBehaviour();
  if(n==='logs')loadLogs();
}

function fmt(s){var h=Math.floor(s/3600),m=Math.floor((s%3600)/60),sc=Math.floor(s%60);return(h?h+'h ':'')+(m?m+'m ':'')+sc+'s'}

/* --- file preview helper --- */
function prevFile(inp,imgId,btnId){
  inp.addEventListener('change',function(){
    if(inp.files&&inp.files[0]){
      var r=new FileReader();
      r.onload=function(e){var im=document.getElementById(imgId);im.src=e.target.result;im.style.display='block'};
      r.readAsDataURL(inp.files[0]);
      if(btnId)document.getElementById(btnId).disabled=false;
    }
  });
}
prevFile(document.getElementById('det-file'),'det-prev','det-btn');
prevFile(document.getElementById('face-file'),'face-prev','face-btn');

/* ========================================
   VIDEO UPLOAD
   ======================================== */
var dropZone=document.getElementById('drop-zone');
var vidInput=document.getElementById('vid-file');

dropZone.addEventListener('dragover',function(e){e.preventDefault();dropZone.classList.add('dragover')});
dropZone.addEventListener('dragleave',function(){dropZone.classList.remove('dragover')});
dropZone.addEventListener('drop',function(e){
  e.preventDefault();dropZone.classList.remove('dragover');
  if(e.dataTransfer.files.length)uploadVideo(e.dataTransfer.files[0]);
});
vidInput.addEventListener('change',function(){if(vidInput.files.length)uploadVideo(vidInput.files[0])});

function uploadVideo(file){
  var bar=document.getElementById('proc-bar');
  bar.style.display='block';
  document.getElementById('p-file').textContent=file.name;
  document.getElementById('p-res').textContent='uploading...';
  document.getElementById('p-dur').textContent='--';
  document.getElementById('p-frames').textContent='--';
  document.getElementById('p-bar').style.width='30%';

  var fd=new FormData();fd.append('file',file);
  fetch('/upload',{method:'POST',body:fd})
    .then(function(r){return r.json()})
    .then(function(d){
      if(d.detail){
        document.getElementById('p-res').textContent='Error: '+d.detail;
        document.getElementById('p-bar').style.width='0%';
        return;
      }
      var v=d.video;
      document.getElementById('p-res').textContent=v.resolution;
      document.getElementById('p-dur').textContent=v.duration+'s';
      document.getElementById('p-frames').textContent=v.frame_count;
      document.getElementById('p-bar').style.width='100%';

      /* show live feed */
      document.getElementById('feed').style.display='block';
      document.getElementById('upload-area').querySelector('.upload-zone').style.display='none';
      document.getElementById('overlay').style.display='block';
      /* reconnect WebSocket now that pipeline exists */
      window._argusReconnect();
    })
    .catch(function(e){
      document.getElementById('p-res').textContent='Upload failed: '+e;
      document.getElementById('p-bar').style.width='0%';
    });
}

/* --- upload status polling --- */
setInterval(function(){
  fetch('/upload/status').then(function(r){return r.json()}).then(function(d){
    if(!d.uploaded)return;
    var s=d.stats||{};
    var total=s.frames_total||0;
    var vid=d.video||{};
    var vc=vid.frame_count||1;
    var pct=Math.min(100,Math.round((total/vc)*100));
    var bar=document.getElementById('p-bar');
    if(bar&&bar.style.width!=='0%')bar.style.width=pct+'%';
  }).catch(function(){});
},5000);

/* ========================================
   MODE SWITCHING (Upload vs Camera)
   ======================================== */
function switchMode(mode){
  document.getElementById('mode-upload').className=mode==='upload'?'btn primary':'btn';
  document.getElementById('mode-camera').className=mode==='camera'?'btn primary':'btn';
  document.getElementById('mode-upload-area').style.display=mode==='upload'?'block':'none';
  document.getElementById('mode-camera-area').style.display=mode==='camera'?'block':'none';
  if(mode==='upload'){
    stopLiveCam();
  }
}

/* ========================================
   CAMERA MODE
   ======================================== */
var _liveStream=null,_camFrameCount=0,_camLoop=null;

function startLiveCam(){
  if(!navigator.mediaDevices||!navigator.mediaDevices.getUserMedia){
    alert('Camera not supported in this browser. Use Upload mode instead.');
    return;
  }
  navigator.mediaDevices.getUserMedia({
    video:{facingMode:'user',width:{ideal:1280},height:{ideal:720}},
    audio:false
  }).then(function(stream){
    _liveStream=stream;
    var vid=document.getElementById('live-cam');
    vid.srcObject=stream;
    vid.style.display='block';
    document.getElementById('upload-area').querySelector('.upload-zone').style.display='none';
    document.getElementById('cam-controls').style.display='block';
    document.getElementById('cam-proc').style.display='block';
    document.getElementById('overlay').style.display='block';
    _camFrameCount=0;
    /* auto-detect mode: capture and send frames every 500ms */
    _camLoop=setInterval(camAutoDetect,500);
  }).catch(function(e){
    alert('Could not access camera: '+e.message);
  });
}

function camAutoDetect(){
  if(!_liveStream)return;
  var vid=document.getElementById('live-cam');
  if(!vid.videoWidth)return;
  var cvs=document.getElementById('live-cam-cvs');
  cvs.width=vid.videoWidth;
  cvs.height=vid.videoHeight;
  cvs.getContext('2d').drawImage(vid,0,0);
  cvs.toBlob(function(blob){
    if(!blob)return;
    _camFrameCount++;
    document.getElementById('cam-count').textContent=_camFrameCount;
    var fd=new FormData();
    fd.append('file',blob,'frame.jpg');
    fetch('/process-frame',{method:'POST',body:fd})
      .then(function(r){return r.json()})
      .then(function(d){
        if(d.image){
          document.getElementById('feed').src='data:image/jpeg;base64,'+d.image;
          document.getElementById('feed').style.display='block';
          document.getElementById('live-cam').style.display='none';
          var n=d.detections||[];
          document.getElementById('cam-dets').textContent=n.length;
          var mt=n.filter(function(x){return x.match_label}).length;
          var threat=d.threat_level||'none';
          var threatBadge=threat!=='none'?'<span style="background:'+
            (threat==='critical'?'#c00':threat==='high'?'#e53935':threat==='medium'?'#fb8c00':'#43a047')+
            ';color:#fff;padding:2px 6px;border-radius:2px;font-size:11px;margin-left:6px">'+threat.toUpperCase()+'</span>':'';
          document.getElementById('overlay').innerHTML=n.length+' detection'+(n.length!==1?'s':'')+(mt?' | '+mt+' matched':'')+threatBadge;
        }
      }).catch(function(){});
  },'image/jpeg',0.6);
}

function camSnapDetect(){
  if(!_liveStream)return;
  var vid=document.getElementById('live-cam');
  if(!vid.videoWidth){alert('Camera not ready');return}
  var cvs=document.getElementById('live-cam-cvs');
  cvs.width=vid.videoWidth;
  cvs.height=vid.videoHeight;
  cvs.getContext('2d').drawImage(vid,0,0);
  cvs.toBlob(function(blob){
    if(!blob)return;
    var fd=new FormData();
    fd.append('file',blob,'snap.jpg');
    fetch('/process-frame',{method:'POST',body:fd})
      .then(function(r){return r.json()})
      .then(function(d){
        if(d.image){
          document.getElementById('feed').src='data:image/jpeg;base64,'+d.image;
          document.getElementById('feed').style.display='block';
          document.getElementById('live-cam').style.display='none';
          if(_camLoop){clearInterval(_camLoop);_camLoop=null}
        }
      }).catch(function(e){alert('Error: '+e)});
  },'image/jpeg',0.8);
}

function stopLiveCam(){
  if(_camLoop){clearInterval(_camLoop);_camLoop=null}
  if(_liveStream){
    _liveStream.getTracks().forEach(function(t){t.stop()});
    _liveStream=null;
  }
  var vid=document.getElementById('live-cam');
  if(vid){vid.srcObject=null;vid.style.display='none'}
  var zone=document.getElementById('cam-start-zone');
  if(zone)zone.style.display='';
  var ctrl=document.getElementById('cam-controls');
  if(ctrl)ctrl.style.display='none';
  var proc=document.getElementById('cam-proc');
  if(proc)proc.style.display='none';
}

/* ========================================
   DETECT
   ======================================== */
function doDetect(){
  var f=document.getElementById('det-file').files[0];
  if(!f)return;
  var b=document.getElementById('det-btn'),o=document.getElementById('det-out');
  b.disabled=true;b.textContent='Detecting...';
  o.style.display='block';o.innerHTML='Running detection...';
  var fd=new FormData();fd.append('file',f);
  fetch('/detect',{method:'POST',body:fd}).then(function(r){return r.json()}).then(function(d){
    if(d.detail){o.innerHTML='Error: '+d.detail;b.disabled=false;b.textContent='Detect';return}
    var ds=d.detections||[],h='Found '+ds.length+' detection'+(ds.length!==1?'s':'')+'\n\n';
    ds.forEach(function(det,i){
      var cat=det.category||'object';
      var catColor=cat==='weapon'?'#c62828':cat==='person'?'#2e7d32':cat==='vehicle'?'#1565c0':cat==='animal'?'#e65100':cat==='suspicious'?'#6a1b9a':'#555';
      h+='#'+(i+1)+' ';
      h+='<span class="tag '+det.kind+'">'+det.kind+'</span> ';
      h+='<span style="background:'+catColor+';color:#fff;padding:1px 4px;border-radius:2px;font-size:9px">'+cat.toUpperCase()+'</span> ';
      h+=det.label+' '+(det.confidence*100).toFixed(1)+'% ';
      h+='from '+det.source+'\n';
      h+='  bbox: ['+det.bbox.map(function(v){return v.toFixed(1)}).join(', ')+']\n';
      if(det.match_label)h+='  matched: '+det.match_label+' ('+det.match_similarity.toFixed(3)+')\n';
      if(det.threat_level&&det.threat_level!=='none')h+='  THREAT: '+det.threat_level+' - '+det.threat_reason+'\n';
      h+='\n';
    });
    if(!ds.length)h='No detections found.';
    o.innerHTML=h;b.disabled=false;b.textContent='Detect';
  }).catch(function(e){o.innerHTML='Error: '+e;b.disabled=false;b.textContent='Detect'});
}

/* ========================================
   ENROLL FACE
   ======================================== */
function doEnroll(){
  var f=document.getElementById('face-file').files[0];
  var lbl=document.getElementById('face-label').value.trim();
  if(!lbl){alert('Enter a name');return}
  if(!f){alert('Select an image file');return}
  var b=document.getElementById('face-btn'),o=document.getElementById('face-out');
  b.disabled=true;b.textContent='Enrolling...';
  o.style.display='block';o.innerHTML='Extracting embedding...';
  var fd=new FormData();fd.append('file',f);fd.append('label',lbl);
  fetch('/verify-face',{method:'POST',body:fd}).then(function(r){return r.json()}).then(function(d){
    if(d.detail){o.innerHTML='Error: '+d.detail;b.disabled=false;b.textContent='Enroll Face';return}
    var h='';
    if(d.enrolled){
      h='Enrolled: '+d.label+'\n';
      h+='Embedding dim: '+d.embedding_dim+'\n';
      if(d.similarity_to_existing!=null)h+='Similarity to existing: '+d.similarity_to_existing.toFixed(4);
      else h+='First enrollment';
    }else h='Failed: '+d.reason;
    o.innerHTML=h;b.disabled=false;b.textContent='Enroll Face';
  }).catch(function(e){o.innerHTML='Error: '+e;b.disabled=false;b.textContent='Enroll Face'});
}

/* ========================================
   WATCHLIST
   ======================================== */
function loadWL(){
  var o=document.getElementById('wl-view');o.innerHTML='Loading...';
  fetch('/logs?limit=200').then(function(r){return r.json()}).then(function(evts){
    var ls={};
    evts.forEach(function(e){(e.detections||[]).forEach(function(d){if(d.match_label)ls[d.match_label]=(ls[d.match_label]||0)+1})});
    var k=Object.keys(ls);
    if(!k.length){o.innerHTML='No matches yet. Enroll faces first.';return}
    var h='Identities seen:\n\n';
    k.forEach(function(n){h+='  '+n+' -- '+ls[n]+' match'+(ls[n]!==1?'es':'')+'\n'});
    o.innerHTML=h;
  }).catch(function(e){o.innerHTML=''+e});
}

/* ========================================
   LOGS
   ======================================== */
var _auto=null;
function loadLogs(){
  var n=document.getElementById('logs-n').value||30;
  var o=document.getElementById('logs-out');o.style.display='block';o.innerHTML='Loading...';
  fetch('/logs?limit='+n).then(function(r){return r.json()}).then(function(evts){
    if(!evts.length){o.innerHTML='No entries yet.';return}
    var h=evts.length+' events\n\n';
    evts.slice().reverse().forEach(function(e){
      var t=new Date(e.timestamp*1000).toLocaleTimeString();
      h+=t+' frame#'+e.frame_index+'\n';
      (e.detections||[]).forEach(function(d){
        var cat=d.category||'object';
        h+='  <span class="tag '+d.kind+'">'+d.kind+'</span> ';
        h+='<span style="font-size:9px;color:#888">'+cat.toUpperCase()+'</span> ';
        h+=d.label+' '+(d.confidence*100).toFixed(0)+'%';
        if(d.match_label)h+=' --> '+d.match_label;
        h+='\n';
      });
      h+='\n';
    });
    o.innerHTML=h;
  }).catch(function(e){o.innerHTML=''+e});
}
function toggleAuto(){
  var b=document.getElementById('auto-btn');
  if(_auto){clearInterval(_auto);_auto=null;b.textContent='Auto: off';return}
  b.textContent='Auto: on';loadLogs();_auto=setInterval(loadLogs,8000);
}

/* ========================================
   ALERTS
   ======================================== */
function loadAlerts(){
  var o=document.getElementById('alert-out');o.innerHTML='Loading...';
  fetch('/alerts?limit=50').then(function(r){return r.json()}).then(function(as){
    if(!as.length){o.innerHTML='No alerts configured.';return}
    var h=as.length+' alerts\n\n';
    as.forEach(function(a){
      var t=new Date(a.timestamp*1000).toLocaleTimeString();
      h+='['+a.rule+'] '+t+' '+a.detection_kind+': '+a.label+' '+(a.confidence*100).toFixed(0)+'%';
      if(a.match_label)h+=' --> '+a.match_label;
      h+='\n';
    });
    o.innerHTML=h;
  }).catch(function(e){o.innerHTML=''+e});
}

/* ========================================
   HEALTH
   ======================================== */
function doHealth(){
  var o=document.getElementById('health-out');o.style.display='block';o.innerHTML='Checking...';
  fetch('/health').then(function(r){return r.json()}).then(function(d){
    o.innerHTML='Status: '+d.status+'\nVersion: '+d.version;
    document.getElementById('env-ver').textContent=d.version;
  }).catch(function(e){o.innerHTML=''+e});
}
function doStats(){
  var o=document.getElementById('health-out');o.style.display='block';o.innerHTML='Loading...';
  fetch('/stats').then(function(r){return r.json()}).then(function(d){
    if(d.error){o.innerHTML=d.error;return}
    var h='FPS: '+(d.fps||0).toFixed(1)+'\n';
    h+='Frames: '+(d.frames_total||0)+'\n';
    h+='Skipped: '+(d.frames_skipped||0)+'\n';
    h+='Skip rate: '+(d.skip_rate_pct||0).toFixed(1)+'%\n';
    h+='Uptime: '+fmt(d.uptime_s||0)+'\n\n';
    var st=d.stages||{},k=Object.keys(st);
    if(k.length){h+='Stage Latencies:\n';
      k.forEach(function(n){var v=st[n];h+='  '+n+': mean='+(v.mean_ms||0).toFixed(1)+'ms p50='+(v.p50_ms||0).toFixed(1)+'ms p95='+(v.p95_ms||0).toFixed(1)+'ms ('+v.calls+' calls)\n'});
    }
    o.innerHTML=h;
  }).catch(function(e){o.innerHTML=''+e});
}

/* ========================================
   BEHAVIOUR
   ======================================== */
function renderFoot(fb){
  document.getElementById('s-tracks').textContent=fb.tracks!=null?fb.tracks:'--';
  document.getElementById('s-occ').textContent=fb.occupancy!=null?fb.occupancy:'--';
  document.getElementById('s-foot').textContent=(fb.footfall_in!=null&&fb.footfall_out!=null)?(fb.footfall_in+' / '+fb.footfall_out):'--';
  document.getElementById('s-loiter').textContent=fb.active_loiterers!=null?fb.active_loiterers:'--';
}
function loadBehaviour(){
  fetch('/behaviour').then(function(r){return r.json()}).then(function(d){
    var fb=d.footfall||{};
    var tin=Object.keys(fb).reduce(function(a,k){return a+(fb[k].in||0)},0);
    var tout=Object.keys(fb).reduce(function(a,k){return a+(fb[k].out||0)},0);
    var occ=Object.keys(fb).reduce(function(a,k){return a+(fb[k].occupancy||0)},0);
    document.getElementById('b-occ').textContent=occ;
    document.getElementById('b-foot').textContent=tin+' / '+tout;
    document.getElementById('b-loiter').textContent=d.active_loiterers!=null?d.active_loiterers:'--';
    document.getElementById('b-dwell').textContent=d.dwell_threshold_s!=null?d.dwell_threshold_s+'s':'--';
    renderFoot({tracks:0,occupancy:occ,footfall_in:tin,footfall_out:tout,active_loiterers:d.active_loiterers});

    if(!d.enabled){document.getElementById('bhv-config').innerHTML='No analytics configured.';return}
    var cfg='';
    (d.zones||[]).forEach(function(z){cfg+='<span class="tag object">zone</span> '+z.name+' bbox ['+z.bbox.map(function(v){return v.toFixed(2)}).join(', ')+']\n'});
    (d.lines||[]).forEach(function(l){cfg+='<span class="tag face">line</span> '+l.name+' p1['+l.p1.map(function(v){return v.toFixed(2)}).join(',')+'] p2['+l.p2.map(function(v){return v.toFixed(2)}).join(',')+'] in-side='+l.inside_side+'\n'});
    document.getElementById('bhv-config').innerHTML=cfg||'Zones/lines configured.';

    var evts=d.recent_events||[];
    var h=evts.length?evts.length+' events\n\n':'';
    evts.forEach(function(e){
      var t=new Date(e.timestamp*1000).toLocaleTimeString();
      h+='['+e.kind+'] '+t+' track#'+e.track_id+' ('+e.label+')';
      if(e.zone_name)h+=' zone='+e.zone_name+' dwell='+e.dwell_s+'s';
      if(e.line_name)h+=' line='+e.line_name+' '+e.direction+' occ='+e.occupancy;
      h+='\n';
    });
    document.getElementById('bhv-events').innerHTML=h||'No behaviour events yet.';
    var o=document.getElementById('bhv-out');
    o.style.display='block';
    o.innerHTML=JSON.stringify(d,null,2);
  }).catch(function(e){document.getElementById('bhv-config').innerHTML=''+e});
}
function setBehaviourDefaults(){
  fetch('/behaviour/defaults',{method:'POST'}).then(function(r){return r.json()}).then(function(d){
    loadBehaviour();
  }).catch(function(e){alert('Error: '+e)});
}
function resetBehaviour(){
  fetch('/behaviour/reset',{method:'POST'}).then(function(r){return r.json()}).then(function(d){
    loadBehaviour();
  }).catch(function(e){alert('Error: '+e)});
}

/* ========================================
   NOTIFICATIONS (bell)
   ======================================== */
function loadNotifs(){
  fetch('/notifications?limit=30').then(function(r){return r.json()}).then(function(d){
    var items=d.items||[],unread=d.unread||0;
    var badge=document.getElementById('notif-badge');
    if(unread>0){badge.textContent=unread>99?'99+':unread;badge.style.display='block'}
    else{badge.style.display='none'}
    var list=document.getElementById('notif-list');
    if(!items.length){list.innerHTML='<div class="notif-empty">No notifications</div>';return}
    var h='';
    items.forEach(function(n){
      var t=new Date(n.ts*1000).toLocaleTimeString();
      h+='<div class="notif-item'+(n.unread?' unread':'')+'">';
      h+='<span class="sev '+n.severity+'">'+n.kind.toUpperCase()+'</span>';
      h+='<b>'+n.title+'</b> — '+n.message;
      h+='<div class="t">'+t+'</div></div>';
    });
    list.innerHTML=h;
  }).catch(function(){});
}
function toggleNotifs(ev){
  if(ev){ev.stopPropagation()}
  var p=document.getElementById('notif-panel');
  p.classList.toggle('open');
  if(p.classList.contains('open'))loadNotifs();
}
function markNotifsRead(){
  fetch('/notifications/read-all',{method:'POST'}).then(function(r){return r.json()}).then(function(){
    document.getElementById('notif-badge').style.display='none';
    loadNotifs();
  }).catch(function(){});
}
document.addEventListener('click',function(e){
  if(e.target.id!=='bell'&&e.target.closest('#notif-panel')===null){
    document.getElementById('notif-panel').classList.remove('open');
  }
});

/* ========================================
   WebSocket
   ======================================== */
(function(){
  var feed=document.getElementById('feed'),ov=document.getElementById('overlay'),
      st=document.getElementById('conn'),rc=document.getElementById('reconnecting'),
      ws,rd=500,_noPipeline=false;
  function connect(){
    if(_noPipeline)return;
    var pr=location.protocol==='https:'?'wss':'ws';
    ws=new WebSocket(pr+'://'+location.host+'/ws/stream');
    ws.onopen=function(){st.textContent='connected';st.className='conn on';rc.className='';rd=500};
    ws.onmessage=function(e){
      var m=JSON.parse(e.data);
      if(m.error){
        _noPipeline=true;
        st.textContent='no pipeline';
        st.className='conn off';
        ov.style.display='block';
        ov.innerHTML='<div style="text-align:center;color:#aaa;padding:20px"><div style="font-size:14px;margin-bottom:8px">'+m.error+'</div><div style="font-size:12px">Upload a video or use camera mode to start detection.</div></div>';
        ws.close();
        return;
      }
      feed.src='data:image/jpeg;base64,'+m.image;
      feed.style.display='block';
      var n=m.detections.length,mt=m.detections.filter(function(d){return d.match_label}).length;
      var threat=m.threat_level||'none';
      var threatBadge=threat!=='none'?'<span style="background:'+
        (threat==='critical'?'#c00':threat==='high'?'#e53935':threat==='medium'?'#fb8c00':'#43a047')+
        ';color:#fff;padding:2px 6px;border-radius:2px;font-size:11px;margin-left:6px">'+threat.toUpperCase()+'</span>':'';
      var bx=m.behaviour||null;
      var bxText='';
      if(bx){
        bxText+=' | <span style="color:#fb8c00">occ:'+bx.occupancy+'</span>';
        bxText+=' tracks:'+bx.tracks;
        if(bx.active_loiterers>0)bxText+=' <span style="color:#e53935">loiter:'+bx.active_loiterers+'</span>';
        renderFoot(bx);
      }
      ov.innerHTML=m.fps+' FPS | '+n+' detection'+(n!==1?'s':'')+(mt?' | '+mt+' matched':'')+bxText+threatBadge;
    };
    ws.onclose=function(){
      if(_noPipeline)return;
      st.textContent='disconnected';st.className='conn off';rc.className='show';
      setTimeout(function(){rd=Math.min(rd*1.5,5000);connect()},rd);
    };
    ws.onerror=function(){ws.close()};
  }
  window._argusReconnect=function(){_noPipeline=false;connect()};
  connect();

  setInterval(function(){
    fetch('/stats').then(function(r){return r.json()}).then(function(s){
      if(s.error)return;
      document.getElementById('s-fps').textContent=s.fps!=null?s.fps.toFixed(1):'--';
      document.getElementById('s-uptime').textContent=s.uptime_s!=null?fmt(s.uptime_s):'--';
      document.getElementById('s-frames').textContent=s.frames_total||'--';
      document.getElementById('s-skip').textContent=s.skip_rate_pct!=null?s.skip_rate_pct.toFixed(1)+'%':'--';
      var ll=document.getElementById('lat-list'),st=s.stages||{},k=Object.keys(st);
      if(!k.length){ll.innerHTML='<span class="no">no data</span>';return}
      var h='';
      k.forEach(function(n){var v=st[n];h+='<div style="display:flex;justify-content:space-between;font-size:12px;padding:3px 0;border-bottom:1px solid #f0f0f0"><span>'+n+'</span><span>'+(v.mean_ms||0).toFixed(1)+'ms</span></div>'});
      ll.innerHTML=h;
    }).catch(function(){});
  },5000);

  setInterval(function(){
    fetch('/logs?limit=20').then(function(r){return r.json()}).then(function(evts){
      var ll=document.getElementById('log-list');
      if(!evts.length){ll.innerHTML='<span class="no">no detections</span>';return}
      var h='';
      evts.slice().reverse().forEach(function(e){
        var t=new Date(e.timestamp*1000).toLocaleTimeString();
        (e.detections||[]).forEach(function(d){
          var cat=d.category||'object';
          var mt=d.match_label?' --> '+d.match_label:'';
          h+='<div class="log-row"><span class="t">'+t+'</span> <span class="tag '+d.kind+'">'+d.kind+'</span> <span style="font-size:9px;color:#888">'+cat.toUpperCase()+'</span> '+d.label+' '+(d.confidence*100).toFixed(0)+'%'+mt+'</div>';
        });
      });
      ll.innerHTML=h;
    }).catch(function(){});
  },8000);

  setInterval(function(){
    fetch('/behaviour').then(function(r){return r.json()}).then(function(d){
      if(!d.enabled)return;
      var fb=d.footfall||{};
      var tin=Object.keys(fb).reduce(function(a,k){return a+(fb[k].in||0)},0);
      var tout=Object.keys(fb).reduce(function(a,k){return a+(fb[k].out||0)},0);
      var occ=Object.keys(fb).reduce(function(a,k){return a+(fb[k].occupancy||0)},0);
      renderFoot({tracks:0,occupancy:occ,footfall_in:tin,footfall_out:tout,active_loiterers:d.active_loiterers});
    }).catch(function(){});
  },5000);

  setInterval(loadNotifs,3000);
})();
</script>
</body>
</html>"""
