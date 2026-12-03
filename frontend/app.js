/* BoneScan research workspace. No patient images or results persist in browser storage. */
"use strict";
document.addEventListener("DOMContentLoaded", () => {
  const $ = id => document.getElementById(id);
  const canvas = $("pacsCanvas"), ctx = canvas.getContext("2d");
  const viewport = $("viewportContainer");
  const state = {busy:false, generation:0, file:null, result:null, raw:null, heatmap:null,
    layer:"composite", zoom:1, panX:0, panY:0, inverted:false, brightness:100,
    contrast:100, opacity:.45, threshold:.25, flash:false, width:0, height:0, dpr:1};
  const formatScore = n => typeof n === "number" && Number.isFinite(n) ? `${(n*100).toFixed(1)}%` : "—";
  const uri = s => /^(data:|blob:|\/)/.test(s) ? s : `data:image/jpeg;base64,${s}`;
  const detectorRegions = () => (state.result?.detections || []).filter(d =>
    ["yolo11_detector","yolov8s_seg_fracatlas"].includes(d.source));
  const shownRegions = () => detectorRegions().filter(d => Number(d.confidence) >= state.threshold);
  let previewUrl = null, health = null, healthFlight = null;

  function showError(message) {
    clearFindings();
    $("errorMessage").textContent=message; $("viewerError").hidden=false;
    $("analysisStatus").textContent="Unavailable"; $("viewerStatus").textContent="Analysis unavailable";
    $("triageCard").className="triage-alert-card idle";
    $("triageBadgeText").textContent="ANALYSIS UNAVAILABLE";
    $("findingTitle").textContent="Review the original image";
    $("findingDesc").textContent="No usable AI assessment is available for this study.";
    updateControls();render();
  }
  function setBusy(value) {
    state.busy=value; $("pacsLoader").hidden=!value;
    [$("btnUploadHeader"),$("btnBrowseDropzone"),$("fileInput"),$("btnRetry"),
      ...document.querySelectorAll(".sample-card")].forEach(b => b.disabled=value);
    updateControls();
  }
  function updateControls() {
    const loaded=!!state.raw;
    ["btnComposite","btnOriginal","btnInvertLut","btnPresetBone","btnResetView",
      "opacitySlider","brightnessSlider","confThresholdSlider"].forEach(id=>$(id).disabled=!loaded);
    $("btnHeatmap").disabled=!loaded || !state.heatmap;
    $("btnViewReportModal").disabled=!state.result?.report?.markdown;
    $("btnExportImage").disabled=!loaded || state.busy;
    $("btnRetry").disabled=state.busy || !state.file;
    $("canvasHint").hidden=!loaded; $("zoomLabel").hidden=!loaded;
  }
  function clearFindings() {
    state.result=null;state.heatmap=null;
    ["btnSaveResearch","btnDicomExport","btnWindow","windowCenter","windowWidth"].forEach(id=>$(id).disabled=true);
    $("reportModal").close(); $("reportTextContent").textContent="";
    $("researchPanel").open=false; $("probBarsContainer").replaceChildren();
    ["telemetryConf","telemetryAngle","telemetryFragments","telemetryCortical",
      "detectedRegions","neuralMasks","latencyHeader","siglipScore","detectorScore","segmenterScore"].forEach(id=>$(id).textContent="—");
    $("scoreNote").textContent="Model scores appear after analysis.";
    $("analysisWarnings").replaceChildren();$("analysisWarnings").hidden=true;
    $("confidenceFill").style.width="0%"; $("regionCount").textContent="0";
    $("researchSubtype").textContent="No estimate available";
    $("detectionList").replaceChildren();
    $("gleamerLegend").hidden=true;
  }
  function clearStudy(file) {
    state.generation++; state.file=file instanceof File ? file : null;state.raw=null;
    state.flash=false; state.zoom=1; state.panX=state.panY=0;
    if(previewUrl) {URL.revokeObjectURL(previewUrl);previewUrl=null;}
    clearFindings();$("studyResText").textContent="—";
    document.querySelector('.inspector-body').scrollTop=0;
    $("studyNameText").textContent=file.name; $("studyNameText").title=file.name;
    $("dicomBadge").hidden=true; $("viewerError").hidden=true;
    $("uploadDropzone").hidden=true; $("analysisStatus").textContent="Analyzing";
    $("viewerStatus").textContent="Analyzing the selected study";
    $("triageCard").className="triage-alert-card idle";
    $("triageBadgeText").textContent="ANALYSIS IN PROGRESS";
    $("findingTitle").textContent="Assessing the radiograph";
    $("findingDesc").textContent="The local models are processing this image.";
    setLayer("composite"); render();
  }
  function loadImage(source,generation) {
    return new Promise((resolve,reject)=>{
      const img=new Image();
      img.onload=()=>generation===state.generation ? resolve(img) : resolve(null);
      img.onerror=()=>reject(new Error("The returned image could not be displayed."));
      img.src=source;
    });
  }
  async function checkHealth() {
    if(healthFlight) return healthFlight;
    healthFlight=(async()=>{
      try {
        const r=await fetch("/api/health",{signal:AbortSignal.timeout(10000)});
        if(!r.ok) throw new Error("Engine unavailable");
        health=await r.json();
        const ready=health.ready ?? (health.models?.yolo11_detector && health.models?.siglip_classifier);
        $("hardwareStatus").textContent=ready ? (/CUDA/i.test(health.device || "") ? "Local GPU ready" : "Local CPU ready") : "Engine unavailable";
        $("hardwareDot").className=`status-indicator-dot ${ready?"online":"offline"}`;
        return !!ready;
      } catch {
        health=null; $("hardwareStatus").textContent="Engine offline";
        $("hardwareDot").className="status-indicator-dot offline"; return false;
      } finally {healthFlight=null;}
    })();
    return healthFlight;
  }
  async function analyze(file) {
    if(state.busy || !file) return;
    clearStudy(file);
    if(!/\.(png|jpe?g|dcm|dicom)$/i.test(file.name)) {state.file=null;showError("Choose a DICOM, PNG or JPEG file.");return;}
    if(!file.size || file.size>25*1024*1024) {state.file=null;showError("Choose a nonempty file no larger than 25 MB.");return;}
    setBusy(true);
    const generation=state.generation;
    let timer;
    try {
      if(!/\.dicom?$/i.test(file.name) && !/\.dcm$/i.test(file.name)) {
        previewUrl=URL.createObjectURL(file);
        loadImage(previewUrl,generation).then(img=>{if(img){state.raw=img;resize();}}).catch(()=>{});
      }
      if(!await checkHealth()) throw new Error("The required models are unavailable. Check the local server and model weights, then retry.");
      const controller=new AbortController();
      timer=setTimeout(()=>controller.abort(),60000);
      const body=new FormData();body.append("file",file);
      // Overlay threshold is a local viewing preference, never a classification input.
      const response=await fetch("/api/analyze",{method:"POST",body,signal:controller.signal});
      const result=await response.json().catch(()=>({}));
      if(!response.ok) throw new Error(typeof result.detail==="string" ? result.detail : "The study could not be analyzed.");
      if(generation!==state.generation) return;
      if(typeof result.is_broken!=="boolean" || result.status!=="success") throw new Error("The engine returned no usable assessment.");
      const source=result.visualizations?.original_base64;
      if(source) {
        const raw=await loadImage(uri(source),generation);
        if(generation!==state.generation || !raw) return;
        state.raw=raw;
      }
      if(!state.raw) throw new Error("No radiograph image was returned by the engine.");
      state.result=result;
      configureResearch(result);
      const heat=result.visualizations?.heatmap_base64;
      if(heat) {
        loadImage(uri(heat),generation).then(img=>{if(generation!==state.generation || !img || !state.result)return;state.heatmap=img;updateControls();render();}).catch(()=>{});
      }
      $("dicomBadge").hidden=!result.dicom_metadata?.modality;
      $("analysisStatus").textContent="Complete"; $("viewerStatus").textContent="Analysis complete · Human review required";
      $("studyResText").textContent=`${state.raw.naturalWidth} × ${state.raw.naturalHeight}`;
      $("reportTextContent").textContent=result.report?.markdown || "";
      updateResults();resetView();
    } catch(error) {
      if(generation===state.generation) showError(error.name==="AbortError" ? "The request timed out. The server may still be finishing this study. Retry when the engine is available." : error.message);
    } finally {
      clearTimeout(timer);
      if(generation===state.generation){setBusy(false);render();}
    }
  }
  async function loadSample(sample,button) {
    if(state.busy) return;
    clearStudy({name:sample.filename});
    setBusy(true);
    try {
      const r=await fetch(sample.url,{signal:AbortSignal.timeout(15000)});
      if(!r.ok) throw new Error("The sample could not be loaded.");
      const blob=await r.blob();
      document.querySelectorAll(".sample-card").forEach(b=>b.classList.toggle("active",b===button));
      setBusy(false);
      await analyze(new File([blob],sample.filename,{type:blob.type}));
    } catch(error) {setBusy(false);showError(error.message);}
  }
  async function loadSamples() {
    try {
      const r=await fetch("/api/samples",{signal:AbortSignal.timeout(10000)});
      if(!r.ok) throw new Error();
      const samples=await r.json(); $("sampleCount").textContent=String(samples.length);
      $("sampleList").replaceChildren();
      samples.forEach((s,i)=>{
        const button=document.createElement("button");button.className="sample-card";button.title=`Open ${s.filename}`;
        const img=document.createElement("img");img.alt="Sample radiograph";img.loading="lazy";
        if(!/\.dcm$/i.test(s.filename))img.src=s.url;
        const label=document.createElement("span");label.className="sample-name";label.textContent=s.filename;
        const index=document.createElement("span");index.className="sample-index";index.textContent=String(i+1).padStart(2,"0");
        button.append(img,label,index);button.addEventListener("click",()=>loadSample(s,button));$("sampleList").append(button);
      });
      if(!samples.length)$("sampleList").textContent="No sample studies available.";
    } catch {$("sampleList").textContent="Samples are unavailable. You can still open a local study.";}
  }
  function updateResults() {
    const r=state.result, positive=r.is_broken;
    $("triageCard").className=`triage-alert-card ${positive?"fracture":"normal"}`;
    $("triageBadgeText").textContent=positive?"AI FRACTURE ALERT":"NO AI FRACTURE ALERT";
    $("findingTitle").textContent=positive?"A closer review is needed":"No AI fracture alert";
    $("findingDesc").textContent=positive ? "The models found evidence associated with a fracture. Review the image and any supporting regions." : "The models did not trigger a fracture alert. This result does not rule out a fracture.";
    $("telemetryConf").textContent=formatScore(r.fracture_probability);
    $("confidenceFill").style.width=typeof r.fracture_probability==="number" ? `${Math.max(0,Math.min(100,r.fracture_probability*100))}%` : "0%";
    const scores=r.component_scores || {};
    [["siglipScore","siglip_probability"],["detectorScore","yolo_max_confidence"],["segmenterScore","seg_max_confidence"]].forEach(([id,key])=>$(id).textContent=scores[key]==null?"Unavailable":formatScore(scores[key]));
    $("scoreNote").textContent=r.calibration_status==="fitted" ? `Calibrated research probability; validation is exploratory. Decision threshold: ${formatScore(r.decision_threshold)}.` : "Uncalibrated model scores. Overlay threshold changes the display only.";
    const warnings=(r.warnings || []).filter(w=>!w.includes("not a fitted clinical probability"));
    if(positive && r.localization_status==="not_localized")warnings.unshift("Image-level alert without a detected location.");
    $("analysisWarnings").replaceChildren(...warnings.map(w=>{const p=document.createElement("p");p.textContent=w;return p;}));
    $("analysisWarnings").hidden=!warnings.length;
    $("latencyHeader").textContent=Number.isFinite(r.hardware?.inference_time_ms)?`${r.hardware.inference_time_ms.toFixed(0)} ms`:"—";
    $("detectedRegions").textContent=String(detectorRegions().length);
    $("neuralMasks").textContent=String(detectorRegions().filter(d=>d.segmentation_source==="yolov8s_seg_neural" && d.polygon?.length>=3).length);
    const research=r.research || r;
    const m=research.metrics || r.metrics || {};
    $("researchSubtype").textContent=positive && research.fracture_type ? `${research.fracture_type} estimate` : "No estimate available";
    $("telemetryAngle").textContent=positive && Number.isFinite(m.angle_degrees)?`${m.angle_degrees.toFixed(1)}°`:"—";
    $("telemetryFragments").textContent=positive && Number.isInteger(m.fragment_count)?String(m.fragment_count):"—";
    $("telemetryCortical").textContent=positive && typeof m.is_complete==="boolean"?(m.is_complete?"Complete (heuristic)":"Incomplete (heuristic)"):"—";
    $("probBarsContainer").replaceChildren();
    Object.entries(research.probabilities || {}).sort((a,b)=>b[1]-a[1]).forEach(([name,score])=>{
      if(!Number.isFinite(score))return;
      const row=document.createElement("div");row.className="prob-row";
      const header=document.createElement("div");header.className="prob-header";
      const label=document.createElement("span");label.textContent=name;
      const val=document.createElement("span");val.textContent=formatScore(score);
      header.append(label,val);const track=document.createElement("div");track.className="prob-track";
      const fill=document.createElement("div");fill.className="prob-fill";fill.style.width=`${Math.max(0,Math.min(100,score*100))}%`;
      track.append(fill);row.append(header,track);$("probBarsContainer").append(row);
    });
    updateEvidence();updateControls();
  }
  function configureResearch(result) {
    $("btnSaveResearch").disabled=!result.record_id;
    $("btnDicomExport").disabled=!result.record_id || !result.dicom_metadata?.sop_uid;
    const dicom=!!result.dicom_metadata?.sop_uid;
    ["btnWindow","windowCenter","windowWidth"].forEach(id=>$(id).disabled=!dicom);
    $("windowCenter").value=result.dicom_metadata?.window_center ?? 2048;
    $("windowWidth").value=result.dicom_metadata?.window_width ?? 4096;
  }
  async function api(url,options) {
    const response=await fetch(url,options);
    const data=await response.json();
    if(!response.ok)throw new Error(data.detail || "Request failed");
    return data;
  }
  const browser=$("researchBrowser");
  function browserButton(label, action) {
    const button=document.createElement("button");button.className="sample-card";button.textContent=label;
    button.addEventListener("click",()=>{if(state.busy)return;Promise.resolve(action()).catch(e=>$("viewerStatus").textContent=e.message);});
    browser.append(button);
  }
  const dicomValue=(row,tag)=>row[tag]?.Value?.[0] ?? "";
  $("btnPacs").addEventListener("click",async()=>{
    browser.textContent="Searching PACS?";
    try {
      const studies=await api("/api/pacs/studies");browser.replaceChildren();
      if(!studies.length)browser.textContent="No PACS studies found.";
      studies.forEach(row=>{const study=dicomValue(row,"0020000D");browserButton(`${dicomValue(row,"00100020")} ? ${dicomValue(row,"00080020")}`,async()=>{
        const series=await api(`/api/pacs/studies/${study}/series`);browser.replaceChildren();
        series.forEach(row=>{const seriesId=dicomValue(row,"0020000E");browserButton(`Series ${dicomValue(row,"00200011")} ${dicomValue(row,"0008103E")}`,async()=>{
          const instances=await api(`/api/pacs/studies/${study}/series/${seriesId}/instances`);browser.replaceChildren();
          instances.forEach(row=>{const instance=dicomValue(row,"00080018");browserButton(`Image ${dicomValue(row,"00200013")}`,async()=>{
            if(state.busy)return;clearStudy({name:instance+".dcm"});setBusy(true);
            const generation=state.generation;
            try {
              const r=await api(`/api/pacs/studies/${study}/series/${seriesId}/instances/${instance}/analyze`,{method:"POST"});
              await restoreResearch(r,generation);
            } catch(e){showError(e.message);} finally{setBusy(false);}
          });});
        });});
      });});
    }catch(e){browser.textContent=e.message;}
  });
  async function restoreResearch(r,generation) {
    const image=await loadImage(uri(r.visualizations.original_base64),generation);
    if(!image || generation!==state.generation)return;
    state.raw=image;state.result=r;configureResearch(r);
    $("reportTextContent").textContent=r.report?.markdown || "";
    $("dicomBadge").hidden=!r.dicom_metadata?.sop_uid;
    $("studyResText").textContent=`${image.naturalWidth} ? ${image.naturalHeight}`;
    updateResults();resize();
    $("analysisStatus").textContent="Research result";$("viewerStatus").textContent="Image result loaded";
  }
  $("btnHistory").addEventListener("click",async()=>{
    try {
      const rows=await api("/api/history");browser.replaceChildren();
      if(!rows.length)browser.textContent="No saved research records.";
      rows.forEach(row=>{
        browserButton(row.filename,async()=>{
          clearStudy({name:row.filename});setBusy(true);const generation=state.generation;
          try{await restoreResearch(await api(`/api/records/${row.id}`),generation);}finally{setBusy(false);}
        });
        browserButton("Delete local record",async()=>{await api(`/api/records/${row.id}`,{method:"DELETE"});$("btnHistory").click();});
      });
    }catch(e){browser.textContent=e.message;}
  });
  $("btnSaveResearch").addEventListener("click",async()=>{
    try{await api(`/api/records/${state.result.record_id}/save`,{method:"POST"});$("viewerStatus").textContent="Research record saved locally.";}
    catch(e){$("viewerStatus").textContent=e.message;}
  });
  $("btnDicomExport").addEventListener("click",async()=>{
    const button=$("btnDicomExport");button.disabled=true;
    try{const r=await api(`/api/records/${state.result.record_id}/export`,{method:"POST"});$("viewerStatus").textContent=`Exported ${r.exported.join(", ")}. ${r.warnings.join(" ")}`;}
    catch(e){$("viewerStatus").textContent=e.message;}finally{button.disabled=false;}
  });
  $("btnWindow").addEventListener("click",async()=>{
    const generation=state.generation,id=state.result?.record_id;
    try {
      const center=Number($("windowCenter").value),width=Number($("windowWidth").value);
      if(!Number.isFinite(center)||!Number.isFinite(width)||width<1)throw new Error("Enter a finite center and width of at least 1.");
      const response=await fetch(`/api/records/${id}/preview?center=${center}&width=${width}`);
      if(!response.ok){const e=await response.json();throw new Error(e.detail);}
      const url=URL.createObjectURL(await response.blob());
      try{const image=await loadImage(url,generation);if(image){state.raw=image;render();}}finally{URL.revokeObjectURL(url);}
    }catch(e){$("viewerStatus").textContent=e.message;}
  });
  function updateEvidence() {
    const regions=shownRegions();$("regionCount").textContent=String(regions.length);
    $("detectionList").replaceChildren();$("gleamerLegend").hidden=!regions.length;
    regions.forEach((d,i)=>{
      const row=document.createElement("div");row.className="detection-row";
      const marker=document.createElement("span");marker.className="detection-marker";
      const content=document.createElement("div");const title=document.createElement("strong");title.textContent=`Candidate region ${i+1}`;
      const sub=document.createElement("small");sub.textContent=d.segmentation_source==="yolov8s_seg_neural"?"Detector with learned mask":"Detector box · No learned mask";
      content.append(title,sub);const score=document.createElement("span");score.textContent=formatScore(d.confidence);
      row.append(marker,content,score);$("detectionList").append(row);
    });
    if(!regions.length) {
      const p=document.createElement("p");p.className="empty-evidence";
      p.textContent=state.result?.is_broken ? "No detector regions are visible at this overlay threshold. A global alert can occur without localization." : "No candidate regions to display.";
      $("detectionList").append(p);
    }
  }
  function setLayer(layer) {
    if(layer==="heatmap" && !state.heatmap) return;
    state.layer=layer;
    ["btnComposite","btnOriginal","btnHeatmap"].forEach(id=>{
      const selected=$(id).dataset.layer===layer;$(id).classList.toggle("active",selected);$(id).setAttribute("aria-pressed",String(selected));
    });
    $("attentionNotice").hidden=layer!=="heatmap";render();
  }
  function resize() {
    const rect=viewport.getBoundingClientRect();state.width=rect.width;state.height=rect.height;
    state.dpr=Math.min(window.devicePixelRatio || 1,2);
    canvas.width=Math.round(rect.width*state.dpr);canvas.height=Math.round(rect.height*state.dpr);render();
  }
  function render() {
    ctx.setTransform(state.dpr,0,0,state.dpr,0,0);ctx.clearRect(0,0,state.width,state.height);
    if(!state.raw)return;
    const iw=state.raw.naturalWidth,ih=state.raw.naturalHeight;
    const fit=Math.min(state.width/iw,state.height/ih)*.88;
    ctx.save();ctx.translate(state.width/2+state.panX,state.height/2+state.panY);ctx.scale(state.zoom,state.zoom);
    const x=-iw*fit/2,y=-ih*fit/2;
    ctx.filter=`invert(${state.inverted?1:0}) brightness(${state.brightness}%) contrast(${state.contrast}%)`;
    ctx.drawImage(state.raw,x,y,iw*fit,ih*fit);ctx.filter="none";
    if(!state.flash && state.layer==="heatmap" && state.heatmap)ctx.drawImage(state.heatmap,x,y,iw*fit,ih*fit);
    if(!state.flash && state.layer==="composite")shownRegions().forEach((d,i)=>{
      if(!Array.isArray(d.box) || d.box.length!==4)return;
      ctx.save();
      if(d.segmentation_source==="yolov8s_seg_neural" && d.polygon?.length>=3) {
        ctx.beginPath();d.polygon.forEach(([px,py],j)=>j?ctx.lineTo(x+px*fit,y+py*fit):ctx.moveTo(x+px*fit,y+py*fit));
        ctx.closePath();ctx.fillStyle=`rgba(145,200,180,${state.opacity})`;ctx.fill();
      }
      const [x1,y1,x2,y2]=d.box, bx=x+x1*fit,by=y+y1*fit;
      const color=d.confidence<.5?"#e2bd83":"#f1ab91";
      ctx.strokeStyle=color;ctx.lineWidth=1.5/state.zoom;ctx.setLineDash(d.confidence<.5?[5/state.zoom,4/state.zoom]:[]);
      ctx.strokeRect(bx,by,(x2-x1)*fit,(y2-y1)*fit);ctx.setLineDash([]);
      ctx.font=`${11/state.zoom}px Segoe UI`;const label=`ROI ${i+1} · ${formatScore(d.confidence)}`;
      const tw=ctx.measureText(label).width,ly=Math.max(y,by-22/state.zoom);
      ctx.fillStyle="#132026";ctx.fillRect(bx,ly,tw+10/state.zoom,19/state.zoom);
      ctx.fillStyle=color;ctx.fillText(label,bx+5/state.zoom,ly+13/state.zoom);ctx.restore();
    });
    ctx.restore();$("zoomLabel").textContent=`${Math.round(state.zoom*100)}%`;
  }
  function resetView() {
    state.zoom=1;state.panX=state.panY=0;state.inverted=false;state.brightness=state.contrast=100;
    $("brightnessSlider").value="100";$("btnInvertLut").classList.remove("active");$("btnInvertLut").setAttribute("aria-pressed","false");
    $("btnPresetBone").classList.remove("active");$("btnPresetBone").setAttribute("aria-pressed","false");render();
  }
  ["btnUploadHeader","btnBrowseDropzone"].forEach(id=>$(id).addEventListener("click",()=>$("fileInput").click()));
  $("fileInput").addEventListener("change",e=>{const file=e.target.files[0];e.target.value="";analyze(file);});
  viewport.addEventListener("dragover",e=>{e.preventDefault();if(!state.busy)$("uploadDropzone").classList.add("drag-active");});
  viewport.addEventListener("dragleave",e=>{if(!viewport.contains(e.relatedTarget))$("uploadDropzone").classList.remove("drag-active");});
  viewport.addEventListener("drop",e=>{e.preventDefault();$("uploadDropzone").classList.remove("drag-active");analyze(e.dataTransfer.files[0]);});
  $("btnRetry").addEventListener("click",()=>analyze(state.file));
  ["btnComposite","btnOriginal","btnHeatmap"].forEach(id=>$(id).addEventListener("click",()=>setLayer($(id).dataset.layer)));
  $("btnResetView").addEventListener("click",resetView);
  $("btnInvertLut").addEventListener("click",()=>{state.inverted=!state.inverted;$("btnInvertLut").classList.toggle("active",state.inverted);$("btnInvertLut").setAttribute("aria-pressed",String(state.inverted));render();});
  $("btnPresetBone").addEventListener("click",()=>{const active=state.contrast!==145;state.brightness=active?115:100;state.contrast=active?145:100;$("brightnessSlider").value=String(state.brightness);$("btnPresetBone").classList.toggle("active",active);$("btnPresetBone").setAttribute("aria-pressed",String(active));render();});
  $("brightnessSlider").addEventListener("input",e=>{state.brightness=Number(e.target.value);render();});
  $("opacitySlider").addEventListener("input",e=>{state.opacity=Number(e.target.value)/100;$("opacityLabel").textContent=`${e.target.value}%`;render();});
  $("confThresholdSlider").addEventListener("input",e=>{state.threshold=Number(e.target.value)/100;$("confThresholdLabel").textContent=`${e.target.value}%`;updateEvidence();render();});
  viewport.addEventListener("wheel",e=>{if(!state.raw)return;e.preventDefault();state.zoom=Math.min(8,Math.max(.4,state.zoom*(e.deltaY<0?1.12:1/1.12)));render();},{passive:false});
  let drag=null;
  viewport.addEventListener("pointerdown",e=>{if(e.button!==0 || !state.raw || e.target!==canvas)return;drag={x:e.clientX-state.panX,y:e.clientY-state.panY};viewport.setPointerCapture(e.pointerId);});
  viewport.addEventListener("pointermove",e=>{if(drag){state.panX=e.clientX-drag.x;state.panY=e.clientY-drag.y;render();}});
  ["pointerup","pointercancel","lostpointercapture"].forEach(event=>viewport.addEventListener(event,()=>drag=null));
  viewport.addEventListener("dblclick",()=>{if(state.raw)resetView();});
  $("btnToggleInspector").addEventListener("click",()=>{const collapsed=$("clinicalInspector").classList.toggle("collapsed");$("btnToggleInspector").setAttribute("aria-expanded",String(!collapsed));resize();});
  $("btnViewReportModal").addEventListener("click",()=>$("reportModal").showModal());
  $("btnCloseReportModal").addEventListener("click",()=>$("reportModal").close());
  $("btnShowShortcuts").addEventListener("click",()=>$("shortcutsModal").showModal());
  $("btnCloseShortcutsModal").addEventListener("click",()=>$("shortcutsModal").close());
  ["reportModal","shortcutsModal"].forEach(id=>$(id).addEventListener("click",e=>{if(e.target===$(id)){const r=$(id).getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)$(id).close();}}));
  $("btnCopyReport").addEventListener("click",async()=>{try{await navigator.clipboard.writeText($("reportTextContent").textContent);$("btnCopyReport").textContent="Copied";}catch{$("btnCopyReport").textContent="Select report text to copy";}});
  $("reportModal").addEventListener("close",()=>$("btnCopyReport").textContent="Copy text");
  $("btnPrintReport").addEventListener("click",()=>window.print());
  $("btnExportImage").addEventListener("click",()=>{
    canvas.toBlob(blob=>{
      if(!blob){$("viewerStatus").textContent="PNG encoding failed. Try exporting again.";return;}
      const link=document.createElement("a"),url=URL.createObjectURL(blob);
      link.download=`BoneScan_view_${Date.now()}.png`;link.href=url;
      document.body.append(link);link.click();link.remove();
      $("viewerStatus").textContent="PNG prepared for download.";
      setTimeout(()=>URL.revokeObjectURL(url),60000);
    },"image/png");
  });
  window.addEventListener("keydown",e=>{
    if(e.ctrlKey||e.metaKey||e.altKey||(e.target instanceof Element && e.target.closest("input,textarea,button,summary,[contenteditable=true]"))||document.querySelector("dialog[open]"))return;
    if(!state.raw)return;
    if(e.code==="Space"){e.preventDefault();state.flash=true;render();return;}
    const key=e.key.toLowerCase();
    if(key==="i")$("btnInvertLut").click();else if(key==="h")setLayer(state.layer==="heatmap"?"composite":"heatmap");else if(key==="r")resetView();
    else if(key==="1"){state.brightness=state.contrast=100;$("brightnessSlider").value="100";$("btnPresetBone").classList.remove("active");$("btnPresetBone").setAttribute("aria-pressed","false");render();}
    else if(key==="2" && state.contrast!==145)$("btnPresetBone").click();
    else if(key==="["||key==="]") {$("opacitySlider").value=String(Math.max(0,Math.min(100,Number($("opacitySlider").value)+(key==="["?-5:5))));$("opacitySlider").dispatchEvent(new Event("input"));}
  });
  window.addEventListener("keyup",e=>{if(e.code==="Space"){state.flash=false;render();}});
  window.addEventListener("blur",()=>{state.flash=false;drag=null;render();});
  window.addEventListener("pagehide",()=>{if(previewUrl)URL.revokeObjectURL(previewUrl);});
  new ResizeObserver(resize).observe(viewport);
  updateControls();resize();checkHealth();loadSamples();
});
