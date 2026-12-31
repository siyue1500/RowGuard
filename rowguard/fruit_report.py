"""Standalone, read-only report for independently counted camera sequences."""

import json
from pathlib import Path
from urllib.parse import quote


_ROW_FIELDS = (
    "id",
    "status",
    "color",
    "reason",
    "confidence",
    "detector_score",
    "frame",
    "x",
    "y",
    "views",
    "depth_mm",
    "volume_cm3",
    "weight_g",
    "size_reason",
)
_GROUP_FIELDS = (
    "group",
    "frames",
    "detector",
    "annotation_warning",
    "counts",
    "total",
    "review",
    "excluded",
    "volume_cm3",
    "weight_g",
    "measured",
    "weighed",
)


def _local_url(value, *, single=False):
    """Keep report links relative even on Windows and when opened via file://."""
    if not value:
        return ""
    parts = str(value).replace("\\", "/").split("/")
    if single and len(parts) != 1:
        return ""
    if any(not p or ":" in p or p.rstrip(" .") == "" or "\0" in p for p in parts):
        return ""
    return "./" + "/".join(quote(p, safe="") for p in parts)


def _group(report):
    # 只带展示字段，排除原帧、像素掩码及其他跟踪缓存。
    result = {k: report.get(k) for k in _GROUP_FIELDS}
    config = report.get("detector_config") or {}
    result["model_name"] = str(config.get("name", "")).replace(chr(92), "/").split("/")[-1]
    directory = _local_url(report["group"], single=True)
    if not directory:
        raise ValueError("Group must be a single relative directory name")
    result["directory"] = directory
    result["frame_review"] = bool(config.get("frame_review"))
    result["annotated"] = bool(report.get("annotated", True))
    result["fruits"] = [
        {**{k: row.get(k) for k in _ROW_FIELDS}, "thumb": _local_url(row.get("thumb"))}
        for row in report["fruits"]
    ]
    return result


def write_report(out, reports):
    """Write report.html next to group directories. Never aggregate across groups."""
    groups = [_group(report) for report in reports]
    if not groups or len({g["directory"] for g in groups}) != len(groups):
        raise ValueError("Expected one or more distinct camera groups")
    data = json.dumps(groups, ensure_ascii=False, allow_nan=False, default=lambda x: x.item())
    # 转义 script 结束标记。浏览器端只用 textContent 写入数据字段。
    data = data.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "report.html"
    path.write_text(_HTML.replace("@@DATA@@", data), encoding="utf-8")
    return path


_HTML = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' file:; base-uri 'none'; form-action 'none'">
<title>RowGuard · 番茄四色统计</title>
<style>
* {box-sizing:border-box}
body {margin:0;background:#f2f4ee;color:#172e28;
 font:15px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header {background:#113a31;color:#fff}
.wrap {width:min(1370px,94%);margin:auto}
.line {display:flex;gap:12px;align-items:center;flex-wrap:wrap}
.spread {justify-content:space-between}
header .wrap {padding:22px 0 0}
h1,h2,p {margin:0}
h1 {font-size:23px;letter-spacing:.04em}
h2 {font-size:18px}
.brand {color:#ccf59a;font-weight:700;font-size:22px;letter-spacing:-.03em}
header p {font-size:14px;color:#c6d9d2}
button,select,input,a {font:inherit;outline-offset:3px}
button,select,input {background:white;border:1px solid #cbd5cb;color:inherit;padding:7px 12px;border-radius:8px}
button,select {cursor:pointer}
button:disabled {opacity:.4;cursor:default}
button:hover:not(:disabled),select:hover,input:hover {border-color:#58806b}
button:focus-visible,a:focus-visible,select:focus-visible,input:focus-visible {outline:3px solid #428dbd}
nav {display:flex;margin-top:20px;overflow:auto;gap:6px}
nav button {border:0;border-radius:10px 10px 0 0;color:#e2f3e8;white-space:nowrap;
 padding:11px 20px;background:#224b40;font-size:15px}
nav button[aria-pressed=true] {color:#123d30;background:#f2f4ee;font-weight:700}
main {padding:22px 0 40px}
.summary {display:grid;grid-template-columns:1.5fr 1fr;gap:18px}
section {background:#fff;border:1px solid #dee4db;border-radius:15px;min-width:0}
.summary section {padding:20px 22px}
.muted,small {color:#536b62;font-size:13px;font-weight:400}
strong {font-size:36px;line-height:1.3}
.headline {margin-top:12px;align-items:baseline}
.callout {color:#885914}
.bar {display:flex;height:9px;border-radius:5px;overflow:hidden;background:#e8ede8;margin:15px 0}
.swatches {display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
.swatches button {text-align:left;padding:9px 12px;font-size:14px;border-color:#e0e7e0}
.swatches b {display:block;font-size:23px}
.swatches button[aria-pressed=true] {background:#edf6ef;border-color:#297550}
.chip:before {content:"";display:inline-block;width:10px;height:10px;
 border-radius:50%;margin-right:7px;background:var(--tone,#929e99)}
.red {--tone:#d64a43}.orange {--tone:#f28a36}.yellow {--tone:#efc024}.green {--tone:#61a55a}.unknown {--tone:#aaa6cd}
.bar span {background:var(--tone)}
.metric {padding:12px 0;border-bottom:1px solid #e7ece7}
.metric b {font-size:22px}
.metric small {display:block;margin-top:2px}
.note {margin-top:10px;font-size:13px;color:#5b6d61}
#details {margin-top:18px}
.head {padding:18px 20px 4px}
a {color:#145845;text-decoration:underline;text-underline-offset:4px;font-size:14px}
.filters {padding:14px 20px;font-size:14px}
.filters label {display:flex;align-items:center;gap:7px}
input {width:180px;max-width:100%}
.scroll {overflow:auto}
table {border-collapse:collapse;text-align:right;width:100%;white-space:nowrap;font-size:14px}
thead {background:#edf2ee;color:#446356}
th,td {padding:10px 12px;border-bottom:1px solid #edf1ed}
th {font-weight:600}
td:first-child,th:first-child {padding-left:20px}
th:nth-child(-n+4),td:nth-child(-n+4),:is(td,th):last-child {text-align:left}
td:last-child {min-width:160px;max-width:300px;white-space:normal;overflow-wrap:anywhere}
tbody tr:hover {background:#f5f8f3}
.thumb {padding:0;width:54px;height:54px;background:#122721;overflow:hidden;display:block}
img {display:block;object-fit:contain}
.thumb img {height:100%;width:100%}
.status {border-radius:5px;padding:3px 7px;background:#edf1f0;color:#536660;font-size:13px}
.review {color:#885914;background:#fff1d2}
.counted {color:#235835;background:#e4f3e5}
.pager {padding:15px 20px;font-size:14px}
dialog {border:0;padding:20px;border-radius:16px;width:min(520px,94vw);color:inherit}
dialog::backdrop {background:#071e19ad}
dialog img {width:100%;height:min(50vh,420px);background:#122721;border-radius:10px;margin:14px 0}
dialog p {white-space:pre-line;overflow-wrap:anywhere}
[hidden] {display:none!important}
@media(max-width:940px) {.summary {grid-template-columns:1fr}.filters {gap:8px}}
@media(max-width:620px) {
 .wrap {width:94%}.line {gap:8px}h1 {font-size:19px}.brand {font-size:18px}
 .swatches {grid-template-columns:1fr 1fr}nav button {padding:11px 13px}
 .summary section,.head,.filters,.pager {padding:14px}
 .head {padding-bottom:2px}.metric b {font-size:19px}th,td {padding:8px}
}
</style></head>
<body>
<header><div class="wrap">
<div class="line spread"><div class="line"><span class="brand">RowGuard</span><h1>番茄四色统计</h1></div>
<p>各组独立计数，组内跨帧去重</p></div>
<nav id="groups" aria-label="采集组"></nav></div></header>
<main class="wrap">
<div class="summary">
<section><div class="line spread"><h2 id="title"></h2><small id="frames"></small></div>
<p class="callout" id="warning" hidden></p>
<div class="line headline"><strong id="total"></strong>颗已计入
<span id="pending" class="callout"></span><span id="excluded" class="muted"></span></div>
<div id="bar" class="bar" aria-hidden="true"></div><div id="colors" class="swatches"></div>
<p class="note">点选颜色查看已计入的果实。待核与剔除项均不参与小计。</p></section>
<section><h2>本组可测果实</h2><div id="measurements"></div>
<p class="note">仅统计已计入且具备测量依据的果实。估算不包含未拍到的果实。</p></section>
</div>
<section id="details">
<div class="line spread head"><h2>逐果记录</h2><div class="line">
<a id="frameReview" target="_blank" rel="noopener" hidden>逐帧检测与去重 ↗</a>
<a id="annotated" target="_blank" rel="noopener">查看编号长图 ↗</a>
<a id="fruitFile" download>逐果 CSV</a><a id="obsFile" download>逐帧观测 CSV</a></div></div>
<div class="filters line">
<label>状态<select id="state"><option value="">全部状态</option>
<option value="counted">已计入</option><option value="review">待核</option><option value="excluded">已剔除</option></select></label>
<label>颜色<select id="color"><option value="">全部颜色</option></select></label>
<input type="search" id="search" placeholder="查找果实编号" aria-label="查找果实编号">
<button id="reset">清空筛选</button><small id="matches" aria-live="polite"></small>
</div>
<div class="scroll"><table><thead><tr>
<th>原照</th><th>果实编号</th><th>颜色</th><th>状态</th><th>帧号</th>
<th>视角数</th><th>颜色票占比</th><th>深度 mm</th><th>体积 cm³</th><th>估重 g</th><th>说明</th>
</tr></thead><tbody id="results"></tbody></table></div>
<div class="pager line spread"><small>帧号从 0 开始。点缩略图查看原照片段。横线表示缺少有效数据。</small>
<div class="line"><button id="prev">上一页</button><span id="page"></span><button id="next">下一页</button></div></div>
</section></main>
<dialog id="photo"><div class="line spread"><h2 id="photoTitle"></h2>
<form method="dialog"><button>关闭</button></form></div>
<img id="large" alt="原照片段"><p id="caption"></p><a id="trackFrame" target="_blank" rel="noopener" hidden>定位到该轨迹的原帧 ↗</a></dialog>
<script type="application/json" id="records">@@DATA@@</script>
<script>
"use strict";
const $=id=>document.getElementById(id);
const groups=JSON.parse($('records').textContent);
const names=new Map([['left','左侧'],['right','右侧'],['left_4k','左侧 4K 局部']]);
const states=new Map([['counted','已计入'],['review','待核'],['excluded','已剔除']]);
const tones=new Map([['red','红果'],['orange','橙果'],['yellow','黄果'],['green','青果'],['unknown','未判色']]);
const name=g=>names.get(g.group)||g.group;
const color=t=>tones.has(t)?t:'unknown';
const fmt=(n,d=0)=>Number.isFinite(n)?n.toLocaleString('zh-CN',{maximumFractionDigits:d}):'—';
const pageSize=20;
let group,filtered=[],page=0;
function add(node,tag,text='',cls=''){
 const e=document.createElement(tag);e.className=cls;e.textContent=text;node.append(e);return e;
}
function metric(label,value,unit,n,missing){
 const block=add($('measurements'),'div','','metric');
 const top=add(block,'div','','line spread');
 const valid=n>0&&Number.isFinite(value)&&group.total>0;
 add(top,'span',label+'小计');
 add(top,'b',valid?fmt(value,2)+' '+unit:'暂无估算');
 const tip=group.total===0?'本组暂无已计入果实':!valid?missing:
  (n<group.total?'部分覆盖，仅计 ':'已覆盖 ')+n+' / '+group.total+' 颗';
 add(block,'small',tip,valid&&n===group.total?'':'callout');
}
function choose(i){
 group=groups[i];
 Array.from($('groups').children).forEach((e,j)=>e.setAttribute('aria-pressed',String(i===j)));
 $('title').textContent=name(group)+' · 组内计数';
 $('frameReview').hidden=!group.frame_review;
 if(group.frame_review)$('frameReview').href=group.directory+'/frames.html';
 else $('frameReview').removeAttribute('href');
 const model=group.detector==='yolo'?'YOLO · '+group.model_name:group.detector==='onnx'?'ONNX · '+group.model_name:
  group.detector==='opencv'?'OpenCV 颜色与形状':group.detector||'';
 $('frames').textContent=[fmt(group.frames)+' 帧',model].filter(Boolean).join(' · ');
 $('warning').hidden=!group.annotation_warning;
 $('warning').textContent=group.annotation_warning?'已计入的果心超出底图范围，本组跳过编号图。请核对底图尺寸和坐标。':'';
 $('total').textContent=fmt(group.total);
 $('pending').textContent='待核 '+fmt(group.review);
 $('excluded').textContent='已剔除 '+fmt(group.excluded);
 $('bar').replaceChildren();$('colors').replaceChildren();$('measurements').replaceChildren();
 for(const [key,label] of tones){
  if(key==='unknown'&&!group.counts[key])continue;
  const n=group.counts[key]||0;
  const bar=add($('bar'),'span','',key);
  bar.style.width=(group.total?100*n/group.total:0)+'%';
  const button=add($('colors'),'button');
  button.dataset.color=key;
  add(button,'span',label,'chip '+key);add(button,'b',fmt(n));
  button.onclick=()=>{
   $('color').value=key;$('state').value='counted';$('search').value='';
   filter();$('details').scrollIntoView({block:'start'});
  };
 }
 metric('体积',group.volume_cm3,'cm³',group.measured,'未获得有效体积，请检查相机标定、实测深度和果实轮廓。');
 metric('估重',group.weight_g,'g',group.weighed,'估重需要有效体积以及密度或称重标定。');
 $('fruitFile').href=group.directory+'/fruits.csv';$('obsFile').href=group.directory+'/observations.csv';
 $('annotated').hidden=!group.annotated;
 if(group.annotated)$('annotated').href=group.directory+'/annotated.jpg';
 else $('annotated').removeAttribute('href');
 reset(group.total?'counted':'');
}
function showPhoto(r){
 $('photoTitle').textContent=r.id+' · '+tones.get(color(r.color));
 $('large').src=r.thumb;
 $('trackFrame').hidden=!group.frame_review;
 if(group.frame_review)$('trackFrame').href=group.directory+'/frames.html?frame='+encodeURIComponent(r.frame)+'&id='+encodeURIComponent(r.id);
 else $('trackFrame').removeAttribute('href');
 $('caption').textContent=name(group)+' · 第 '+fmt(r.frame)+' 帧 · '+fmt(r.views)+' 次观测\\n'+
  '长图坐标 ('+fmt(r.x,1)+', '+fmt(r.y,1)+') · 深度 '+fmt(r.depth_mm)+' mm'+
  (Number.isFinite(r.detector_score)?' · 检测分数 '+fmt(r.detector_score,3):'');
 $('photo').showModal();
}
function draw(){
 const body=$('results');body.replaceChildren();
 const start=page*pageSize;
 for(const r of filtered.slice(start,start+pageSize)){
  const tr=add(body,'tr'),photo=add(tr,'td'),tone=color(r.color);
  if(r.thumb){
   const btn=add(photo,'button','','thumb');btn.onclick=()=>showPhoto(r);
   btn.setAttribute('aria-label','查看 '+r.id+' 原照');
   const img=add(btn,'img');img.alt=r.id;img.loading='lazy';
   img.onerror=()=>photo.textContent='无图';img.src=r.thumb;
  }else photo.textContent='—';
  add(tr,'td',r.id);add(tr,'td',tones.get(tone),'chip '+tone);
  const state=states.has(r.status)?r.status:'review';
  add(add(tr,'td'),'span',states.get(state),'status '+state);
  for(const val of [fmt(r.frame),fmt(r.views),Number.isFinite(r.confidence)?fmt(100*r.confidence,1)+'%':'—',
   fmt(r.depth_mm),fmt(r.volume_cm3,2),fmt(r.weight_g,2)])add(tr,'td',val);
  add(tr,'td',[r.reason,r.size_reason].filter(Boolean).join(' · ')||'—','muted');
 }
 if(!filtered.length)add(add(body,'tr'),'td','没有符合条件的记录').colSpan=11;
 const pages=Math.max(1,Math.ceil(filtered.length/pageSize));
 $('page').textContent=(page+1)+' / '+pages;
 $('prev').disabled=page===0;$('next').disabled=page>=pages-1;
}
function filter(){
 const status=$('state').value,tone=$('color').value,q=$('search').value.trim().toLowerCase();
 filtered=group.fruits.filter(r=>(!status||status===r.status)&&(!tone||tone===color(r.color))&&
  String(r.id).toLowerCase().includes(q));
 for(const btn of $('colors').children)btn.setAttribute('aria-pressed',String(btn.dataset.color===tone&&status==='counted'));
 $('matches').textContent='共 '+fmt(filtered.length)+' 条';page=0;draw();
}
function reset(status=''){$('state').value=status;$('search').value='';$('color').value='';filter()}
for(const [k,v] of tones)add($('color'),'option',v).value=k;
$('prev').onclick=()=>{if(page>0){page--;draw()}};
$('next').onclick=()=>{if((page+1)*pageSize<filtered.length){page++;draw()}};
$('state').onchange=$('color').onchange=$('search').oninput=filter;
$('reset').onclick=()=>reset();
groups.forEach((g,i)=>add($('groups'),'button',name(g)).onclick=()=>choose(i));
choose(0);
</script></body></html>
"""
