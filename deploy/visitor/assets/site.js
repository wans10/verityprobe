function b64u(bytes){
 return btoa(String.fromCharCode(...bytes)).replaceAll("+","-").replaceAll("/","_").replace(/=+$/,"");
}
function from64u(s){
 const value=s.replaceAll("-","+").replaceAll("_","/");
 return Uint8Array.from(atob(value+"=".repeat((4-value.length%4)%4)),c=>c.charCodeAt(0));
}
async function seal(host,model,key,contribute,signal,protocol="auto"){
 const response=await fetch("/ticket",{signal,credentials:"omit",redirect:"error",cache:"no-store"});
 if(!response.ok)throw Error("ticket");
 const {ticket,spki}=await response.json();
 const enc=new TextEncoder();
 const algorithm={name:"RSA-OAEP",hash:"SHA-256"};
 const pub=await crypto.subtle.importKey("spki",from64u(spki),algorithm,false,["wrapKey"]);
 const cek=await crypto.subtle.generateKey({name:"AES-GCM",length:256},true,["encrypt"]);
 const encryptedKey=await crypto.subtle.wrapKey("raw",cek,pub,{name:"RSA-OAEP"});
 const iv=crypto.getRandomValues(new Uint8Array(12));
 const header=b64u(enc.encode(JSON.stringify({alg:"RSA-OAEP-256",enc:"A256GCM"})));
 const plain=enc.encode(JSON.stringify([ticket,host,model,key,contribute,protocol]));
 try{
  const bytes=new Uint8Array(await crypto.subtle.encrypt({name:"AES-GCM",iv,additionalData:enc.encode(header),tagLength:128},cek,plain));
  const credential=[header,b64u(new Uint8Array(encryptedKey)),b64u(iv),b64u(bytes.slice(0,-16)),b64u(bytes.slice(-16))].join(".");
  return {confirm:true,ticket,credential};
 }finally{plain.fill(0)}
}

const $=id=>document.getElementById(id);
const all=(selector,root=document)=>Array.from(root.querySelectorAll(selector));
const providers={openai:["OpenAI","OpenAI Responses"],anthropic:["Claude","Anthropic Messages"],gemini:["Gemini","Gemini generateContent"]};
const protocols={responses:"OpenAI Responses",chat_completions:"OpenAI Chat Completions",anthropic:"Anthropic Messages",gemini:"Gemini generateContent"};
function native(row){return row.provider==="openai"?"responses":row.provider}
function protocolField(){
 const id="protocol"+(++next);
 return '<div class="field"><label for="'+id+'">接口协议</label><select class="protocol" id="'+id+'"><option value="auto">自动匹配</option>'+
  Object.entries(protocols).map(([v,name])=>'<option value="'+v+'">'+name+'</option>').join("")+'</select></div>'
}
const meanings={
 "未见明显差异":"本批样本接近参考，仍无法证明每次请求的实际型号。",
 "证据不足":"可比证据不足，请核对接口协议、模型配置和用量返回。",
 "建议复测":"本批有偏差，请核对版本、推理设置和网关提示词后复测。",
 "疑似换模":"本批样本与参考明显不一致，建议独立复核，不能仅凭此认定平台造假。"
};
const errors={
 origin:"请从正式 HTTPS 站点打开。",input:"请核对域名、型号和密钥，刷新后重试。",
 format:"提交格式有误。",busy:"已达到频率或并发上限，请稍后再试。",key:"该平台未接受密钥，请核对权限。",
 rate:"平台限制请求频率，已停止后续请求，已发出的请求可能计费。",route:"平台未提供所选协议或型号。",timeout:"检测超时。",
 preflight:"预检未通过，未开始整批采样。",stopped:"接口异常或无法安全连接，核验已停止。",
 failed:"无法完成检测，请核对接口。",network:"连接中断，请核对平台用量。",abort:"已请求停止。"
};
for(const label of ["证据不足","建议复测","未见明显差异"])meanings["跨协议 · "+label]="本次协议与官方指纹不同，请优先使用原生协议复核。"+meanings[label];
let cfg,mode="single",rows=0,next=0,controller=null,batch=[],records=[];
const addressHosts=new WeakMap();
const icon=name=>'<svg class="ico" aria-hidden="true"><use href="#ic-'+name+'"/></svg>';
function el(tag,txt,cls=""){
 const a=document.createElement(tag);a.textContent=txt;a.className=cls;return a
}
function showTab(id){
 for(const a of all(".tab-panel"))a.classList.toggle("active",a.id===id);
 for(const a of all(".tab-btn")){
  a.classList.toggle("active",a.dataset.tab===id);
  a.setAttribute("aria-pressed",String(a.dataset.tab===id))
 }
 if(id==="history")draw($("previous"),records);
 window.scrollTo({top:0})
}
function wipe(){
 for(const input of all(".secret")){
  input.value="";input.type="password";input.nextElementSibling.setAttribute("aria-pressed","false")
 }
 $("confirm").checked=false;$("contribute").checked=false
}
function resetConsent(){
 $("confirm").checked=false;$("contribute").checked=false;$("issue").hidden=true
}
function targetAddress(raw){
 const value=raw.trim();
 const m=/^https:\/\/([a-z0-9.-]{3,253})(?::443)?(?:\/(?:v1|v1beta))?\/?$/i.exec(value);
 if(!m)return "";
 const h=m[1].toLowerCase();
 if(!/^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$/.test(h)||h.split(".").some(s=>s.startsWith("xn--")))return "";
 const blocked=["openai.com","anthropic.com","googleapis.com","google.com","localhost","local","internal","invalid","arpa","test","example","onion","home","lan","localdomain","corp",location.hostname];
 return blocked.some(x=>x===h||h.endsWith("."+x))?"":h
}
function apiGroup(){
 const i=++next;
 return '<div class="field-grid api"><div class="field"><label for="url'+i+'">API 地址</label><div class="control">'+icon("link")+
 '<input class="address" id="url'+i+'" type="url" placeholder="https://api.example.com" autocomplete="off" spellcheck="false" maxlength="275" required></div></div>'+
 '<div class="field"><label for="key'+i+'">API Key</label><div class="control">'+icon("key")+
 '<input class="secret" type="password" id="key'+i+'" placeholder="填写该中转站的专用密钥" autocomplete="off" autocapitalize="none" data-1p-ignore spellcheck="false" maxlength="1024" required>'+
 '<button type="button" class="reveal" aria-pressed="false" aria-label="显示或隐藏密钥">'+icon("eye")+'</button></div></div></div>'
}
function modelGroup(){
 const i=++next;
 return '<div class="field-grid model-pair"><div class="field"><label for="model'+i+'">模型 ID</label><select class="model" id="model'+i+'" required></select></div>'+
 (mode==="endpoints"?"":protocolField())+'</div>'
}
function bindModels(root){
 for(const select of all(".model",root)){
  const used=all(".model").filter(x=>x!==select).map(x=>x.value);
  for(const [id,[label]]of Object.entries(providers)){
   const group=document.createElement("optgroup");group.label=label;
   for(const r of cfg.models.filter(x=>x.provider===id))group.append(new Option(r.id,r.id));
   select.append(group)
  }
  select.value=(cfg.models.find(x=>!used.includes(x.id))||cfg.models[0]).id
 }
}
function plan(){
 const addresses=all(".api"),models=all(".model");
 return Array.from({length:Math.max(addresses.length,models.length)},(_,i)=>{
  const group=addresses[mode==="endpoints"?i:0],select=models[mode==="models"?i:0];
  const url=group.querySelector(".address"),secret=group.querySelector(".secret");
  const row=cfg.models.find(x=>x.id===select.value);
  const picker=all(".protocol")[i];
  const protocol=picker.value==="auto"?native(row):picker.value;
  return {url,secret,select,picker,host:targetAddress(url.value),row,protocol,path:cfg.protocols[protocol].replace("{}",row.id)}
 })
}
function update(){
 const jobs=plan();
 $("tasks").textContent=jobs.length;$("probeCount").textContent=String(jobs.length*cfg.limit);
 for(const [i,job]of jobs.entries()){
  job.picker.options[0].textContent="自动 · "+protocols[native(job.row)];
  const line=all(".line code")[i];
  line.textContent=(job.host?"https://"+job.host:"")+job.path;
 }
 $("protocolTip").hidden=jobs.every(j=>j.protocol===native(j.row));
 all(".batch").forEach((r,i)=>{
  r.querySelector(".number").textContent=(mode==="models"?"模型 ":"地址 ")+(i+1);
  r.querySelector(".remove").disabled=jobs.length<=2
 });
 if($("add"))$("add").hidden=jobs.length>=cfg.max_batch;
}
function addRow(){
 if(rows>=cfg.max_batch)return;
 const row=el("div","","batch");
 row.innerHTML='<div class="target-row-title"><span class="number"></span><button class="remove quiet-btn" type="button">'+icon("trash")+'移除</button></div>'+
 (mode==="models"?modelGroup():apiGroup()+protocolField())+'<div class="line"><strong>POST</strong><code></code></div>';
 $("targets").insertBefore(row,$("add"));rows++;bindModels(row);
 row.querySelector(".remove").onclick=()=>{
   if(rows<=2)return;
   row.remove();rows--;resetConsent();update()
 };
 resetConsent();update()
}
function render(newMode){
 wipe();mode=newMode;rows=0;
 document.querySelector('input[name="layout"][value="'+mode+'"]').checked=true;
 $("targets").innerHTML=(mode==="endpoints"?"":apiGroup())+(mode==="models"?"":modelGroup())+
 (mode==="single"?'<div class="line"><strong>POST</strong><code></code></div>':'<button type="button" class="add-row" id="add">'+icon("plus")+(mode==="models"?"添加模型":"添加地址")+'</button>');
 bindModels($("targets"));
 if(mode!=="single"){$("add").onclick=addRow;addRow();addRow()}
 resetConsent();update()
}
function draw(panel,list){
 panel.replaceChildren();
 if(!list.length)panel.append(el("p","本页暂无检测记录。","tip"));
 for(const r of list){
  const box=el("article","","result"),title=el("div","","rowhead");
  title.append(el("span",r.host+" · "+r.model),el("strong",r.verdict||(r.error?"未完成":"等待中"),"outcome"+(r.verdict==="未见明显差异"?"":" caution")));
  box.append(title);
  const cnt=[protocols[r.protocol],"已发请求 "+(r.requests??"—")+" 次"];
  if(r.answers!=null)cnt.push("有效短答 "+r.answers+"/180");
  if(r.errors!=null)cnt.push("错误 "+r.errors);
  if(r.contributed===true)cnt.push("已贡献摘要");
  if(r.contributed===false)cnt.push("未能保存贡献");
  box.append(el("p",cnt.join(" · "),"tip"));
  box.append(el("p",meanings[r.verdict]||errors[r.error]||"","tip"));
  if(r.window_review===true){
   box.append(el("p","同一批采样的前后各 90 条短答均偏离 12 份基准，分词计数也不符。推理设置不同，仍无法确认换模。未追加请求。","tip"))
  }
  panel.append(box)
 }
}
function warn(message,focus){
 $("issue").textContent=message;$("issue").hidden=false;
 if(focus){focus.focus();focus.setCustomValidity(message);focus.reportValidity();focus.setCustomValidity("")}
}
function setProgress(index,n){
 $("notice").textContent="核验中 · 第 "+(index+1)+" / "+batch.length+" 项 · "+n+" / "+cfg.limit+" 次";
 $("progress").value=index*cfg.limit+n
}
async function runJob(job,index,share,signal){
 const body=await seal(job.host,job.model,job.key,share,signal,job.protocol);job.key="";
 const response=await fetch("/check",{method:"POST",body:JSON.stringify(body),headers:{"Content-Type":"application/json"},signal,cache:"no-store",credentials:"omit",redirect:"error",referrerPolicy:"no-referrer"});
 if(!response.ok){
  if(response.status===429)return {error:"busy",requests:0};
  return response.json().catch(()=>({error:"failed"}))
 }
 const reader=response.body.pipeThrough(new TextDecoderStream()).getReader();
 let result=null,buf="";
 while(true){
  const part=await reader.read();
  if(part.done)break;
  buf+=part.value;
  const lines=buf.split("\n");buf=lines.pop();
  for(const line of lines){
   if(!line)continue;
   const frame=JSON.parse(line);
   if(Number.isInteger(frame.progress))setProgress(index,frame.progress);
   else if(frame.error||Object.hasOwn(meanings,frame.verdict))result=frame;
  }
 }
 if(!result)throw Error("incomplete");
 return result
}
$("check").onsubmit=async event=>{
 event.preventDefault();
 if(controller||!cfg)return;
 const jobs=[],seen=new Set();
 for(const j of plan()){
  if(!j.host)return warn("请填写第三方公网 HTTPS 根地址，不含账号、密钥、查询参数或自有及官方域名。",j.url);
  if(!/^[!-~]{1,1024}$/.test(j.secret.value))return warn("请填写与该中转站匹配的有效密钥。",j.secret);
  const id=j.host+"/"+j.row.id+"/"+j.protocol;
  if(seen.has(id))return warn("同一批次不能重复核验相同地址、型号和协议。",mode==="models"?j.select:j.url);
  seen.add(id);jobs.push({host:j.host,model:j.row.id,key:j.secret.value,protocol:j.protocol,path:j.path});
 }
 if(!$("confirm").checked)return warn("请先确认有权检测并接受费用。",$("confirm"));
 const share=$("contribute").checked;
 const summary=jobs.map(j=>"https://"+j.host+j.path+"  ·  "+j.model).join("\n");
 if(!window.confirm("请逐项核对密钥接收方和型号\n\n"+summary+"\n\n最多 "+(jobs.length*cfg.limit)+" 次请求，实际费用按中转平台账单结算。\n"+(share?"同意私下贡献摘要，最多保留 90 天。":"本次不贡献数据。")+"\n确认开始？"))return;
 controller=new AbortController();
 const signal=controller.signal;
 batch=[];wipe();$("inputs").disabled=true;$("running").hidden=false;$("results").replaceChildren();
 $("progress").max=jobs.length*cfg.limit;$("progress").value=0;$("progress").hidden=false;
 $("stop").hidden=false;$("save").hidden=true;$("issue").hidden=true;
 $("running").focus();
 try{
  for(const [i,j] of jobs.entries()){
   if(signal.aborted)break;
   setProgress(i,0);
   let frame;
   try{frame=await runJob(j,i,share,signal)}
   catch{frame={error:signal.aborted?"abort":"network"}}
   j.key="";
   const row={host:j.host,model:j.model,protocol:j.protocol,verdict:frame.verdict,window_review:frame.window_review===true,error:frame.error,requests:frame.requests,answers:frame.answers,rejected:frame.rejected,errors:frame.errors,contributed:frame.contributed,library:frame.library,version:frame.version};
   batch.push(row);records.unshift(row);records.length=Math.min(100,records.length);
   draw($("results"),batch);draw($("previous"),records);
   if(["busy","network","abort","origin","input","rate"].includes(row.error)||(mode==="models"&&row.error==="key"))break
  }
 }finally{
  for(const j of jobs)j.key="";
  const succeeded=batch.filter(r=>r.verdict).length;
  $("notice").textContent=(signal.aborted?"已请求停止":"本批结束")+" · "+succeeded+" / "+jobs.length+" 项有结论，已发请求可能计费";
  $("save").hidden=!batch.length;$("stop").hidden=true;$("progress").hidden=true;$("inputs").disabled=false;controller=null;wipe()
 }
};
$("save").onclick=()=>{
 if(!batch.length)return;
 const url=URL.createObjectURL(new Blob([JSON.stringify(batch,null,2)],{type:"application/json"}));
 const a=el("a","");a.href=url;a.download="VerityProbe-results.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1200)
};
$("stop").onclick=()=>controller?.abort();
function updateAddressHost(input){
 const row=input.closest(".api");
 const key=row?.querySelector(".secret");
 const previous=addressHosts.get(input);
 const current=targetAddress(input.value);
 if(key?.value&&previous&&previous!==current){
  key.value="";key.type="password";key.nextElementSibling.setAttribute("aria-pressed","false")
 }
 if(current)addressHosts.set(input,current);
 else if(!input.value.trim())addressHosts.delete(input);
}
$("targets").addEventListener("input",event=>{
 const t=event.target;
 if(t.classList.contains("address")){
  updateAddressHost(t)
 }
 resetConsent();update()
});
$("targets").addEventListener("click",e=>{
 const btn=e.target.closest(".reveal");if(!btn)return;
 const input=btn.previousElementSibling;
 input.type=input.type==="password"?"text":"password";btn.setAttribute("aria-pressed",String(input.type==="text"))
});
for(const radio of all('[name="layout"]'))radio.onchange=()=>render(radio.value);
$("reset").onclick=()=>{render("single");$("running").hidden=true;batch=[]};
$("clearHistory").onclick=()=>{records=[];batch=[];$("running").hidden=true;draw($("previous"),[])};
for(const tab of all(".tab-btn"))tab.onclick=()=>showTab(tab.dataset.tab);
$("guide").onclick=()=>$("guideDialog").showModal();
document.querySelector("[data-close]").onclick=()=>$("guideDialog").close();
for(const btn of [$("how"),$("details")])btn.onclick=()=>showTab("privacy");
document.querySelector(".back").onclick=()=>showTab("verify");
$("library").onclick=()=>showTab("registry");
window.addEventListener("pagehide",()=>{controller?.abort();wipe();$("previous").replaceChildren();$("results").replaceChildren();records=[];batch=[]});
window.addEventListener("pageshow",e=>{if(e.persisted)location.reload()});
async function init(){
 if(!isSecureContext||!crypto.subtle||location.protocol!=="https:")throw Error();
 const response=await fetch("/options",{cache:"no-store",credentials:"omit",redirect:"error"});
 if(!response.ok)throw Error();
 cfg=await response.json();
 if(!cfg.protocols||Object.keys(protocols).some(k=>!cfg.protocols[k])||!cfg.custom_https||cfg.models.length!==12||cfg.max_batch!==6||cfg.limit!==204||cfg.retention_days!==90)throw Error();
 for(const [id,[label,protocol]] of Object.entries(providers)){
  const card=el("div","","card");
  card.append(el("h2",label),el("p",protocol,"tip"));
  for(const m of cfg.models.filter(x=>x.provider===id)){
   const button=el("button",m.id,"btn btn-secondary");button.type="button";
   button.onclick=()=>{
    if(!controller){render("single");document.querySelector(".model").value=m.id;update()}
    showTab("verify")
   };
   card.append(button)
  }
  $("catalog").append(card)
 }
 render("single");$("inputs").disabled=false;$("serviceHealth").textContent="正式站 · "+cfg.version
}
init().catch(()=>{$("serviceHealth").textContent="暂时不可用";$("serviceHealth").classList.add("offline");warn("无法加载指纹库，请稍后重试。")});
