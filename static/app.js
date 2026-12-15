/* Conversation display and explicit research tools. */
let sidebarOpen=false, activeController=null, requestVersion=0, resetting=false, lastStatus='Đang hoạt động';
let retryTurn=null, caseReady;
const byId=id=>document.getElementById(id);
const newId=()=>Array.from(crypto.getRandomValues(new Uint8Array(16)), b=>b.toString(16).padStart(2,'0')).join('');
// sessionStorage survives reload; a duplicated tab may inherit its contents.
async function claimTab(){
  let id=sessionStorage.getItem('yai-tab') || newId();
  if(navigator.locks){
    while(!await new Promise((ready,reject)=>navigator.locks.request('yai-tab-'+id,{ifAvailable:true},lock=>{
      ready(Boolean(lock));
      if(lock)return new Promise(release=>window.addEventListener('pagehide',release,{once:true}));
    }).catch(reject)))id=newId();
  }else if(performance.getEntriesByType('navigation')[0]?.type!=='reload'){
    id=newId();
  }
  sessionStorage.setItem('yai-tab',id);
  return id;
}
let tabReady=claimTab();
window.addEventListener('pageshow',event=>{if(event.persisted)tabReady=claimTab();});
async function tabFetch(url,options={}){
  return fetch(url,{...options,headers:{...options.headers,'X-YAI-Tab':await tabReady}});
}
function escapeHTML(value) { return String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#039;'}[c])); }
function renderMarkdown(text) {
  return escapeHTML(text).replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,'<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>')
    .replace(/\*\*(.+?)\*\*/g,'<strong>$1</strong>').replace(/^---$/gm,'<hr/>').replace(/\n/g,'<br/>');
}
function formatTime(){return new Date().toLocaleTimeString('vi-VN',{hour:'2-digit',minute:'2-digit'});}
function scrollBottom(){byId('messages').scrollTop=byId('messages').scrollHeight;}
function autoResize(el){el.style.height='auto';el.style.height=Math.min(el.scrollHeight,120)+'px';}
function handleKey(event){if(event.key==='Enter'&&!event.shiftKey&&!event.isComposing&&!window.matchMedia('(pointer: coarse)').matches){event.preventDefault();sendMessage();}}
function insertHint(text){byId('userInput').value=text;autoResize(byId('userInput'));byId('userInput').focus();closeSidebar();}
function toggleSidebar(){sidebarOpen?closeSidebar(true):openSidebar();}
function openSidebar(){
  sidebarOpen=true;
  byId('sidebar').classList.add('sidebar-open');
  byId('sidebarOverlay').classList.add('show');
  byId('sidebarToggleBtn').setAttribute('aria-expanded','true');
  byId('summaryBtn').focus();
}
function closeSidebar(restoreFocus=false){
  if(sidebarOpen&&restoreFocus)byId('sidebarToggleBtn').focus();
  sidebarOpen=false;
  byId('sidebar').classList.remove('sidebar-open');
  byId('sidebarOverlay').classList.remove('show');
  byId('sidebarToggleBtn').setAttribute('aria-expanded','false');
}
function toggleMini(){
  const collapsed=byId('sidebar').classList.toggle('sidebar-mini');
  byId('sidebarCollapseBtn').setAttribute('aria-expanded',String(!collapsed));
}
function setStatus(label){byId('statusText').textContent=label;}
function updateProcessing(data){
  if(!data?.response_provider)return;
  const labels={
    safety_rules:'Cần ưu tiên đánh giá y tế',
    knowledge_base:'Phản hồi theo dữ liệu tham khảo',
    local_diagnosis_model:'Nhận định từ mô hình nghiên cứu'
  };
  const assistants = {lmstudio:'LM Studio đã phân tích câu nhập', groq:'Groq đã hỗ trợ làm rõ câu nhập'};
  const understood = data.understanding?.language_model === 'ready' && data.response_provider === 'knowledge_base';
  const semantic = data.semantic?.status === 'ok' && data.response_provider !== 'safety_rules';
  const label = (semantic && 'Groq đã phân tích câu nhập') || (understood && assistants[data.understanding.provider]) || labels[data.response_provider];
  lastStatus=data.diagnosis?.action==='same_day'?'Nên đi khám trong ngày':label||'AI đang hỗ trợ';
}
function updateSafety(data){
  if (!(data.safety?.urgent ?? data.urgent)){
    const review=data.safety?.review||[];
    if(review.length)lastStatus=review.some(item=>item.action==='same_day')?'Nên đi khám trong ngày':'Nên liên hệ cơ sở y tế';
    else if(data.safety?.other_person_review?.length)lastStatus=data.safety.other_person_review.some(item=>item.action==='same_day')?
      'Người được nhắc nên đi khám trong ngày':'Người được nhắc nên liên hệ cơ sở y tế';
    return false;
  }
  const other = Boolean(data.safety?.other_person_flags?.length);
  const self = Boolean(data.safety?.self_flags?.length) || !other;
  lastStatus = self && other ? 'Cảnh báo cho bạn và người được nhắc' :
    other ? 'Cảnh báo cho người được nhắc' : 'Cần ưu tiên đánh giá y tế';
  updateResults([]);
  updateFollowup(null);
  setStatus(lastStatus);
  return true;
}
function appendMessage(role,text){
  const row=document.createElement('div');row.className=`msg-row ${role}-row msg-visible`;
  const bubble=document.createElement('div');bubble.className=`bubble ${role}-bubble`;
  if(role==='bot')bubble.innerHTML=renderMarkdown(text);else bubble.textContent=text;
  row.appendChild(bubble);byId('messages').appendChild(row);scrollBottom();
}
function tags(id,items,prefix=''){
  byId(id).replaceChildren();
  for(const item of items||[]){const span=document.createElement('span');span.className='sym-tag';span.textContent=prefix+item;byId(id).appendChild(span);}
}
function updateFacts(meta){
  const present=meta.symptoms||[],denied=meta.denied||[],resolved=meta.resolved||[],unknown=meta.unknown||[];
  tags('symptom-tags',present,'Có: ');tags('denied-tags',denied,'Không: ');tags('resolved-tags',resolved,'Đã hết: ');tags('unknown-tags',unknown,'Chưa rõ: ');
  const details=byId('symptom-details');
  details.replaceChildren();
  for(const group of meta.symptom_details||[]){
    const heading=document.createElement('strong');
    heading.textContent=group.label+(group.state==='resolved'?' · Đã hết':'');
    const list=document.createElement('ul');
    for(const item of group.details){
      const line=document.createElement('li');
      line.textContent=item.label+' — '+item.value;
      list.appendChild(line);
    }
    const section=document.createElement('section');
    section.dataset.symptom=group.code;
    section.append(heading,list);
    details.appendChild(section);
  }
  const reports=(meta.reported_conditions||[]).map(item=>item.name+' · '+item.label);
  tags('reported-tags',reports);
  byId('reported-panel').hidden=!reports.length;
  byId('symptom-panel').style.display=present.length+denied.length+resolved.length+unknown.length?'block':'none';
  byId('symMiniBadge').textContent=present.length;
}
function updateResults(results){
  const families={respiratory:'Hô hấp',urinary:'Tiết niệu',digestive:'Tiêu hóa',head:'Đau đầu',allergy:'Da và dị ứng',systemic:'Toàn thân'};
  byId('result-cards').replaceChildren();byId('resMiniConf').textContent='—';
  byId('result-panel').style.display=results?.length?'block':'none';
  for(const result of results||[]){
    const priority=result.severity==='high';
    const card=document.createElement('div');card.className=priority?'result-card result-top':'result-card';card.setAttribute('role','listitem');
    const group=document.createElement('small');group.className='result-group';group.textContent=families[result.family]||'';
    const title=document.createElement('strong');title.textContent=result.name_vi;
    const score=document.createElement('p');score.textContent=priority?'Nên đi khám trong ngày':'Khả năng cần xem xét, chưa phải chẩn đoán';
    const signs=document.createElement('p');
    const signLabel=result.score_type==='research_model_rank'?'Dữ kiện đã dùng: ':'Đã khớp: ';
    signs.textContent=(result.supporting_names||[]).length?signLabel+result.supporting_names.join(', '):'';
    if(group.textContent)card.append(group);
    card.append(title,score,signs);
    if(result.missing_names?.length){const missing=document.createElement('p');missing.textContent='Cần bổ sung: '+result.missing_names.join(', ');card.append(missing);}
    byId('result-cards').appendChild(card);
  }
  if(results?.length)byId('resMiniConf').textContent=String(results.length);
}
function loading(on){byId('aiLoadingCard').classList.toggle('visible',on);byId('stageLabel').textContent='Đang xử lý mô tả';}
async function resetChat(){
  if(resetting)return;
  resetting=true;
  const version=++requestVersion;
  activeController?.abort();activeController=null;
  byId('sendBtn').disabled=true;setStatus('Đang làm mới');
  try{
    await caseReady;
    const res=await tabFetch('/api/reset',{method:'POST'});if(!res.ok)throw new Error();
    if(version!==requestVersion)return;
    retryTurn=null;
    byId('messages').replaceChildren();byId('userInput').value='';autoResize(byId('userInput'));updateFacts({});updateResults([]);updateFollowup(null);
    if(byId('cloudConsent'))byId('cloudConsent').checked=false;
    appendMessage('bot','Đã làm mới. Bạn hãy mô tả triệu chứng hiện tại.');closeSidebar();lastStatus='Đang hoạt động';setStatus(lastStatus);
  }catch(_){
    if(version===requestVersion){appendMessage('bot','Không làm mới được phiên. Vui lòng thử lại.');setStatus('Chưa làm mới được phiên');}
  }finally{
    resetting=false;
    if(version===requestVersion){byId('sendBtn').disabled=false;loading(false);}
  }
}
async function sendMessage(){
  const text=byId('userInput').value.trim();if(!text||byId('sendBtn').disabled)return;
  const cloudConsent=byId('cloudConsent');
  const approved=cloudConsent?.checked===true;
  if(cloudConsent&&!cloudConsent.dataset.semantic)cloudConsent.checked=false;
  const isRetry=retryTurn?.text===text;
  const turnId=isRetry?retryTurn.id:newId();
  retryTurn={text,id:turnId};
  const version=++requestVersion;
  activeController?.abort();
  const controller = new AbortController();
  activeController = controller;
  let timedOut = false;
  let safetyActive = false;
  const deadline = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, 10000);
  function restoreDraft(){
    const input=byId('userInput');
    if(!input.value){input.value=text;autoResize(input);}
  }
  byId('userInput').value='';autoResize(byId('userInput'));byId('sendBtn').disabled=true;
  if(!isRetry)appendMessage('user',text);
  loading(true);setStatus('Đang xử lý');
  const accept=data=>{
    if(version!==requestVersion)return;
    if(data.type==='meta'){
      updateFacts(data);updateProcessing(data.processing);
      safetyActive=updateSafety(data);
      if(!safetyActive)updateFollowup('pending_question' in data ? data.pending_question : data.followup,data.dialogue);
    }
    if(data.type==='text'){appendMessage('bot',data.content);loading(false);}
    if(data.type==='done'&&!safetyActive)updateResults(data.results||[]);
  };
  try{
    await caseReady;
    const message={message:text,turn_id:turnId};
    if(approved)message.cloud_consent=true;
    const response=await tabFetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(message),signal:controller.signal});
    if(response.headers.get('content-type')?.includes('text/event-stream')){
      const reader=response.body.getReader(),decoder=new TextDecoder();let buffer='';
      let completed = false;
      while(true){const {value,done}=await reader.read();buffer+=decoder.decode(value||new Uint8Array(),{stream:!done});
        const blocks=buffer.split('\n\n');buffer=blocks.pop()||'';
        for (const block of blocks) {
          const line = block.split('\n').find(event => event.startsWith('data: '));
          if (!line) continue;
          const data = JSON.parse(line.slice(6));
          accept(data);
          if (data.type === 'done') completed = true;
        }
        if(done)break;
      }
      if (!completed) throw new Error('Incomplete chat response');
    }else{
      const data=await response.json();if(version!==requestVersion)return;
      if(!response.ok){
        if(['duplicate_turn','session_reset','concurrent_turn'].includes(data.error)){
          await restoreCase(data.error==='session_reset');
          if(version!==requestVersion)return;
          retryTurn=null;
          if(data.error!=='duplicate_turn'){restoreDraft();appendMessage('bot',data.reply);}
        }else{
          restoreDraft();
          appendMessage('bot',data.reply||'Yêu cầu chưa thực hiện được. Vui lòng thử lại.');
        }
        return;
      }
      if(data.intent==='reset'){byId('messages').replaceChildren();updateFacts({});updateResults([]);updateFollowup(null);lastStatus='Đang hoạt động';}
      updateProcessing(data.processing);
      const urgent=updateSafety(data);
      if(data.reply)appendMessage('bot',data.reply);
      if(data.intent!=='greeting'&&data.intent!=='help'){
        updateFacts(data);if(!urgent)updateFollowup(data.pending_question??data.followup??null,data.dialogue);
      }
      if(!urgent)updateResults(data.results||[]);
    }
    if(version===requestVersion){
      retryTurn=null;
      if(isRetry)await restoreCase();
    }
  } catch (error) {
    if (version === requestVersion) {
      restoreDraft();
      if (timedOut) appendMessage('bot', 'Chưa nhận được phản hồi sau 10 giây. Bạn có thể gửi lại.');
      else if (error.name !== 'AbortError') appendMessage('bot', 'Kết nối bị gián đoạn. Bạn có thể gửi lại.');
    }
  } finally {
    clearTimeout(deadline);
    if (version === requestVersion) {
      loading(false);
      setStatus(lastStatus);
      byId('sendBtn').disabled = false;
      activeController = null;
    }
  }
}
async function requestJSON(url,data,headers={}){
  const options=data===undefined?{headers}:{method:'POST',headers:{'Content-Type':'application/json',...headers},body:JSON.stringify(data)};
  const response=await tabFetch(url,options);const result=await response.json();if(!response.ok)throw new Error(result.reply||result.error||'Yêu cầu không thành công');return result;
}
byId('sidebarOverlay').addEventListener('click',()=>closeSidebar(true));
document.addEventListener('keydown',event=>{if(event.key==='Escape'&&sidebarOpen)closeSidebar(true);});
byId('welcome-time').textContent=formatTime();
function updateFollowup(question,dialogue){
  if(dialogue?.pending_paused)question=null;
  byId('followupPanel').hidden=question?.kind!=='differential';
  byId('followupText').textContent=question?.text||'';
  byId('followupReason').textContent=question?.reason||'';
}
async function restoreCase(replaceEmpty=false){
  if(resetting)return;
  const version=requestVersion;
  try{
    const data=await requestJSON('/api/case');if(version!==requestVersion||resetting)return;
    updateFacts(data);updateProcessing(data.processing);
    if(!updateSafety(data)){updateResults(data.results||[]);updateFollowup(data.followup,data.dialogue);}
    setStatus(lastStatus);
    if(data.messages?.length || replaceEmpty){byId('messages').replaceChildren();for(const message of data.messages || [])appendMessage(message.role==='user'?'user':'bot',message.content);}
    if(data.urgent)appendMessage('bot','Phiên trước có cảnh báo cần ưu tiên đánh giá y tế. Nếu dấu hiệu vẫn đang xảy ra, không chờ kết quả đối chiếu của ứng dụng.');
  }
  catch(_){if(version===requestVersion)setStatus('Chưa tải được phiên. Bạn có thể thử làm mới.');}
}
async function downloadSummary(){
  try{const data=await requestJSON('/api/case');const blob=new Blob([data.summary_text],{type:'text/plain;charset=utf-8'});const url=URL.createObjectURL(blob);const link=document.createElement('a');link.href=url;link.download='Tom_tat_phien_Y_AI.txt';link.click();URL.revokeObjectURL(url);}
  catch(_){appendMessage('bot','Chưa tải được tóm tắt. Vui lòng thử lại.');}
}
byId('summaryBtn').addEventListener('click',downloadSummary);
if(typeof document.querySelectorAll==='function')document.querySelectorAll('[data-answer]').forEach(button=>button.addEventListener('click',()=>insertAnswer(button.dataset.answer)));
function insertAnswer(answer){byId('userInput').value=answer;sendMessage();}
caseReady=restoreCase();
window.addEventListener('pageshow',event=>{if(event.persisted)caseReady=restoreCase();});
