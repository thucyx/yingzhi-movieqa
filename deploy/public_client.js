let publicEndpoint='';
const PUBLIC_CODE='yingzhi.access';
const PUBLIC_CLIENT='yingzhi.client';
let clientId=localStorage.getItem(PUBLIC_CLIENT);
if(!clientId){clientId=crypto.randomUUID();localStorage.setItem(PUBLIC_CLIENT,clientId);}
async function loadEndpoint(){
  const response=await fetch('./endpoint.json?t='+Date.now(),{cache:'no-store'});
  const data=await response.json();
  if(!/^https:\/\/[a-z0-9-]+\.trycloudflare\.com$/.test(data.api_base||''))throw Error('服务正在连接，请稍后刷新。');
  publicEndpoint=data.api_base;
}
async function publicApi(path,options={}){
  if(!publicEndpoint)await loadEndpoint();
  const response=await fetch(publicEndpoint+'/api'+path,{...options,headers:{'Content-Type':'application/json','Authorization':'Bearer '+(sessionStorage.getItem(PUBLIC_CODE)||''),'X-Yingzhi-Client':clientId,...(options.headers||{})}});
  let data;try{data=await response.json();}catch{throw Error('服务连接暂时中断，请稍后刷新。');}
  if(!response.ok){if(response.status===401)sessionStorage.removeItem(PUBLIC_CODE);throw Error(typeof data.detail==='string'?data.detail:JSON.stringify(data.detail));}
  if(response.status===202&&data.job_id){
    const deadline=Date.now()+20*60*1000;
    while(Date.now()<deadline){
      await new Promise(resolve=>setTimeout(resolve,2000));
      const job=await publicApi('/jobs/'+data.job_id);
      if(job.status==='done'){
        if(job.http_status>=400)throw Error(job.result.detail||'问答未完成');
        return job.result;
      }
    }
    throw Error('等待时间较长，可稍后重新打开当前对话查看结果。');
  }
  return data;
}
async function startPublicApp(){
  const overlay=document.createElement('div');overlay.className='access-overlay';
  const form=document.createElement('form');form.className='access-card';
  const title=document.createElement('h1');title.textContent='欢迎来到映知';
  const intro=document.createElement('p');intro.textContent='输入访问码，开始电影问答。无需下载或安装。';
  const input=document.createElement('input');input.type='password';input.placeholder='访问码';input.autocomplete='current-password';input.required=true;input.setAttribute('aria-label','访问码');
  const button=document.createElement('button');button.type='submit';button.textContent='进入问答';
  const message=document.createElement('p');message.className='access-message';message.setAttribute('role','status');
  form.append(title,intro,input,button,message);overlay.append(form);document.body.append(overlay);
  form.onsubmit=async event=>{
    event.preventDefault();button.disabled=true;message.textContent='正在连接知识库…';
    sessionStorage.setItem(PUBLIC_CODE,input.value.trim());
    try{await loadEndpoint();await publicApi('/status');overlay.remove();await init();}
    catch(error){message.textContent=error.message;button.disabled=false;}
  };
  if(sessionStorage.getItem(PUBLIC_CODE)){input.value=sessionStorage.getItem(PUBLIC_CODE);form.requestSubmit();}
  else input.focus();
}
