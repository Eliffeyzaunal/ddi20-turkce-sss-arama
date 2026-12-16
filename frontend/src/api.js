let adminToken = '';
let productMode = false;
export function setAdminToken(value){adminToken = value || ''}
export function enableProduct(value){productMode = Boolean(value)}
export function isProduct(){return productMode}
export async function api(path, options={}) {
  // Keep user query out of the URL in Product Edition. Old research launcher stays compatible.
  if (productMode && path.startsWith('/search?') && !options.method){
    const p=new URLSearchParams(path.slice(path.indexOf('?')+1));
    path='/product/search';
    options={...options,method:'POST',body:JSON.stringify({q:p.get('q')||'',method:p.get('method')||'Quality search V15 scope',k:Number(p.get('k')||5),domain:p.get('domain')||'',topic:p.get('topic')||'',strict:p.get('strict')==='true'})};
  }
  const response = await fetch(`/api${path}`, { ...options, cache:'no-store', headers: {'Content-Type':'application/json', ...(adminToken?{'Authorization':`Bearer ${adminToken}`} : {}), ...options.headers} });
  if (!response.ok) {
    let detail;
    try { detail=(await response.json()).detail; } catch { detail=''; }
    const error = new Error(response.status===429?'Istekte bulunma sinirina ulasildi. Biraz sonra tekrar deneyin.':response.status===503?'Sistem mesgul veya model hazir degil. Tekrar deneyin.':response.status===401?'Yonetici erisimi gerekli.':typeof detail==='string'?detail:`API hatasi (${response.status})`);
    error.status=response.status;error.retryAfter=response.headers.get('Retry-After');throw error;
  }
  return response.json();
}
