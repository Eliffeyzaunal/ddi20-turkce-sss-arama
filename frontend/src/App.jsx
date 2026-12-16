import React, {useEffect, useState, lazy, Suspense} from 'react';
import {Search, BarChart3, Database, Layers, FlaskConical, Menu, ExternalLink, Loader2, ChevronRight, Code2, Activity, FileQuestion, AlertCircle, Home, ShieldCheck, LockKeyhole, UploadCloud, LogOut, RefreshCw} from 'lucide-react';
import {api,enableProduct,setAdminToken} from './api';
import {ProductHome,AdminGate,CorpusPage} from './Product.jsx';
const AdvancedSearch=lazy(()=>import('./AdvancedSearch.jsx'));
const Performance=lazy(()=>import('./ResearchPerformance.jsx').then(m=>({default:m.Performance})));
const Monitor=lazy(()=>import('./ProductMonitor.jsx').then(m=>({default:m.Monitor})));
const Models=lazy(()=>import('./ResearchPages.jsx').then(m=>({default:m.Models})));
const Eda=lazy(()=>import('./ResearchPages.jsx').then(m=>({default:m.Eda})));
const Ablation=lazy(()=>import('./ResearchPages.jsx').then(m=>({default:m.Ablation})));
const Errors=lazy(()=>import('./ResearchPages.jsx').then(m=>({default:m.Errors})));
const SqlLab=lazy(()=>import('./ResearchPages.jsx').then(m=>({default:m.SqlLab})));
const NAV = [{id:'search',name:'Akıllı arama',icon:Search},{id:'models',name:'Model karşılaştırma',icon:BarChart3},{id:'eda',name:'Veri analizi',icon:Layers},{id:'ablation',name:'Ablation deneyleri',icon:FlaskConical},{id:'errors',name:'Hata analizi',icon:FileQuestion},{id:'sql',name:'SQL laboratuvarı',icon:Database},{id:'performance',name:'Canlı performans',icon:Activity}];
const TITLES = {search:['Akıllı arama','Türkçe soru-cevap keşfi'],models:['Model karşılaştırma','V6 / Bilgi erişimi deneyleri'],eda:['Veri analizi','Bronze / Silver / Gold'],ablation:['Ablation deneyleri','V6 / Bileşen katkıları'],errors:['Hata analizi','V6 / Nitel inceleme'],sql:['SQL laboratuvarı','Salt okunur veri ambarı'],performance:['Canlı performans','V8–V15 · Yerel ölçümler']};
function useRemote(path){const [state,setState]=useState({data:null,error:null,loading:true});useEffect(()=>{let active=true;if(!path){setState({data:null,error:null,loading:false});return;}setState({data:null,error:null,loading:true});api(path).then(data=>active&&setState({data,error:null,loading:false})).catch(error=>active&&setState({data:null,error:error.message,loading:false}));return()=>{active=false};},[path]);return state;}
function Loading(){return <div className="loading"><Loader2 size={20} className="spin"/> Veriler okunuyor...</div>}
function Notice({children,type='info'}){const I=type==='error'?AlertCircle:Activity;return <div className={`notice ${type}`}><I size={17}/><div>{children}</div></div>}

class PageBoundary extends React.Component {
 constructor(props){super(props);this.state={failed:false};}
 static getDerivedStateFromError(){return {failed:true};}
 render(){return this.state.failed?<section className="panel" role="alert"><h2>Sayfa yüklenemedi.</h2><p className="prod-muted">Sayfayı yenileyebilir veya soldaki menüden başka bir bölüme geçebilirsiniz.</p><button className="secondary" onClick={()=>window.location.reload()}><RefreshCw size={16}/> Yenile</button></section>:this.props.children;}
}

export default function App(){
 const [dark,setDark]=useState(()=>{try{return localStorage.getItem('ddi20.theme')==='dark'}catch{return false}});
 useEffect(()=>{document.documentElement.dataset.theme=dark?'dark':'light';try{localStorage.setItem('ddi20.theme',dark?'dark':'light')}catch{}},[dark]);
 const [page,setPage]=useState('overview'),[mobile,setMobile]=useState(false),[admin,setAdmin]=useState(false);
 const health=useRemote('/status'),metrics=useRemote(['search','models'].includes(page)?'/metrics':null),product=useRemote('/product/info');const status=health.data;
 const productReady=Boolean(product.data?.edition);useEffect(()=>{enableProduct(productReady);if(!product.loading&&!productReady)setPage(p=>p==='overview'?'search':p)},[productReady,product.loading]);
 const ready=status?.e5_index_ready&&status?.e5_dependencies;const scopeReady=status?.methods?.some(m=>m.id==='Quality search V15 scope'&&m.available);
 const navigate=id=>{setPage(id);setMobile(false);window.scrollTo({top:0,behavior:'smooth'})};
 const signout=()=>{setAdminToken('');setAdmin(false)};
 const titles={...TITLES,overview:['Ürün genel bakışı','Knowledge Workspace'],monitor:['Sistem izleme','Operasyon'],corpus:['Kurum bilgi tabanı','Entegrasyon']};
 const protectedPage=['monitor','corpus','sql','errors'].includes(page);
 const navItem=({id,name,icon:Icon})=><button key={id} onClick={()=>navigate(id)} className={page===id?'nav-item current':'nav-item'} aria-current={page===id?'page':undefined}><Icon size={18}/><span>{name}</span>{page===id&&<span className="nav-dot"/>}</button>;
 return <div className="shell"><aside className={`sidebar ${mobile?'open':''}`}><div className="brand"><div className="brand-mark"><Search size={23}/><span/></div><div><strong>DDI-20</strong><small>KNOWLEDGE WORKSPACE</small></div></div>
 <div className="nav-heading">ÜRÜN</div><nav aria-label="Urun">{navItem({id:'overview',name:'Genel bakış',icon:Home})}{navItem(NAV[0])}{navItem(NAV[6])}</nav>
 <div className="nav-heading">ARAŞTIRMA</div><nav aria-label="Arastirma">{NAV.slice(1,6).map(navItem)}</nav>
 <div className="nav-heading">YÖNETİM</div><nav aria-label="Yonetim">{navItem({id:'monitor',name:'Sistem izleme',icon:ShieldCheck})}{navItem({id:'corpus',name:'Kurum bilgi tabanı',icon:UploadCloud})}</nav>
 <div className="nav-heading">KAYNAKLAR</div><a className="nav-item" href="/docs" target="_blank" rel="noreferrer"><Code2 size={18}/><span>Swagger API</span><ExternalLink size={13}/></a>
 <div className="sidebar-bottom"><div className="status-row"><span className={`signal ${status?'green':health.error?'red':'amber'}`}/>{status?'Yerel API bağlı':health.error?'API bağlantısı yok':'API bağlanıyor'}</div><div className="mini-info"><span>V15 kapsam filtresi</span><b>{scopeReady?'Hazır':'Kontrol gerekli'}</b></div><div className="mini-info"><span>Yönetim</span><b>{admin?'Yetkili':'Korumalı'}</b></div><div className="sidebar-foot">Fırat Üniversitesi / NLP<br/>V15 Product Edition</div></div></aside>
 {mobile&&<div className="mobile-overlay" onClick={()=>setMobile(false)}/>}
 <div className="main"><header className="topbar"><div className="breadcrumb"><button className="mobile-toggle" onClick={()=>setMobile(true)} aria-label="Menüyü aç"><Menu size={24}/></button><span>DDI-20</span><ChevronRight size={15}/><strong>{titles[page]?.[0]}</strong></div><div className="top-actions">{admin&&<button className="secondary btn-sm" onClick={signout} title="Yonetici cikisi"><LogOut size={15}/> <span className="desktop-tag">Çıkış</span></button>}<button className="secondary btn-sm" aria-label="Temayı değiştir" onClick={()=>setDark(d=>!d)}>{dark?'Açık tema':'Koyu tema'}</button><span className="tag desktop-tag"><LockKeyhole size={14}/> {productReady?'Product / Yerel':'Araştırma modu'}</span><span className={`connection ${ready?'ready':''}`}><span className="signal"/>{ready?'E5 hazır':'Klasik arama'}</span></div></header>
 <main className="workspace">{health.error&&<Notice type="error">API durumu okunamadı: {health.error}</Notice>}{!product.loading&&!productReady&&<Notice>Product Edition API etkin değil. Korumalı ürün modunu BASLAT_URUN.bat ile başlatın.</Notice>}
 <PageBoundary key={page}><Suspense fallback={<Loading/>}>
 {page==='overview'&&<ProductHome info={product.data} status={status} onNavigate={navigate} admin={admin}/>}
 {page==='search'&&<AdvancedSearch status={status} metricData={metrics.data} onNavigate={navigate}/>}
 {page==='models'&&<Models {...metrics}/>}{page==='eda'&&<Eda/>}{page==='ablation'&&<Ablation/>}{page==='performance'&&<Performance/>}
 {protectedPage&&(productReady?(admin?(page==='monitor'?<Monitor onExpire={signout}/>:page==='corpus'?<CorpusPage onExpire={signout}/>:page==='errors'?<Errors/>:<SqlLab/>):<AdminGate onAuth={setAdmin}/>):(page==='sql'?<SqlLab/>:page==='errors'?<Errors/>:<Notice>Product Edition başlatıcısı gerekli.</Notice>))}
 </Suspense></PageBoundary>
 <footer className="footer"><span>DDI-20 / Knowledge Workspace</span><span>V15 sabit model { '·' } Yerel prototip</span></footer></main></div></div>
}
