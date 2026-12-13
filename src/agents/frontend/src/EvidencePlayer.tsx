import {useEffect,useMemo,useRef,useState} from 'react';
import {type Evidence,type SampleMedia,type TrackBox,getTrackBoxes} from './api';
import {useI18n} from './locale';

type Props={video:string;evidence:Evidence;media:SampleMedia|undefined;trackId?:string;startMs?:number;endMs?:number};
const format=(seconds:number)=>`${Math.floor(seconds/60).toString().padStart(2,'0')}:${Math.floor(seconds%60).toString().padStart(2,'0')}`;

export default function EvidencePlayer({video,evidence,media,trackId,startMs,endMs}:Props){
 const {t}=useI18n();
 const ref=useRef<HTMLVideoElement>(null),[error,setError]=useState(false),[invalidTime,setInvalidTime]=useState(false),[retry,setRetry]=useState(0),[duration,setDuration]=useState(0),[playing,setPlaying]=useState(false),[position,setPosition]=useState(evidence.time_ms/1000),[showBox,setShowBox]=useState(true),[trackBoxes,setTrackBoxes]=useState<TrackBox[]>([]),[videoDim,setVideoDim]=useState<{w:number;h:number}|null>(null);
 const sample=evidence.time_ms/1000;
 const start=useMemo(()=>startMs!==undefined?Math.max(0,startMs/1000):Math.max(0,sample-15),[startMs,sample]);
 const end=useMemo(()=>endMs!==undefined&&endMs>0?(duration>0?Math.min(duration,Math.max(start,endMs/1000)):Math.max(start,endMs/1000)):(duration>0?Math.min(duration,sample+15):sample+15),[endMs,duration,start,sample]);
 const playbackEnd=Math.max(start+0.1,end);
 const width=videoDim?.w??media?.metadata.frame_width??1280;
 const height=videoDim?.h??media?.metadata.frame_height??720;

 useEffect(()=>{
  setTrackBoxes([]);
  if(!trackId)return;
  const controller=new AbortController();
  getTrackBoxes(trackId,controller.signal)
   .then(boxes=>{if(!controller.signal.aborted)setTrackBoxes(boxes);})
   .catch(()=>{if(!controller.signal.aborted)setTrackBoxes([]);});
  return()=>controller.abort();
 },[trackId]);

 useEffect(()=>{
  setError(false);setInvalidTime(false);setRetry(0);setDuration(0);setPosition(sample);
  setPlaying(false);
  const element=ref.current;
  if(element&&element.readyState>=1){
    try{element.currentTime=sample;}catch{setInvalidTime(true);}
  }
 },[video,evidence.sample_id,sample]);

 useEffect(()=>{const element=ref.current;return()=>element?.pause();},[video,evidence.sample_id,retry]);

 const seek=(value:number)=>{const el=ref.current;if(!el||el.readyState<1)return;el.pause();el.currentTime=Math.max(start,Math.min(playbackEnd,value));setPosition(el.currentTime);setPlaying(false);};
 const toggle=()=>{
  const el=ref.current;
  if(!el)return;
  if(el.paused){
   if(Math.abs(el.currentTime-sample)>12||el.currentTime<start||el.currentTime>=playbackEnd){el.currentTime=sample;setPosition(sample);}
   setError(false);
   el.play().then(()=>setPlaying(true)).catch(()=>setError(true));
  }else{
   el.pause();
   setPlaying(false);
  }
 };

 const activeBox=useMemo(()=>{
  const curMs=position*1000;
  if(trackBoxes.length>0){
   let closest=trackBoxes[0];
   let minDiff=Math.abs(closest.time_ms-curMs);
   for(let i=1;i<trackBoxes.length;i++){
    const diff=Math.abs(trackBoxes[i].time_ms-curMs);
    if(diff<minDiff){minDiff=diff;closest=trackBoxes[i];}
   }
   if(minDiff<=600)return closest.bbox_xyxy;
  }
  if(evidence.bbox_xyxy&&Math.abs(position-sample)<=1.5)return evidence.bbox_xyxy;
  return null;
 },[trackBoxes,position,sample,evidence.bbox_xyxy]);

 return <section className="video-evidence">
   <div className="media-heading" style={{display:'flex',justifyContent:'space-between',alignItems:'center',flexWrap:'wrap',gap:'8px',marginBottom:'10px'}}>
   <div><strong style={{color:'var(--accent)',fontSize:'13px'}}>{t('evidencePlayerCaption')}</strong><span style={{marginLeft:'8px',color:'var(--text-dim)',fontSize:'11px'}}>{t('evidenceAtTime',{time:sample.toFixed(3)})}</span></div>
   <div style={{display:'flex',alignItems:'center',gap:'8px'}}>
    <label className="bbox-toggle-badge"><input type="checkbox" checked={showBox} onChange={e=>setShowBox(e.target.checked)}/>{t('evidenceTrackBox')}</label>
   </div>
  </div>
  <div className="evidence-video-frame" style={{position:'relative',width:'100%',aspectRatio:`${width}/${height}`,background:'#000',borderRadius:'8px',overflow:'hidden',border:'1px solid var(--border)'}}>
  <video key={`${video}-${evidence.sample_id}-${retry}`} ref={ref} preload="auto" muted playsInline src={retry?`${video}?retry=${retry}`:video} style={{width:'100%',height:'100%',maxHeight:'none',objectFit:'contain',display:'block'}} onLoadedMetadata={e=>{const el=e.currentTarget;if(el.videoWidth&&el.videoHeight){setVideoDim({w:el.videoWidth,h:el.videoHeight});}const actualDuration=el.duration;if(!Number.isFinite(actualDuration)||actualDuration<=0||!Number.isFinite(sample)||sample<0||sample>=actualDuration){setInvalidTime(true);return;}setDuration(actualDuration);try{el.currentTime=sample;setPosition(sample);}catch{setInvalidTime(true);}}} onLoadedData={e=>{const el=e.currentTarget;if(Number.isFinite(sample)&&sample>=0&&Math.abs(el.currentTime-sample)>0.1){try{el.currentTime=sample;}catch{}}}} onPlay={()=>setPlaying(true)} onPause={()=>setPlaying(false)} onTimeUpdate={e=>{const el=e.currentTarget;setPosition(el.currentTime);if(el.currentTime>=playbackEnd){el.pause();el.currentTime=sample;setPosition(sample);setPlaying(false);}}} onError={()=>{setError(true);}} aria-label={t('evidenceVideoAria')}/>
   {showBox&&activeBox&&<svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="xMidYMid meet" style={{position:'absolute',inset:0,width:'100%',height:'100%',pointerEvents:'none'}} aria-label={t('evidenceTargetBox')}><rect x={activeBox[0]} y={activeBox[1]} width={activeBox[2]-activeBox[0]} height={activeBox[3]-activeBox[1]} fill="rgba(244, 202, 48, 0.2)" stroke="#ffe34d" strokeWidth="3" vectorEffect="non-scaling-stroke"/><rect x={activeBox[0]} y={Math.max(0,activeBox[1]-20)} width={Math.max(54,(activeBox[2]-activeBox[0])*0.6)} height="18" fill="#14171a" stroke="#ffe34d" strokeWidth="1" rx="2"/><text x={activeBox[0]+4} y={Math.max(13,activeBox[1]-7)} fill="#ffe34d" fontSize="10" fontWeight="bold" fontFamily="monospace">{t('searchObject')}</text></svg>}
  </div>
  {invalidTime?<p className="media-note">{t('evidenceInvalidTime')}</p>:<div className="evidence-replay-controls" style={{marginTop:'10px'}}><button type="button" onClick={toggle} style={{fontWeight:600}}>{playing?`⏸ ${t('evidencePause')}`:`▶ ${t('evidenceResume')}`}</button><input type="range" min={start} max={playbackEnd} step="0.1" value={Math.max(start,Math.min(playbackEnd,position))} onChange={e=>seek(Number(e.target.value))} aria-label={t('evidenceSeekReplay')}/><span>{format(start)}–{format(playbackEnd)}</span></div>}
  {error&&<p className="inline-error" role="alert">{t('evidencePlaybackError')} <button type="button" className="inline-link" onClick={()=>{setError(false);setRetry(x=>x+1);}}>{t('evidenceRetry')}</button></p>}
 </section>;
}
