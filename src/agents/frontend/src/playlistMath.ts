export function reorderAssetIds(assetIds:string[],assetId:string,targetIndex:number):string[]{
 const from=assetIds.indexOf(assetId);
 if(from<0||!Number.isInteger(targetIndex)||targetIndex<0||targetIndex>=assetIds.length)return [...assetIds];
 const next=[...assetIds];next.splice(from,1);next.splice(targetIndex,0,assetId);return next;
}

export type DropReorderResult={ok:true;assetIds:string[]}|{ok:false;reason:'cross_camera'|'missing_asset'|'invalid_target'|'duplicate_asset'};
export function reorderDroppedAsset(sourceCameraId:string,targetCameraId:string,assetIds:string[],assetId:string,targetIndex:number):DropReorderResult{
 if(sourceCameraId!==targetCameraId)return {ok:false,reason:'cross_camera'};
 if(new Set(assetIds).size!==assetIds.length)return {ok:false,reason:'duplicate_asset'};
 if(!assetIds.includes(assetId))return {ok:false,reason:'missing_asset'};
 if(!Number.isInteger(targetIndex)||targetIndex<0||targetIndex>=assetIds.length)return {ok:false,reason:'invalid_target'};
 return {ok:true,assetIds:reorderAssetIds(assetIds,assetId,targetIndex)};
}

export type GlobalPosition={position:number;localTimeMs:number};
export function nextPlaylistPosition(position:number,length:number):number|null{
 if(!Number.isInteger(position)||!Number.isInteger(length)||length<=0||position<0||position>=length)return null;
 return (position+1)%length;
}
export function nextPlayablePosition(position:number,playable:boolean[]):number|null{
 if(!Number.isInteger(position)||position<0||position>=playable.length||playable.length===0)return null;
 for(let step=1;step<=playable.length;step++){
  const next=(position+step)%playable.length;
  if(playable[next])return next;
 }
 return null;
}
export function isTimelineComplete(durations:Array<number|null|undefined>):boolean{
 return durations.length>0&&durations.every(duration=>typeof duration==='number'&&Number.isFinite(duration)&&duration>0);
}

export function locateGlobalTime(durations:Array<number|null|undefined>,globalTimeMs:number):GlobalPosition|null{
 if(!isTimelineComplete(durations)||!Number.isFinite(globalTimeMs)||globalTimeMs<0)return null;
 let remaining=globalTimeMs;
 for(let position=0;position<durations.length;position++){
  const duration=durations[position]!;
  if(remaining<duration)return {position,localTimeMs:remaining};
  if(remaining===duration&&position===durations.length-1)return {position,localTimeMs:duration};
  remaining-=duration;
 }
 return null;
}
