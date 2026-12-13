import type {SearchMatch,StructuredQuery} from './api.ts';

export function matchEvidenceSummary(matched:SearchMatch['matched_conditions'],sampleId:string,query:StructuredQuery){
 const active=new Set(query.conditions.flatMap((condition,index)=>condition.present!==null||(condition.colors_any?.length??0)>0||(condition.colors_all?.length??0)>0?[index]:[]));
 const recordMatched=new Set(matched.filter(condition=>active.has(condition.condition_index)).map(condition=>condition.condition_index)).size;
 const selectedMatched=new Set(matched.filter(condition=>active.has(condition.condition_index)&&condition.evidence_ids.includes(sampleId)).map(condition=>condition.condition_index)).size;
 return {matched:selectedMatched,recordMatched,total:active.size};
}
export function describeEvidenceAtSample(description:SearchMatch['record']['description'],sampleId:string):'frame'|'object'|'none'{
 if(!description?.text)return 'none';
 return description.evidence_ids.includes(sampleId)?'frame':'object';
}
export function semanticScoreLabel(score:number|null){
 return score===null||!Number.isFinite(score)?'Chưa có điểm cosine được trả về':`Điểm cosine: ${score.toFixed(3)}`;
}
export function matchTrustLabel(hasHardConditions:boolean){
 return hasHardConditions?'Khớp điều kiện thuộc tính':'Ứng viên trong camera và thời gian đã chọn';
}
export function bboxFitsFrame(box:[number,number,number,number],width:number,height:number){
 return Number.isFinite(width)&&Number.isFinite(height)&&width>0&&height>0&&box.every(Number.isFinite)&&box[0]>=0&&box[1]>=0&&box[2]>box[0]&&box[3]>box[1]&&box[2]<=width&&box[3]<=height;
}
