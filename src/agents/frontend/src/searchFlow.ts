import type {Interpretation,StructuredQuery,TimeRange} from './api.ts';

export type SearchScope={cameraIds:string[]|null;timeRange:TimeRange|null};
export type InterpretedFlowResult<T>={status:'searched';interpretation:Interpretation;query:StructuredQuery;response:T}|{status:'needs_clarification'|'error'|'invalid_query';interpretation:Interpretation;query:null;response:null};

const fields=new Set(['hat','upper_clothing','lower_clothing','handbag','backpack']);
const colors=new Set(['black','white','gray','red','orange','yellow','green','blue','purple','pink','brown','beige']);
export function isValidatedQuery(value:unknown):value is StructuredQuery{
 if(!value||typeof value!=='object')return false;
 const q=value as Partial<StructuredQuery>;
 if(q.logic!=='and'||!Array.isArray(q.conditions)||!Array.isArray(q.camera_ids)&&q.camera_ids!==null||q.video_ids!==null)return false;
 if(q.camera_ids?.some(id=>typeof id!=='string')||!((q.semantic_query===null)||typeof q.semantic_query==='string'))return false;
 if(q.time_range!==null&&(!q.time_range||!Number.isSafeInteger(q.time_range.start_ms)||!Number.isSafeInteger(q.time_range.end_ms)||q.time_range.start_ms<0||q.time_range.start_ms>q.time_range.end_ms))return false;
 return q.conditions.every(c=>Boolean(c&&fields.has(c.field)&&[null,true,false].includes(c.present)&&(c.colors_any===null||Array.isArray(c.colors_any))&&(c.colors_all===null||Array.isArray(c.colors_all))&&[...(c.colors_any??[]),...(c.colors_all??[])].every(color=>colors.has(color))));
}

export async function runInterpretedSearch<T>(text:string,scope:SearchScope,interpret:(text:string)=>Promise<Interpretation>,search:(query:StructuredQuery)=>Promise<T>):Promise<InterpretedFlowResult<T>>{
 const interpretation=await interpret(text);
 if(interpretation.status==='needs_clarification')return {status:'needs_clarification',interpretation,query:null,response:null};
 if(interpretation.status!=='ok')return {status:'error',interpretation,query:null,response:null};
 if(!isValidatedQuery({...interpretation.interpreted_query,video_ids:null}))return {status:'invalid_query',interpretation,query:null,response:null};
 const query:StructuredQuery={...(interpretation.interpreted_query as StructuredQuery),camera_ids:scope.cameraIds,video_ids:null,time_range:scope.timeRange};
 return {status:'searched',interpretation,query,response:await search(query)};
}

export async function runEditedSearch<T>(edited:StructuredQuery,search:(query:StructuredQuery)=>Promise<T>):Promise<T>{
 if(!isValidatedQuery({...edited,video_ids:null}))throw new Error('Invalid manual query');
 return search({...edited,video_ids:null});
}
