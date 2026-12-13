import test from 'node:test';
import assert from 'node:assert/strict';
import {runInterpretedSearch,runEditedSearch,isValidatedQuery} from '../src/searchFlow.ts';
import type {Interpretation,StructuredQuery} from '../src/api.ts';

const query:StructuredQuery={camera_ids:null,video_ids:['ignored'],time_range:null,conditions:[],logic:'and',semantic_query:null};
const ok:Interpretation={status:'ok',interpreted_query:query,clarification:null,unsupported_terms:[],diagnostics:[]};

test('interpreted send searches exactly once with camera scope, null videos, and global time',async()=>{
 const calls:string[]=[];
 const result=await runInterpretedSearch('find person',{cameraIds:['cam-1'],timeRange:{start_ms:1000,end_ms:5000}},async()=>ok,async q=>{calls.push('search');return q;});
 assert.equal(calls.length,1);assert.equal(result.status,'searched');
 if(result.status==='searched'){assert.deepEqual(result.query.camera_ids,['cam-1']);assert.equal(result.query.video_ids,null);assert.deepEqual(result.query.time_range,{start_ms:1000,end_ms:5000});}
});

test('default interpreted scope stays all cameras, all time, null videos, and null semantic description',async()=>{
 const result=await runInterpretedSearch('find someone',{cameraIds:null,timeRange:null},async()=>({...ok,interpreted_query:{...query,video_ids:null}}),async q=>q);
 assert.equal(result.status,'searched');
 if(result.status==='searched'){assert.equal(result.query.camera_ids,null);assert.equal(result.query.video_ids,null);assert.equal(result.query.time_range,null);assert.equal(result.query.semantic_query,null);}
});

test('clarification and error interpretations never call search',async()=>{
 for(const status of ['needs_clarification','error'] as const){let calls=0;const response={...ok,status,interpreted_query:status==='error'?null:query};
  const result=await runInterpretedSearch('ambiguous',{cameraIds:null,timeRange:null},async()=>response,async()=>{calls++;return null;});
  assert.equal(result.status,status);assert.equal(calls,0);
 }
});

test('manual edited query bypasses interpret and always retains null video scope',async()=>{
 let searches=0;const edited={...query,video_ids:['old-video'],semantic_query:'  blue coat  '};
 const result=await runEditedSearch(edited,async q=>{searches++;return q;});
 assert.equal(searches,1);assert.equal(result.video_ids,null);assert.equal(result.semantic_query,'  blue coat  ');
});

test('query validation rejects malformed backend interpretation',()=>{
 assert.equal(isValidatedQuery({...query,video_ids:null}),true);
 assert.equal(isValidatedQuery({...query,conditions:[{field:'unknown',present:null,colors_any:null,colors_all:null}]}),false);
 assert.equal(isValidatedQuery({...query,conditions:[{field:'hat',present:true,colors_all:null}]}),false);
});
