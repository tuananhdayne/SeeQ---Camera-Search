import test from 'node:test';
import assert from 'node:assert/strict';
import {bboxFitsFrame,describeEvidenceAtSample,matchEvidenceSummary,semanticScoreLabel,matchTrustLabel} from '../src/resultPresentation.ts';
const query={camera_ids:null,video_ids:null,time_range:null,logic:'and' as const,semantic_query:null,conditions:[{field:'hat' as const,present:true,colors_any:null,colors_all:null},{field:'backpack' as const,present:false,colors_any:null,colors_all:null},{field:'handbag' as const,present:null,colors_any:null,colors_all:null}]};

test('selected frame counts only matched conditions that reference that sample',()=>{
 const summary=matchEvidenceSummary([{condition_index:0,evidence_ids:['s1']},{condition_index:1,evidence_ids:['s2']}],'s1',query);
 assert.deepEqual(summary,{matched:1,recordMatched:2,total:2});
});

test('record description is object-level when it does not reference selected sample',()=>{
 assert.equal(describeEvidenceAtSample({text:'Person wearing a jacket',evidence_ids:['s2']},'s1'),'object');
 assert.equal(describeEvidenceAtSample({text:'Person wearing a jacket',evidence_ids:['s1']},'s1'),'frame');
});

test('semantic label uses only the actual supplied cosine and never invents a percentage',()=>{
 assert.equal(semanticScoreLabel(0.731),'Điểm cosine: 0.731');
 assert.equal(semanticScoreLabel(null),'Chưa có điểm cosine được trả về');
 assert.equal(semanticScoreLabel(null).includes('%'),false);
});

test('scope candidates are never described as verified matches',()=>{
 assert.equal(matchTrustLabel(false),'Ứng viên trong camera và thời gian đã chọn');
 assert.equal(matchTrustLabel(true),'Khớp điều kiện thuộc tính');
});

test('bounding boxes must stay inside a verified full-frame dimension',()=>{
 assert.equal(bboxFitsFrame([10,20,50,80],100,100),true);
 assert.equal(bboxFitsFrame([-1,20,50,80],100,100),false);
 assert.equal(bboxFitsFrame([10,20,101,80],100,100),false);
});
