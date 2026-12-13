import test from 'node:test';
import assert from 'node:assert/strict';
import {isTimelineComplete,locateGlobalTime,nextPlayablePosition,nextPlaylistPosition,reorderAssetIds,reorderDroppedAsset} from '../src/playlistMath.ts';
import {paginateCameras} from '../src/cameraGrid.ts';
import {acquireSingleFlight,classifyRequestFailure} from '../src/requestState.ts';

test('reordering moves only the requested playlist asset and leaves the source order untouched',()=>{
 const source=['a','b','c'];
 assert.deepEqual(reorderAssetIds(source,'a',2),['b','c','a']);
 assert.deepEqual(source,['a','b','c']);
 assert.deepEqual(reorderAssetIds(source,'missing',1),source);
});

test('drop reordering refuses cross-camera moves and preserves the asset ID multiset',()=>{
 const ids=['asset-a','asset-b','asset-c'];
 assert.deepEqual(reorderDroppedAsset('cam-a','cam-b',ids,'asset-a',2),{ok:false,reason:'cross_camera'});
 const result=reorderDroppedAsset('cam-a','cam-a',ids,'asset-a',2);
 assert.equal(result.ok,true);
 if(result.ok){assert.deepEqual(result.assetIds,['asset-b','asset-c','asset-a']);assert.deepEqual([...result.assetIds].sort(),[...ids].sort());}
 assert.deepEqual(reorderDroppedAsset('cam-a','cam-a',['a','a'],'a',1),{ok:false,reason:'duplicate_asset'});
});

test('global time owns an exact seam at the start of the next asset',()=>{
 assert.deepEqual(locateGlobalTime([30_000,40_000],29_999),{position:0,localTimeMs:29_999});
 assert.deepEqual(locateGlobalTime([30_000,40_000],30_000),{position:1,localTimeMs:0});
 assert.deepEqual(locateGlobalTime([30_000,40_000],70_000),{position:1,localTimeMs:40_000});
});

test('an unknown duration makes global offsets unsafe instead of inventing a position',()=>{
 assert.equal(isTimelineComplete([10_000,null,20_000]),false);
 assert.equal(locateGlobalTime([10_000,null,20_000],5_000),null);
 assert.equal(locateGlobalTime([10_000,20_000],-1),null);
});

test('request failures keep timeout, caller cancellation, and network loss distinct',()=>{
 assert.equal(classifyRequestFailure(true,true),'timeout');
 assert.equal(classifyRequestFailure(false,true),'aborted');
 assert.equal(classifyRequestFailure(false,false),'network');
});

test('only one upload batch can acquire the lock at a time and release is idempotent',()=>{
 const lock={current:false};const release=acquireSingleFlight(lock);
 assert.equal(lock.current,true);assert.equal(acquireSingleFlight(lock),null);
 release?.();release?.();assert.equal(lock.current,false);
 assert.notEqual(acquireSingleFlight(lock),null);
});

test('camera grid pages expose a full NxN set of slots and keep cameras beyond the current page reachable',()=>{
 const cameras=Array.from({length:19},(_,index)=>`cam-${index+1}`);
 const first=paginateCameras(cameras,4,0);
 assert.equal(first.pageCount,2);
 assert.equal(first.slots.length,16);
 assert.equal(first.slots[0],'cam-1');
 assert.equal(first.slots[15],'cam-16');
 const second=paginateCameras(cameras,4,1);
 assert.equal(second.pageIndex,1);
 assert.equal(second.slots.length,16);
 assert.deepEqual(second.slots.slice(0,3),['cam-17','cam-18','cam-19']);
 assert.deepEqual(second.slots.slice(3),Array(13).fill(null));
});

test('camera grid pagination clamps an out-of-range page and supports one camera per page',()=>{
 const result=paginateCameras(['a','b','c'],1,99);
 assert.equal(result.pageIndex,2);
 assert.equal(result.pageCount,3);
 assert.deepEqual(result.slots,['c']);
});

test('playlist previews advance through order and wrap even when a playlist has one item',()=>{
 assert.equal(nextPlaylistPosition(0,1),0);
 assert.equal(nextPlaylistPosition(2,3),0);
 assert.equal(nextPlaylistPosition(-1,3),null);
 assert.equal(nextPlaylistPosition(0,0),null);
});

test('playlist playback skips unavailable videos, wraps, and stops when none are playable',()=>{
 assert.equal(nextPlayablePosition(0,[true,false,true]),2);
 assert.equal(nextPlayablePosition(2,[true,false,true]),0);
 assert.equal(nextPlayablePosition(0,[true]),0);
 assert.equal(nextPlayablePosition(0,[false,false]),null);
});
