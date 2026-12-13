import test from 'node:test';
import assert from 'node:assert/strict';
import { accessScopeForMatch, formatAccessTime, parseAccessTime, resolveAccessScope, validAccessInterval } from '../src/accessRequest.ts';
import type { WorkspaceCatalog, WorkspaceMatch } from '../src/api.ts';

const catalog = {
  cameras: [
    { camera_id: 'empty', asset_ids: [] },
    { camera_id: 'playlist', asset_ids: ['asset-a', 'asset-b'] },
  ],
  assets: [
    { asset_id: 'asset-a', source_camera_id: 'source', source_video_id: 'video-a' },
    { asset_id: 'asset-b', source_camera_id: 'source', source_video_id: 'video-b' },
    { asset_id: 'hidden', source_camera_id: 'hidden-source', source_video_id: 'hidden-video' },
  ],
} as WorkspaceCatalog;

test('request targets the playlist asset instead of the source ID or first video', () => {
  assert.deepEqual(resolveAccessScope(catalog, 'source', 'video-b'), { cameraId: 'playlist', assetId: 'asset-b' });
  assert.deepEqual(resolveAccessScope(catalog, 'playlist', 'asset-b'), { cameraId: 'playlist', assetId: 'asset-b' });
  assert.deepEqual(resolveAccessScope(catalog), { cameraId: 'playlist', assetId: 'asset-a' });
});

test('missing, mismatched, hidden and ambiguous assets never select an unrelated video', () => {
  for (const [cameraId, videoId] of [['source', 'missing'], ['empty', 'asset-b'], ['hidden-source', 'hidden-video']]) {
    assert.equal(resolveAccessScope(catalog, cameraId, videoId).assetId, '');
  }
  const ambiguous = { ...catalog, assets: [...catalog.assets, { ...catalog.assets[1], asset_id: 'asset-a' }] };
  assert.equal(resolveAccessScope(ambiguous, 'source', 'video-b').assetId, '');
});

test('search request uses camera and asset from playlist context with local record times', () => {
  const match = {
    record: { camera_id: 'source', video_id: 'video-b', start_ms: 156, end_ms: 850 },
    playlist_contexts: [{ camera_id: 'playlist', asset_id: 'asset-b', offset_ms: 90000 }],
  } as WorkspaceMatch;
  assert.deepEqual(accessScopeForMatch(match), { cameraId: 'playlist', assetId: 'asset-b' });
  assert.deepEqual(accessScopeForMatch({ ...match, playlist_contexts: [] }), { cameraId: 'source', assetId: 'video-b' });
  const legacy = { ...match };
  Reflect.deleteProperty(legacy, 'playlist_contexts');
  assert.deepEqual(accessScopeForMatch(legacy), { cameraId: 'source', assetId: 'video-b' });
});

test('millisecond intervals and videos shorter than a second retain precision', () => {
  for (const ms of [0, 1, 156, 850, 999, 1000, 60234, 3600123]) {
    assert.equal(parseAccessTime(formatAccessTime(ms)), ms);
  }
  assert.equal(parseAccessTime('01:02:03.456'), 3723456);
  assert.equal(parseAccessTime('1.5'), 1500);
  assert.equal(validAccessInterval(156, 850, 850), true);
});

test('rejects invalid input, out of bounds and oversized intervals', () => {
  for (const value of ['', 'abc', '00:10abc', '1e2', '-1', '00:60', '1:60:00', '1::2', '1.1234', '99999999999999999']) {
    assert.equal(parseAccessTime(value), null, value);
  }
  for (const [start, end, duration] of [[null, 1000, 2000], [0, null, 2000], [0, 0, 2000], [500, 200, 2000], [0, 2001, 2000], [0, 600001, 900000], [-1, 100, 2000]]) {
    assert.equal(validAccessInterval(start, end, duration), false);
  }
  assert.equal(validAccessInterval(0, 600000, 900000), true);
});
