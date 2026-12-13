import test from 'node:test';
import assert from 'node:assert/strict';
import { clampReplayTime, getReplayRange } from '../src/replayRange.ts';

test('replay range is clamped to the source video and repairs inverted bounds', () => {
  assert.deepEqual(getReplayRange(-1000, 90000, 60), { startSec: 0, endSec: 60 });
  assert.deepEqual(getReplayRange(50000, 20000, 60), { startSec: 50, endSec: 50 });
});

test('seeking stays within the selected interval', () => {
  const range = getReplayRange(12000, 28000);
  assert.equal(clampReplayTime(0, range), 12);
  assert.equal(clampReplayTime(20, range), 20);
  assert.equal(clampReplayTime(40, range), 28);
});
