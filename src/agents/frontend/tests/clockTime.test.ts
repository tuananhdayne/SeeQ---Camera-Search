import assert from 'node:assert/strict';
import test from 'node:test';
import { clockTimeToMs, msToClockTime } from '../src/clockTime.ts';

test('clock time converts to and from milliseconds since midnight', () => {
  assert.equal(clockTimeToMs('00:00:00'), 0);
  assert.equal(clockTimeToMs('01:00:00'), 3_600_000);
  assert.equal(msToClockTime(86_399_000), '23:59:59');
});
