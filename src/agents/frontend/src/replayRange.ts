export type ReplayRange = { startSec: number; endSec: number };

export function getReplayRange(startMs: number, endMs: number, durationSec = 0): ReplayRange {
  const start = Math.max(0, Number.isFinite(startMs) ? startMs : 0) / 1000;
  const end = Math.max(start, (Number.isFinite(endMs) ? endMs : start * 1000) / 1000);
  if (!Number.isFinite(durationSec) || durationSec <= 0) return { startSec: start, endSec: end };
  const startSec = Math.min(start, durationSec);
  return { startSec, endSec: Math.max(startSec, Math.min(end, durationSec)) };
}

export function clampReplayTime(timeSec: number, range: ReplayRange): number {
  return Math.min(range.endSec, Math.max(range.startSec, timeSec));
}
