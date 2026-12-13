export type CameraPlaybackState = { assetId: string; seconds: number; updatedAt: number };
export const cameraTimePattern = '([01][0-9]|2[0-3]):[0-5][0-9](:[0-5][0-9])?';
const cameraTimeRegex = new RegExp(`^${cameraTimePattern}$`);
export const isValidCameraTime = (value: string) => cameraTimeRegex.test(value);
type ServerPlaybackState = {
  viewer_id: string;
  playback_asset_id: string | null;
  playback_seconds: number;
  playback_updated_at: number | null;
};

export function formatCameraTime(start: string, elapsed: number) {
  const match = /^([01]\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?$/.exec(start);
  if (!match) return '--:--:--';
  const startSeconds = Number(match[1]) * 3600 + Number(match[2]) * 60 + Number(match[3] ?? 0);
  const value = (startSeconds + Math.floor(elapsed)) % 86400;
  return `${String(Math.floor(value / 3600)).padStart(2, '0')}:${String(Math.floor(value / 60) % 60).padStart(2, '0')}:${String(value % 60).padStart(2, '0')}`;
}

const storageKey = (cameraId: string, viewerId: string) => `camsearch:camera-playback:${viewerId}:${cameraId}`;
const lastServerSave = new Map<string, number>();

export function readCameraPlayback(cameraId: string, server?: ServerPlaybackState): CameraPlaybackState | null {
  let local: CameraPlaybackState | null = null;
  try {
    const raw = localStorage.getItem(storageKey(cameraId, server?.viewer_id ?? ''));
    if (raw) {
      const value = JSON.parse(raw) as Partial<CameraPlaybackState>;
      if (typeof value.assetId === 'string' && Number.isFinite(value.seconds) && value.seconds! >= 0) {
        local = {
          assetId: value.assetId,
          seconds: value.seconds!,
          updatedAt: Number.isFinite(value.updatedAt) ? value.updatedAt! : 0,
        };
      }
    }
  } catch {
    // The backend value remains available when browser storage is unavailable.
  }
  const remote = server?.playback_asset_id ? {
    assetId: server.playback_asset_id,
    seconds: server.playback_seconds,
    updatedAt: (server.playback_updated_at ?? 0) * 1000,
  } : null;
  if (!local) return remote;
  if (!remote) return local;
  return local.updatedAt >= remote.updatedAt ? local : remote;
}

export function resumeCameraTime(playback: CameraPlaybackState, duration: number, now = Date.now()) {
  if (!Number.isFinite(duration) || duration <= 0) return playback.seconds;
  const elapsed = playback.updatedAt > 0 ? Math.max(0, now - playback.updatedAt) / 1000 : 0;
  return (playback.seconds + elapsed) % duration;
}

function save(cameraId: string, viewerId: string, state: CameraPlaybackState) {
  try {
    localStorage.setItem(storageKey(cameraId, viewerId), JSON.stringify(state));
  } catch {
    // Playback still works when browser storage is unavailable.
  }
}

export function saveCameraProgress(cameraId: string, viewerId: string, assetId: string, seconds: number) {
  save(cameraId, viewerId, {
    assetId,
    seconds,
    updatedAt: Date.now(),
  });
}

export function shouldSyncCameraProgress(cameraId: string, viewerId: string, assetId: string, force = false) {
  const now = Date.now();
  const interval = force ? 750 : 5000;
  const key = `${viewerId}:${cameraId}:${assetId}`;
  if (now - (lastServerSave.get(key) ?? 0) < interval) return false;
  lastServerSave.set(key, now);
  return true;
}
