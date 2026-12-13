import type { WorkspaceCatalog, WorkspaceMatch } from './api';

export const MAX_ACCESS_DURATION_MS = 600_000;

export function formatAccessTime(ms: number): string {
  const value = Math.max(0, Math.floor(ms));
  const seconds = Math.floor(value / 1000);
  const fraction = value % 1000;
  return `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}${fraction ? `.${String(fraction).padStart(3, '0')}` : ''}`;
}

export function parseAccessTime(value: string): number | null {
  const parts = value.trim().split(':');
  if (parts.length > 3 || !parts.every((part, index) =>
    (index === parts.length - 1 ? /^\d+(?:\.\d{1,3})?$/ : /^\d+$/).test(part))) return null;
  const numbers = parts.map(Number);
  if (numbers.slice(1).some(number => number >= 60)) return null;
  const ms = Math.round(numbers.reduce((total, number) => total * 60 + number, 0) * 1000);
  return Number.isSafeInteger(ms) ? ms : null;
}

export function validAccessInterval(start: number | null, end: number | null, duration?: number | null): boolean {
  return start !== null && end !== null && Number.isSafeInteger(start) && Number.isSafeInteger(end)
    && start >= 0 && end > start && end - start <= MAX_ACCESS_DURATION_MS
    && (duration == null || end <= duration);
}

// Source IDs in search records can differ from IDs in the workspace playlist.
// An unresolved selection stays empty so a request cannot silently target another video.
export function resolveAccessScope(catalog: WorkspaceCatalog, cameraId?: string, videoId?: string) {
  const camera = catalog.cameras.find(item => item.camera_id === cameraId);
  if (!videoId) {
    const selected = camera ?? (!cameraId ? catalog.cameras.find(item => item.asset_ids.length > 0) : undefined);
    return { cameraId: selected?.camera_id ?? '', assetId: selected?.asset_ids[0] ?? '' };
  }
  const assets = catalog.assets.filter(asset => asset.asset_id === videoId
    || (asset.source_camera_id === cameraId && asset.source_video_id === videoId));
  const visible = assets.filter(asset => catalog.cameras.some(item => item.asset_ids.includes(asset.asset_id)));
  if (visible.length !== 1) return { cameraId: camera?.camera_id ?? '', assetId: '' };
  const asset = visible[0];
  const selected = camera?.asset_ids.includes(asset.asset_id) ? camera
    : asset.source_camera_id === cameraId || !cameraId
      ? catalog.cameras.find(item => item.asset_ids.includes(asset.asset_id)) : undefined;
  return { cameraId: selected?.camera_id ?? '', assetId: selected ? asset.asset_id : '' };
}

export function accessScopeForMatch(match: WorkspaceMatch) {
  const context = match.playlist_contexts?.[0];
  return { cameraId: context?.camera_id ?? match.record.camera_id, assetId: context?.asset_id ?? match.record.video_id };
}
