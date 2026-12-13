import { useEffect, useState } from 'react';

export const workspaceSections = ['dashboard', 'live', 'cameras', 'videos', 'jobs', 'requests', 'accounts', 'settings'] as const;
export type WorkspaceSection = typeof workspaceSections[number];
const NAVIGATION_EVENT = 'camsearch:navigate';

export function sectionFromPath(pathname: string): WorkspaceSection | null {
  const path = pathname.replace(/\/+$/, '') || '/';
  if (path === '/app') return 'live';
  if (cameraIdFromPath(path)) return 'live';
  const section = path.startsWith('/app/') ? path.slice('/app/'.length) : '';
  if (section === 'import') return 'videos';
  return workspaceSections.find(value => value === section) ?? null;
}

export function pathForSection(section: WorkspaceSection): string {
  return `/app/${section}`;
}

export function cameraIdFromPath(pathname: string): string | null {
  const match = /^\/app\/live\/([^/]+)\/?$/.exec(pathname);
  if (!match) return null;
  try { return decodeURIComponent(match[1]) || null; } catch { return null; }
}

export function pathForCamera(cameraId: string): string {
  return `/app/live/${encodeURIComponent(cameraId)}`;
}

export function navigateTo(path: string, state: object | null = null): void {
  if (window.location.pathname === path) return;
  window.history.pushState(state, '', path);
  window.dispatchEvent(new Event(NAVIGATION_EVENT));
}

export const SELECT_CAMERA_EVENT = 'camsearch:select-camera';

export function selectSearchCamera(cameraId: string): void {
  window.dispatchEvent(new CustomEvent(SELECT_CAMERA_EVENT, { detail: { cameraId } }));
}

export function usePathname(): string {
  const [pathname, setPathname] = useState(() => window.location.pathname);
  useEffect(() => {
    const update = () => setPathname(window.location.pathname);
    window.addEventListener(NAVIGATION_EVENT, update);
    window.addEventListener('popstate', update);
    return () => {
      window.removeEventListener(NAVIGATION_EVENT, update);
      window.removeEventListener('popstate', update);
    };
  }, []);
  return pathname;
}

