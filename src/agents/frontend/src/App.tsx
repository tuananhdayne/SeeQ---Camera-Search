import BrandWordmark from './BrandWordmark';
import { useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { chatWithAgent, getSession, getWorkspaceCatalog, signOut, type Session, type TimeRange, type WorkspaceCatalog } from './api';
import RequestCenter from './RequestCenter';
import AccountManagement from './AccountManagement';
import AdminDashboard from './AdminDashboard';
import { AuthPage, LandingPage } from './PublicPages';
import { ThemeToggle, type ThemeMode, type ThemePreset } from './ThemeSelector';
import VideoImport, { type UploadQueueItem } from './VideoImport';
import WorkspaceViews from './WorkspaceViews';
import SearchDock from './SearchDock';
import SearchConversationView, { type SearchConversation, type SearchTurn } from './SearchConversationView';
import { useI18n, type MessageKey } from './locale';
import { cameraIdFromPath, navigateTo, pathForCamera, pathForSection, sectionFromPath, usePathname, SELECT_CAMERA_EVENT, type WorkspaceSection } from './navigation';

const groups: { title: MessageKey; items: { id: WorkspaceSection; label: MessageKey }[] }[] = [
  { title: 'navMonitoring', items: [{ id: 'dashboard', label: 'navDashboard' }, { id: 'live', label: 'navLive' }, { id: 'cameras', label: 'navCameras' }] },
  { title: 'navData', items: [{ id: 'videos', label: 'navVideos' }, { id: 'jobs', label: 'navJobs' }] },
  { title: 'navOther', items: [{ id: 'requests', label: 'navRequests' }, { id: 'accounts', label: 'navAccounts' }] },
];
function SectionIcon({ section }: { section: WorkspaceSection }) {
  const paths: Record<WorkspaceSection, ReactNode> = {
    dashboard: <><rect x="3" y="3" width="7" height="9" rx="1.5" /><rect x="14" y="3" width="7" height="5" rx="1.5" /><rect x="14" y="12" width="7" height="9" rx="1.5" /><rect x="3" y="16" width="7" height="5" rx="1.5" /></>,
    live: <><circle cx="11" cy="11" r="7" /><path d="m21 21-4.35-4.35" /></>,
    cameras: <><rect x="3" y="4" width="18" height="16" rx="2" /><path d="M3 9h18M8 4v5" /></>,
    videos: <><rect x="3" y="7" width="18" height="13" rx="2" /><path d="m3 7 3-4h12l3 4" /></>,
    jobs: <><circle cx="12" cy="12" r="8.5" /><path d="M12 7v5l3 2" /></>,
    requests: <><rect x="5" y="3" width="14" height="18" rx="2" /><path d="M8 9h8M8 13h8M8 17h5" /></>,
    accounts: <><circle cx="9" cy="8" r="3" /><path d="M3.5 20a5.5 5.5 0 0 1 11 0M16 5.5a3 3 0 0 1 0 5.8M17 14a5 5 0 0 1 3.5 4.8" /></>,
    settings: <><circle cx="12" cy="12" r="3" /><path d="m19 13.5 2 1.2-1.5 2.6-2-.6-1.3.8L16 20h-3l-.3-2.5-1.4-.8-2 .6-1.5-2.6 2-1.2a6 6 0 0 1 0-3L7.8 9.3l1.5-2.6 2 .6 1.4-.8L13 4h3l.3 2.5 1.3.8 2-.6 1.5 2.6-2 1.2a6 6 0 0 1-.1 3Z" /></>,
  };
  return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{paths[section]}</svg>;
}

export function summarizeConversationTitle(raw: string, maxLen = 34): string {
  const cleaned = raw.trim().replace(/\s+/g, ' ');
  if (!cleaned) return 'Cuộc tìm kiếm';
  if (cleaned.length <= maxLen) return cleaned;
  const slice = cleaned.slice(0, maxLen);
  const lastSpace = slice.lastIndexOf(' ');
  if (lastSpace >= 16) {
    return slice.slice(0, lastSpace).trimEnd() + '...';
  }
  return slice.slice(0, maxLen - 3).trimEnd() + '...';
}

export default function App() {
  const pathname = usePathname();
  const cleanPath = pathname.replace(/\/+$/, '') || '/';
  const workspaceSection = sectionFromPath(cleanPath);
  const isAdminAuthRoute = cleanPath === '/admin/login' || cleanPath === '/login/admin' || cleanPath === '/admin';
  const publicAuthRoute = cleanPath === '/login' || isAdminAuthRoute;
  const [session, setSession] = useState<Session | null | undefined>(undefined);
  const [sessionFailure, setSessionFailure] = useState('');
  useEffect(() => {
    let active = true;
    getSession().then(value => { if (active) {setSessionFailure('');setSession(value);} }).catch(problem => { if (active) {setSessionFailure(problem instanceof Error ? problem.message : String(problem));setSession(null);} });
    return () => { active = false; };
  }, []);
  const { t, locale } = useI18n();
  const [themeMode, setThemeMode] = useState<ThemeMode>(() => {
    try {
      const saved = localStorage.getItem('camsearch.themeMode');
      if (saved === 'light' || saved === 'dark' || saved === 'system') return saved;
      return localStorage.getItem('camsearch.theme') === 'light' ? 'light' : 'system';
    } catch {
      return 'system';
    }
  });

  const [themePreset, setThemePreset] = useState<ThemePreset>(() => {
    try {
      const saved = localStorage.getItem('camsearch.themePreset') as ThemePreset | null;
      if (saved && ['light', 'dark', 'seeq-navy', 'cyber-emerald', 'warm-sunset'].includes(saved)) {
        return saved;
      }
      return 'light';
    } catch {
      return 'light';
    }
  });

  const handleSelectThemePreset = useCallback((preset: ThemePreset) => {
    setThemePreset(preset);
    try { localStorage.setItem('camsearch.themePreset', preset); } catch {}
    if (preset === 'light' || preset === 'warm-sunset') {
      setThemeMode('light');
    } else {
      setThemeMode('dark');
    }
  }, []);

  const handleToggleThemeMode = useCallback((newMode: ThemeMode) => {
    setThemeMode(newMode);
    if (newMode === 'light') {
      setThemePreset('light');
      try { localStorage.setItem('camsearch.themePreset', 'light'); } catch {}
    } else if (newMode === 'dark') {
      setThemePreset(prev => (prev === 'seeq-navy' || prev === 'cyber-emerald' ? prev : 'dark'));
      try {
        localStorage.setItem('camsearch.themePreset', 'dark');
      } catch {}
    }
  }, []);

  useLayoutEffect(() => {
    const systemTheme = window.matchMedia('(prefers-color-scheme: dark)');
    const applyTheme = () => {
      let resolvedTheme: string = themePreset;
      if (themeMode === 'system') {
        resolvedTheme = systemTheme.matches ? 'dark' : 'light';
      } else if (themeMode === 'light' && (themePreset === 'dark' || themePreset === 'seeq-navy' || themePreset === 'cyber-emerald')) {
        resolvedTheme = 'light';
      } else if (themeMode === 'dark' && (themePreset === 'light' || themePreset === 'warm-sunset')) {
        resolvedTheme = 'dark';
      } else {
        resolvedTheme = themePreset;
      }
      document.documentElement.dataset.theme = resolvedTheme;
    };
    applyTheme();
    if (themeMode === 'system') systemTheme.addEventListener('change', applyTheme);
    try {
      localStorage.setItem('camsearch.themeMode', themeMode);
      localStorage.setItem('camsearch.themePreset', themePreset);
    } catch { /* Theme still works for this session. */ }
    return () => systemTheme.removeEventListener('change', applyTheme);
  }, [themeMode, themePreset]);
  useEffect(() => {
    if (workspaceSection !== null) return;
    document.title = isAdminAuthRoute
      ? (locale === 'vi' ? 'Đăng nhập quản trị · SEEQ' : 'Administrator sign in · SEEQ')
      : cleanPath === '/login'
        ? (locale === 'vi' ? 'Đăng nhập nhân viên · SEEQ' : 'Staff sign in · SEEQ')
        : cleanPath === '/'
          ? (locale === 'vi' ? 'SEEQ · Tìm kiếm video theo bằng chứng' : 'SEEQ · Video search by evidence')
          : 'SEEQ';
  }, [cleanPath, isAdminAuthRoute, locale, workspaceSection]);

  useEffect(() => {
    if (session === null && workspaceSection !== null) {
      const isAdminSection = ['dashboard', 'accounts', 'jobs', 'cameras', 'videos'].includes(workspaceSection);
      navigateTo(isAdminSection ? '/login/admin' : '/login');
    }
  }, [session, workspaceSection]);

  if (cleanPath === '/') return <LandingPage session={session} themeMode={themeMode} onThemeModeChange={handleToggleThemeMode} />;
  if (publicAuthRoute) return <AuthPage role={isAdminAuthRoute ? 'admin' : 'staff'} themeMode={themeMode} onThemeModeChange={handleToggleThemeMode} />;
  if (cleanPath === '/register') {
    return (
      <div className="route-not-found-container">
        <main className="route-not-found">
          <div className="route-not-found-icon">📝</div>
          <h1>{t('registrationClosedTitle')}</h1>
          <p>{t('registrationClosedDescription')}</p>
          <div className="route-not-found-actions">
            <a className="primary-button" href="/login">{locale === 'vi' ? 'Đăng nhập nhân viên' : 'Staff sign in'}</a>
            <a className="secondary-button" href="/login/admin">{locale === 'vi' ? 'Đăng nhập quản trị' : 'Admin sign in'}</a>
          </div>
        </main>
      </div>
    );
  }
  if (workspaceSection === null) {
    return (
      <div className="route-not-found-container">
        <main className="route-not-found">
          <div className="route-not-found-icon">🔍</div>
          <h1>{t('notFoundTitle')}</h1>
          <p>{t('notFoundDescription')}</p>
          <div className="route-not-found-actions">
            <button type="button" className="primary-button" onClick={() => navigateTo('/')}>{locale === 'vi' ? 'Về trang giới thiệu' : 'Back to overview'}</button>
            <button type="button" className="secondary-button" onClick={() => navigateTo('/app/live')}>{t('navLive')}</button>
          </div>
        </main>
      </div>
    );
  }
  if (session === undefined) {
    return (
      <div className="route-not-found-container">
        <main className="route-not-found is-loading" role="status">
          <div className="route-not-found-icon">
            <div className="pending-dot" style={{ width: '20px', height: '20px' }} />
          </div>
          <h1>SEEQ</h1>
          <p>{locale === 'vi' ? 'Đang kiểm tra phiên đăng nhập…' : 'Checking your session…'}</p>
        </main>
      </div>
    );
  }
  if (sessionFailure) {
    return (
      <div className="route-not-found-container">
        <main className="route-not-found" role="alert">
          <div className="route-not-found-icon" style={{ color: 'var(--danger)' }}>⚠️</div>
          <h1>{locale === 'vi' ? 'Không thể kết nối máy chủ' : 'Cannot reach the server'}</h1>
          <p>{sessionFailure}</p>
          <div className="route-not-found-actions">
            <button type="button" className="primary-button" onClick={() => window.location.reload()}>{t('retry')}</button>
            <a className="secondary-button" href="/login">{locale === 'vi' ? 'Trang đăng nhập' : 'Sign in'}</a>
          </div>
        </main>
      </div>
    );
  }
  if (session === null) {
    const isAdminTarget = ['dashboard', 'accounts', 'jobs', 'cameras', 'videos'].includes(workspaceSection);
    return (
      <div className="route-not-found-container">
        <main className="route-not-found">
          <div className="route-not-found-icon">🔒</div>
          <h1>{locale === 'vi' ? 'Cần đăng nhập' : 'Sign in required'}</h1>
          <p>{locale === 'vi' ? 'Bạn cần đăng nhập để truy cập khu vực làm việc này.' : 'You must sign in to access this workspace.'}</p>
          <div className="route-not-found-actions">
            <a className="primary-button" href={isAdminTarget ? '/login/admin' : '/login'}>
              {isAdminTarget ? (locale === 'vi' ? 'Đăng nhập Quản trị viên' : 'Admin sign in') : (locale === 'vi' ? 'Đăng nhập nhân viên' : 'Staff sign in')}
            </a>
            <a className="secondary-button" href={isAdminTarget ? '/login' : '/login/admin'}>
              {isAdminTarget ? (locale === 'vi' ? 'Đăng nhập nhân viên' : 'Staff sign in') : (locale === 'vi' ? 'Đăng nhập Quản trị viên' : 'Admin sign in')}
            </a>
          </div>
        </main>
      </div>
    );
  }
  if (session.user.role === 'staff' && !['live', 'requests', 'settings'].includes(workspaceSection)) {
    return (
      <div className="route-not-found-container">
        <main className="route-not-found">
          <div className="route-not-found-icon" style={{ color: 'var(--warn)' }}>⚠️</div>
          <h1>{locale === 'vi' ? 'Yêu cầu quyền Quản trị viên' : 'Administrator access required'}</h1>
          <p>
            {locale === 'vi'
              ? `Trang này chỉ dành cho tài khoản Quản trị viên (Admin). Bạn hiện đang đăng nhập với tài khoản Nhân viên: ${session.user.name} (${session.user.email}).`
              : `This page is restricted to administrators. You are currently signed in as staff: ${session.user.name} (${session.user.email}).`}
          </p>
          <div className="route-not-found-actions">
            <button type="button" className="primary-button" onClick={() => navigateTo('/app/live')}>
              {locale === 'vi' ? 'Về màn hình Tìm kiếm' : 'Go to Search (Live)'}
            </button>
            <button
              type="button"
              className="secondary-button"
              onClick={() => {
                void signOut().then(() => {
                  window.location.replace('/login/admin');
                });
              }}
            >
              {locale === 'vi' ? 'Đổi tài khoản Quản trị viên' : 'Sign in as Admin'}
            </button>
          </div>
        </main>
      </div>
    );
  }
  return (
    <WorkspaceApp
      key={session.user.id}
      session={session}
      themeMode={themeMode}
      onThemeModeChange={handleToggleThemeMode}
      themePreset={themePreset}
      onSelectThemePreset={handleSelectThemePreset}
    />
  );
}

function WorkspaceApp({
  session,
  themeMode,
  onThemeModeChange,
  themePreset,
  onSelectThemePreset,
}: {
  session: Session;
  themeMode: ThemeMode;
  onThemeModeChange: (mode: ThemeMode) => void;
  themePreset: ThemePreset;
  onSelectThemePreset: (preset: ThemePreset) => void;
}) {
  const { locale, t } = useI18n();
  const pathname = usePathname();
  const section = sectionFromPath(pathname);
  const [catalog, setCatalog] = useState<WorkspaceCatalog | null>(null);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [uploadQueue, setUploadQueue] = useState<UploadQueueItem[]>([]);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  const catalogVersion = useRef(-1);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const focusCamera = cameraIdFromPath(pathname);
  const [logoutError, setLogoutError] = useState('');
  const [profileMenuOpen, setProfileMenuOpen] = useState(false);
  const [profileMenuPosition, setProfileMenuPosition] = useState({ left: 8, top: 8 });
  const profileMenuButtonRef = useRef<HTMLButtonElement>(null);
  const profileMenuRef = useRef<HTMLDivElement>(null);
  const workspaceMainRef = useRef<HTMLDivElement>(null);

  // Search Conversations State with Per-User LocalStorage Persistence & Realtime Cross-Tab Sync
  const userStorageKey = `camsearch.conversations.${session.user.id}`;
  const lastSavedRef = useRef<string>('');

  const loadUserConversations = useCallback((): SearchConversation[] => {
    try {
      // Purge legacy unpartitioned shared keys so admin searches never leak to staff
      localStorage.removeItem('camsearch.conversations');
      localStorage.removeItem('camsearch.conversations.undefined');
    } catch {}
    try {
      const saved = localStorage.getItem(userStorageKey);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (Array.isArray(parsed)) {
          return parsed
            .filter((c: any) => c && !String(c.id).startsWith('seed-') && (!c.userId || c.userId === session.user.id))
            .slice(0, 25)
            .map((c: any) => ({
              ...c,
              title: summarizeConversationTitle(c.title || 'Cuộc tìm kiếm'),
            }));
        }
      }
    } catch {}
    return [];
  }, [userStorageKey, session.user.id]);

  const [conversations, setConversations] = useState<SearchConversation[]>(() => {
    const loaded = loadUserConversations();
    try {
      lastSavedRef.current = JSON.stringify(loaded);
    } catch {}
    return loaded;
  });

  // Sync state if session/user changes
  useEffect(() => {
    const loaded = loadUserConversations();
    lastSavedRef.current = JSON.stringify(loaded);
    setConversations(loaded);
  }, [loadUserConversations]);

  // Persist conversations to user-scoped key (only write when actual changes occur)
  useEffect(() => {
    try {
      const serialized = JSON.stringify(conversations);
      if (serialized !== lastSavedRef.current) {
        lastSavedRef.current = serialized;
        localStorage.setItem(userStorageKey, serialized);
      }
    } catch {}
  }, [conversations, userStorageKey]);

  // Cross-tab real-time sync for the same user
  useEffect(() => {
    const handleStorage = (e: StorageEvent) => {
      if (e.key === userStorageKey && e.newValue) {
        try {
          if (e.newValue === lastSavedRef.current) return;
          const parsed = JSON.parse(e.newValue);
          if (Array.isArray(parsed)) {
            const filtered = parsed.filter((c: any) => c && !String(c.id).startsWith('seed-') && (!c.userId || c.userId === session.user.id));
            lastSavedRef.current = JSON.stringify(filtered);
            setConversations(filtered);
          }
        } catch {
          const loaded = loadUserConversations();
          lastSavedRef.current = JSON.stringify(loaded);
          setConversations(loaded);
        }
      }
    };
    window.addEventListener('storage', handleStorage);
    return () => window.removeEventListener('storage', handleStorage);
  }, [userStorageKey, session.user.id, loadUserConversations]);

  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [cameraRailWidth, setCameraRailWidth] = useState<number>(() => {
    try {
      const saved = localStorage.getItem('camsearch.focusRailWidth');
      if (saved) {
        const parsed = parseInt(saved, 10);
        if (Number.isFinite(parsed) && parsed >= 180 && parsed <= 450) return parsed;
      }
    } catch {}
    return 240;
  });

  const handleCameraRailWidthChange = useCallback((newWidth: number) => {
    setCameraRailWidth(newWidth);
    try {
      localStorage.setItem('camsearch.focusRailWidth', String(newWidth));
    } catch {}
  }, []);

  const [selectedCameraId, setSelectedCameraId] = useState<string>('');
  const [timeFilter, setTimeFilter] = useState('all');
  const [customTimeRange, setCustomTimeRange] = useState<TimeRange>({ start_ms: 0, end_ms: 3_600_000 });
  const [voiceLanguage, setVoiceLanguage] = useState<'vi' | 'en'>(locale);
  const [searchBusy, setSearchBusy] = useState(false);
  const [searchSeconds, setSearchSeconds] = useState(0);

  // Auto-pick camera when viewing camera detail and reset when exiting back to all cameras
  const prevFocusCamRef = useRef<string | null>(null);
  useEffect(() => {
    if (focusCamera) {
      setSelectedCameraId(focusCamera);
    } else if (prevFocusCamRef.current && !focusCamera) {
      setSelectedCameraId('');
    }
    prevFocusCamRef.current = focusCamera;
  }, [focusCamera]);

  useEffect(() => {
    const handleSelectCam = (e: Event) => {
      const detail = (e as CustomEvent<{ cameraId: string }>).detail;
      if (detail?.cameraId) setSelectedCameraId(detail.cameraId);
    };
    window.addEventListener(SELECT_CAMERA_EVENT, handleSelectCam);
    return () => window.removeEventListener(SELECT_CAMERA_EVENT, handleSelectCam);
  }, []);

  useEffect(() => {
    if (!searchBusy) {
      setSearchSeconds(0);
      return;
    }
    setSearchSeconds(0);
    const interval = window.setInterval(() => {
      setSearchSeconds(s => s + 1);
    }, 1000);
    return () => window.clearInterval(interval);
  }, [searchBusy]);

  const handleNewSearch = () => {
    setActiveConversationId(null);
    setSelectedCameraId('');
    setTimeFilter('all');
    if (section !== 'live') {
      navigateTo('/app/live');
    }
  };

  const handleSearchSubmit = async (queryText: string) => {
    const trimmed = queryText.trim();
    if (!trimmed || searchBusy || (timeFilter === 'custom' && customTimeRange.start_ms >= customTimeRange.end_ms)) return;

    const cameraScope = selectedCameraId ? [selectedCameraId] : null;
    const timeRange = timeFilter === 'custom' ? customTimeRange : null;

    const scopeLabel = selectedCameraId
      ? (catalog?.cameras.find(c => c.camera_id === selectedCameraId)?.name || selectedCameraId)
      : 'Tất cả camera';

    const existingConv = activeConversationId ? conversations.find(c => c.id === activeConversationId) : null;
    const isContinuing = Boolean(existingConv);
    const convId = isContinuing ? existingConv!.id : Date.now().toString();
    const turnId = isContinuing
      ? (existingConv!.turns.length > 0 ? Math.max(...existingConv!.turns.map(t => t.id)) + 1 : 1)
      : 1;

    const newTurn: SearchTurn = {
      id: turnId,
      question: trimmed,
      scopeLabel,
      progress: 'searching',
    };

    if (isContinuing) {
      setConversations(prev => prev.map(c => {
        if (c.id !== convId) return c;
        return {
          ...c,
          turns: [...c.turns, newTurn],
        };
      }));
    } else {
      const newConv: SearchConversation = {
        id: convId,
        userId: session.user.id,
        title: summarizeConversationTitle(trimmed),
        createdAt: Date.now(),
        scopeLabel,
        cameraIds: cameraScope,
        timeRange,
        turns: [newTurn],
      };
      setConversations(prev => [newConv, ...prev].slice(0, 25));
      setActiveConversationId(convId);
    }

    setSearchBusy(true);

    if (section !== 'live') {
      navigateTo('/app/live');
    }

    const controller = new AbortController();
    const targetSessionId = existingConv?.backendSessionId || null;

    try {
      let result;
      try {
        result = await chatWithAgent(trimmed, controller.signal, cameraScope, timeRange, targetSessionId, true);
      } catch (agentErr: any) {
        if (targetSessionId && (agentErr?.status === 404 || String(agentErr?.message || '').includes('chat_session_not_found'))) {
          // If previous backend session expired or not found, start fresh backend session
          result = await chatWithAgent(trimmed, controller.signal, cameraScope, timeRange, null, true);
        } else {
          throw agentErr;
        }
      }

      setConversations(prev => prev.map(c => {
        if (c.id !== convId) return c;
        return {
          ...c,
          backendSessionId: c.backendSessionId || result.session_id,
          turns: c.turns.map(t => {
            if (t.id !== turnId) return t;
            return {
              ...t,
              progress: undefined,
              agentResponse: result.response,
              agentAnalysis: result.analysis,
              matches: result.matches || [],
            };
          }),
        };
      }));
    } catch (err) {
      const errMsg = err instanceof Error ? err.message : String(err);
      setConversations(prev => prev.map(c => {
        if (c.id !== convId) return c;
        return {
          ...c,
          turns: c.turns.map(t => {
            if (t.id !== turnId) return t;
            return {
              ...t,
              progress: undefined,
              error: errMsg,
            };
          }),
        };
      }));
    } finally {
      setSearchBusy(false);
    }
  };

  const acceptCatalog = useCallback((next: WorkspaceCatalog) => {
    if (next.version < catalogVersion.current) return;
    catalogVersion.current = next.version;
    setCatalog(previous => {
      if (!previous) return next;
      const assets = new Map(previous.assets.map(asset => [asset.asset_id, asset.processing_progress]));
      const uploads = new Map(previous.uploads?.map(upload => [upload.asset_id, upload.processing_progress]));
      return {
        ...next,
        assets: next.assets.map(asset => {
          const measured = assets.get(asset.asset_id);
          return measured && measured.revision > (asset.processing_progress?.revision ?? 0)
            ? { ...asset, processing_progress: measured } : asset;
        }),
        uploads: next.uploads?.map(upload => {
          const measured = uploads.get(upload.asset_id);
          return measured && measured.revision > upload.processing_progress.revision
            ? { ...upload, processing_progress: measured } : upload;
        }),
      };
    });
    setError('');
  }, []);

  const retryCatalog = useCallback(() => { setError(''); setAttempt(value => value + 1); }, []);

  useEffect(() => {
    const controller = new AbortController();
    getWorkspaceCatalog(controller.signal).then(acceptCatalog).catch(problem => {
      if (!controller.signal.aborted) setError(problem instanceof Error ? problem.message : 'Danh mục không tải được');
    });
    return () => controller.abort();
  }, [attempt, acceptCatalog]);

  const refreshCatalog = useCallback(() => setAttempt(value => value + 1), []);
  const openVideoImport = useCallback(() => {
    if (session.user.role !== 'admin') return;
    if ((pathname.replace(/\/+$/, '') || '/') !== '/app/videos') navigateTo('/app/videos');
    setUploadOpen(true);
  }, [pathname, session.user.role]);

  const closeVideoImport = useCallback(() => {
    setUploadOpen(false);
    if ((pathname.replace(/\/+$/, '') || '/') === '/app/import') navigateTo('/app/videos');
  }, [pathname]);

  useEffect(() => {
    if ((pathname.replace(/\/+$/, '') || '/') === '/app/import') setUploadOpen(true);
  }, [pathname]);

  const hasProcessingAssets = Boolean(
    catalog?.assets.some(asset => asset.processing_status === 'pending' || asset.processing_status === 'processing'
      || asset.privacy_status === 'pending' || asset.privacy_status === 'processing')
    || catalog?.uploads?.some(upload => upload.processing_progress.stages.some(stage => stage.status === 'running'))
    || uploadQueue.some(item => item.state === 'uploading' || item.state === 'preparing'),
  );

  const visibleGroups = session.user.role === 'admin' ? groups : [
    { title: 'navMonitoring' as MessageKey, items: [{ id: 'live' as WorkspaceSection, label: 'navLive' as MessageKey }] },
    { title: 'navOther' as MessageKey, items: [{ id: 'requests' as WorkspaceSection, label: 'navMyRequests' as MessageKey }] },
  ];

  useEffect(() => {
    if (!hasProcessingAssets) return;
    let request: AbortController | null = null;
    const refreshInFlight = () => {
      if (request) return;
      request = new AbortController();
      const current = request;
      getWorkspaceCatalog(current.signal)
        .then(acceptCatalog)
        .catch(() => {})
        .finally(() => { if (request === current) request = null; });
    };
    refreshInFlight();
    const timer = window.setInterval(refreshInFlight, 2500);
    return () => {
      window.clearInterval(timer);
      request?.abort();
    };
  }, [hasProcessingAssets, acceptCatalog]);

  useEffect(() => {
    const current = groups.flatMap(group => group.items).find(item => item.id === section);
    document.title = `${current ? t(current.label) : t('notFoundTitle')} · SEEQ`;
  }, [section, locale, t]);

  const toggleProfileMenu = () => {
    if (profileMenuOpen) {
      setProfileMenuOpen(false);
      return;
    }
    const bounds = profileMenuButtonRef.current?.getBoundingClientRect();
    if (!bounds) return;
    const menuWidth = Math.min(240, window.innerWidth - 16);
    const left = Math.max(8, Math.min(bounds.left, window.innerWidth - menuWidth - 8));
    const top = window.matchMedia('(max-width: 700px)').matches
      ? Math.min(bounds.bottom + 8, window.innerHeight - 112)
      : Math.max(8, bounds.top - 112);
    setProfileMenuPosition({ left, top });
    setProfileMenuOpen(true);
  };

  useEffect(() => {
    if (!profileMenuOpen) return;
    const closeOutside = (event: PointerEvent) => {
      const target = event.target as Node;
      if (!profileMenuRef.current?.contains(target) && !profileMenuButtonRef.current?.contains(target)) {
        setProfileMenuOpen(false);
      }
    };
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      setProfileMenuOpen(false);
      profileMenuButtonRef.current?.focus();
    };
    const closeOnResize = () => setProfileMenuOpen(false);
    document.addEventListener('pointerdown', closeOutside);
    document.addEventListener('keydown', closeOnEscape);
    window.addEventListener('resize', closeOnResize);
    return () => {
      document.removeEventListener('pointerdown', closeOutside);
      document.removeEventListener('keydown', closeOnEscape);
      window.removeEventListener('resize', closeOnResize);
    };
  }, [profileMenuOpen]);

  const navigateToSettings = () => {
    setProfileMenuOpen(false);
    navigateTo(pathForSection('settings'));
  };

  const openCamera = (id: string) => {
    setSelectedCameraId(id);
    navigateTo(pathForCamera(id), { cameraReturnPath: pathname });
  };
  const closeCamera = () => {
    setSelectedCameraId('');
    if (window.history.state?.cameraReturnPath === '/app/live' || window.history.state?.cameraReturnPath === '/app') window.history.back();
    else navigateTo('/app/live');
  };

  const handleSignOut = () => {
    setProfileMenuOpen(false);
    void signOut().then(() => window.location.replace(session.user.role === 'admin' ? '/login/admin' : '/login'))
      .catch(problem => setLogoutError(problem instanceof Error ? problem.message : String(problem)));
  };

  if (section === null) return <main className="route-not-found"><h1>{t('notFoundTitle')}</h1><p>{t('notFoundDescription')}</p><button type="button" className="primary-button" onClick={() => navigateTo('/app')}>{t('backToWorkspace')}</button></main>;

  const activeConv = conversations.find(c => c.id === activeConversationId);

  return <div className={`workspace-app ${sidebarCollapsed ? 'sidebar-collapsed' : ''}`}>
    <header className="workspace-topbar">
      <a
        className="workspace-brand"
        href="/"
        onClick={event => {
          event.preventDefault();
          navigateTo('/');
        }}
        aria-label="SEEQ"
        title={locale === 'vi' ? 'Về trang chủ SEEQ' : 'SEEQ homepage'}
      >
        <BrandWordmark className="workspace-wordmark" />
      </a>
      <ThemeToggle value={themeMode} onChange={onThemeModeChange} />
    </header>

    <aside className="workspace-sidebar" aria-label={t('menuLabel')}>
      {visibleGroups.map((group, groupIndex) => <div className="workspace-nav-group" key={`${group.title}-${groupIndex}`}>
        <div className="workspace-nav-heading">
          <div className="workspace-nav-label">{t(group.title)}</div>
          {group.title === 'navMonitoring' && <button className="workspace-sidebar-toggle workspace-icon-button" aria-label={t('menuToggle')} title={t('menuTitle')} onClick={() => setSidebarCollapsed(value => !value)}>
            <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="4" y="5" width="16" height="14" rx="1" /><path d="M9 5v14" /></svg>
          </button>}
        </div>
        {group.items.map(item => <button
          key={item.id}
          className={`workspace-nav-item ${section === item.id && !activeConversationId ? 'active' : ''}`}
          onClick={() => {
            if (item.id === 'live') setActiveConversationId(null);
            navigateTo(pathForSection(item.id));
          }}
          title={t(item.label)}
          aria-current={section === item.id && !activeConversationId ? 'page' : undefined}
        >
          <span className="workspace-nav-icon"><SectionIcon section={item.id} /></span>
          <span className="workspace-nav-text">{t(item.label)}</span>
        </button>)}
      </div>)}

      {/* Recent Search History Section */}
      <div className="workspace-nav-group workspace-history-group">
        <div className="workspace-nav-heading">
          <div className="workspace-nav-label">{t('recentSearches')}</div>
          <button
            type="button"
            className="workspace-history-new-btn"
            onClick={handleNewSearch}
            title={t('newSearch')}
            aria-label={t('newSearch')}
          >
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <line x1="12" y1="5" x2="12" y2="19" />
              <line x1="5" y1="12" x2="19" y2="12" />
            </svg>
          </button>
        </div>
        <div className="workspace-history-list">
          {conversations.length === 0 ? (
            <div className="workspace-history-empty">{t('noRecentSearches')}</div>
          ) : (
            conversations.map(conv => (
              <button
                key={conv.id}
                type="button"
                className={`workspace-nav-item workspace-history-item ${activeConversationId === conv.id ? 'active' : ''}`}
                onClick={() => {
                  setActiveConversationId(conv.id);
                  if (section !== 'live') navigateTo('/app/live');
                }}
                title={conv.title}
              >
                <span className="workspace-history-bullet" aria-hidden="true">○</span>
                <span className="workspace-history-text">{conv.title}</span>
                {conv.turns.length > 1 && (
                  <span className="workspace-history-count" title={`${conv.turns.length} câu hỏi`}>
                    {conv.turns.length}
                  </span>
                )}
              </button>
            ))
          )}
        </div>
      </div>

      <div className="workspace-user-menu">
        <button
          ref={profileMenuButtonRef}
          type="button"
          className="workspace-user-trigger"
          aria-label={`${t('accountMenuLabel')}: ${session.user.name}`}
          aria-controls="workspace-account-menu"
          aria-expanded={profileMenuOpen}
          onClick={toggleProfileMenu}
        >
          <span className="workspace-user-avatar" aria-hidden="true">{session.user.name.trim().slice(0, 2).toLocaleUpperCase(locale)}</span>
          <span className="workspace-user-info"><strong>{session.user.name}</strong><small>{session.user.role === 'admin' ? t('accountRoleAdmin') : t('accountRoleStaff')}</small></span>
          <svg className="workspace-user-chevron" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d={profileMenuOpen ? 'm6 15 6-6 6 6' : 'm6 9 6 6 6-6'} /></svg>
        </button>
        {profileMenuOpen && createPortal(
          <div id="workspace-account-menu" ref={profileMenuRef} className="workspace-account-menu" style={profileMenuPosition} role="group" aria-label={t('accountMenuLabel')}>
            <button type="button" className="workspace-account-menu-item" onClick={navigateToSettings}>
              <SectionIcon section="settings" /><span>{t('navSettings')}</span>
            </button>
            <button type="button" className="workspace-account-menu-item is-danger" onClick={handleSignOut}>
              <svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M10 4H5v16h5M14 8l4 4-4 4m4-4H9" /></svg><span>{t('signOut')}</span>
            </button>
          </div>,
          document.body,
        )}
      </div>
    </aside>

    <div className="workspace-main workspace-main-column" id="workspace" ref={workspaceMainRef}>
      {logoutError && <div className="catalog-refresh-error" role="alert">{logoutError}<button type="button" onClick={() => setLogoutError('')}>×</button></div>}
      {(() => {
        const isFullBleed = section === 'live' && (Boolean(focusCamera) || Boolean(activeConversationId));
        const searchDockElement = catalog && section === 'live' ? (
          <SearchDock
            catalog={catalog}
            selectedCameraId={selectedCameraId}
            onSelectCamera={setSelectedCameraId}
            timeFilter={timeFilter}
            onTimeFilterChange={setTimeFilter}
            customTimeRange={customTimeRange}
            onCustomTimeChange={(edge, timeMs) => setCustomTimeRange(previous => ({
              ...previous,
              [edge === 'start' ? 'start_ms' : 'end_ms']: timeMs,
            }))}
            voiceLanguage={voiceLanguage}
            onVoiceLanguageChange={setVoiceLanguage}
            busy={searchBusy}
            onSubmitQuery={handleSearchSubmit}
            placeholder={activeConversationId ? "Hỏi tiếp trong cuộc tìm kiếm này (giữ ngữ cảnh)... Nhấn Enter để gửi" : undefined}
          />
        ) : null;

        return (
          <div className="workspace-stage-column">
            <div className={`workspace-stage ${isFullBleed ? 'is-full-bleed' : ''}`}>
              {catalog && error && <div className="catalog-refresh-error" role="alert">{t('catalogRefreshError')} {error}<button onClick={retryCatalog}>{t('retry')}</button></div>}
              {section === 'dashboard'
                ? <AdminDashboard catalog={catalog} />
                : section === 'requests'
                  ? <RequestCenter role={session.user.role} catalog={catalog} />
                  : section === 'accounts'
                    ? <AccountManagement />
                    : section === 'live' && activeConversationId && activeConv
                      ? <SearchConversationView
                          conversation={activeConv}
                          catalog={catalog!}
                          searchSeconds={searchSeconds}
                          onBackToWall={() => {
                            setActiveConversationId(null);
                            setSelectedCameraId('');
                          }}
                          onNewSearch={() => {
                            handleNewSearch();
                          }}
                          searchDock={searchDockElement}
                        />
                      : <WorkspaceViews
                          section={section}
                          canManage={session.user.role === 'admin'}
                          catalog={catalog}
                          catalogError={error}
                          onRetry={retryCatalog}
                          onRefresh={refreshCatalog}
                          onCatalog={acceptCatalog}
                          focusCamera={focusCamera}
                          onFocus={openCamera}
                          onCloseFocus={closeCamera}
                          themeMode={themeMode}
                          onThemeModeChange={onThemeModeChange}
                          themePreset={themePreset}
                          onSelectThemePreset={onSelectThemePreset}
                          uploadQueue={uploadQueue}
                          onOpenImport={openVideoImport}
                          selectedCameraId={selectedCameraId}
                          onSelectCamera={setSelectedCameraId}
                          railWidth={cameraRailWidth}
                          onRailWidthChange={handleCameraRailWidthChange}
                          searchDock={searchDockElement}
                        />}
            </div>
          </div>
        );
      })()}
    </div>

    {catalog && session.user.role === 'admin' && <VideoImport open={uploadOpen} onClose={closeVideoImport} onQueueChange={setUploadQueue} onCatalog={acceptCatalog} onRefresh={refreshCatalog} catalog={catalog} catalogVersion={catalog.version} />}
  </div>;
}
