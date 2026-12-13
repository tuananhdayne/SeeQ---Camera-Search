import { useEffect, useRef, useState, type ReactNode } from 'react';
import { deleteWorkspaceAsset, resumeWorkspaceAsset, type WorkspaceAsset, type WorkspaceCamera, type WorkspaceCatalog } from './api';
import CameraPlaylistPlayer from './CameraPlaylistPlayer';
import CameraPreview from './CameraPreview';
import CameraManager from './CameraManager';
import { formatDuration, formatFileSize, type UploadQueueItem } from './VideoImport';
import { useI18n, type MessageKey } from './locale';
import { navigateTo, type WorkspaceSection } from './navigation';
import ThemeSelector, { ThemePresetSelector, type ThemeMode, type ThemePreset } from './ThemeSelector';
import ConfirmDialog from './ConfirmDialog';
import ProcessingJobs from './ProcessingJobs';
import AccessRequestModal from './AccessRequestModal';

type Props = {
  section: Exclude<WorkspaceSection, 'accounts' | 'requests' | 'dashboard'>;
  canManage: boolean;
  catalog: WorkspaceCatalog | null;
  catalogError: string;
  onRetry: () => void;
  onRefresh: () => void;
  onCatalog: (catalog: WorkspaceCatalog) => void;
  focusCamera: string | null;
  onFocus: (id: string) => void;
  onCloseFocus: () => void;
  themeMode: ThemeMode;
  onThemeModeChange: (mode: ThemeMode) => void;
  themePreset?: ThemePreset;
  onSelectThemePreset?: (preset: ThemePreset) => void;
  uploadQueue: UploadQueueItem[];
  onOpenImport: () => void;
  selectedCameraId?: string;
  onSelectCamera?: (id: string) => void;
  railWidth?: number;
  onRailWidthChange?: (width: number) => void;
  searchDock?: ReactNode;
};

const sectionTitle: Record<Exclude<WorkspaceSection, 'accounts' | 'requests' | 'dashboard'>, MessageKey> = {
  live: 'navLive',
  cameras: 'navCameras',
  videos: 'navVideos',
  jobs: 'navJobs',
  settings: 'navSettings',
};

function AssetMedia({ asset, isDeleting }: { asset: WorkspaceAsset; isDeleting?: boolean }) {
  const { t } = useI18n();
  if (asset.media_available && asset.media_url && !isDeleting) {
    return <video controls preload="metadata" src={asset.media_url} aria-label={t('videoLabel', { title: asset.title })} />;
  }
  return <div className="asset-media-state" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round"><rect x="3" y="5" width="13" height="14" rx="2"/><path d="m16 10 5-3v10l-5-3z"/></svg></div>;
}

function AssetStatusBadges({ asset, showProcessing = true }: { asset: WorkspaceAsset; showProcessing?: boolean }) {
  const { t } = useI18n();
  const processingKey: MessageKey = asset.processing_status === 'pending' ? 'assetQueued'
    : asset.processing_status === 'processing' ? 'assetProcessing'
      : asset.processing_status === 'failed' ? 'assetFailed' : 'indexedCount';
  const processingClass = asset.processing_status === 'failed' ? 'is-unavailable'
    : asset.processing_status === 'indexed_mock' ? 'is-ready' : 'is-pending';
  const privacyKey: MessageKey = asset.privacy_status === 'pending' ? 'privacyQueued'
    : asset.privacy_status === 'processing' ? 'privacyProcessing'
      : asset.privacy_status === 'failed' ? 'privacyFailed' : 'privacyReady';
  const privacyClass = asset.privacy_status === 'failed' ? 'is-unavailable'
    : asset.privacy_status === 'ready' ? 'is-ready' : 'is-pending';

  const isPreviewOnly = asset.media_available && asset.privacy_ready === false && asset.privacy_status === 'processing';
  const playLabel = isPreviewOnly ? 'Bản xem trước (Đang làm mờ)' : (asset.media_available ? t('readyToPlay') : t('mediaUnavailable'));
  const playClass = isPreviewOnly ? 'is-pending' : (asset.media_available ? 'is-ready' : 'is-unavailable');

  return <div className="asset-statuses">
    <span className={`asset-status ${playClass}`}>{playLabel}</span>
    {showProcessing && <span className={`asset-status ${processingClass}`}>{t(processingKey)}</span>}
    {showProcessing && asset.privacy_status && <span className={`asset-status ${privacyClass}`}>{t(privacyKey)}</span>}
  </div>;
}

function AssetProgressTracker({ onOpenDetails }: { asset: WorkspaceAsset; onOpenDetails: () => void }) {
  const { locale } = useI18n();
  const vi = locale === 'vi';
  return (
    <div className="asset-progress-box" role="status">
      <span className="asset-progress-title">
        <span style={{ display: 'inline-block', animation: 'pulseIcon 1s infinite alternate' }}>⟳</span>
        {vi ? 'Đang xử lý' : 'Processing'}
      </span>
      <button type="button" className="asset-progress-details-btn" onClick={onOpenDetails}>
        {vi ? 'Xem chi tiết' : 'View details'} →
      </button>
    </div>
  );
}

function ProcessingFailure({ assetId, canManage, onCatalog, onRefresh }: {
  assetId: string; canManage: boolean; onCatalog: (catalog: WorkspaceCatalog) => void; onRefresh: () => void;
}) {
  const { t } = useI18n();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const resume = async () => {
    setBusy(true);
    setError('');
    try {
      onCatalog(await resumeWorkspaceAsset(assetId, 'main'));
      onRefresh();
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : String(problem));
    } finally {
      setBusy(false);
    }
  };
  return <div className="asset-processing-failure">
    <p className="asset-processing-error" role="alert">{t('assetProcessingError')}</p>
    {error && <p className="asset-processing-error" role="alert">{error}</p>}
    {canManage && <button type="button" className="primary-button" onClick={() => void resume()} disabled={busy}>{busy ? t('uploadPreparing') : t('retry')}</button>}
    <button type="button" className="secondary-button" onClick={onRefresh}>{t('refreshStatus')}</button>
  </div>;
}

export default function WorkspaceViews({
  section, canManage, catalog, catalogError, onRetry, onRefresh, onCatalog,
  focusCamera, onFocus, onCloseFocus, themeMode, onThemeModeChange,
  themePreset, onSelectThemePreset,
  uploadQueue, onOpenImport,
  selectedCameraId, onSelectCamera, railWidth = 240, onRailWidthChange, searchDock,
}: Props) {
  const { t, locale, setLocale } = useI18n();
  const [deletingAssetId, setDeletingAssetId] = useState<string | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<WorkspaceAsset | null>(null);
  const [deleteError, setDeleteError] = useState('');
  const [videoFilter, setVideoFilter] = useState('');
  const [focusRequestModalOpen, setFocusRequestModalOpen] = useState(false);

  // Responsive Zoom & Layout: Fits available screen area at 100%
  const gridWrapRef = useRef<HTMLDivElement>(null);
  const [zoom, setZoom] = useState(1);
  const [gridCols, setGridCols] = useState(2);
  const [tileWidth, setTileWidth] = useState<number | undefined>(undefined);

  const isDraggingRail = useRef(false);
  const dragStartX = useRef(0);
  const dragStartW = useRef(railWidth);
  const railListRef = useRef<HTMLDivElement>(null);

  // Auto-scroll active camera in rail into view
  useEffect(() => {
    if (!focusCamera) return;
    const activeEl = railListRef.current?.querySelector('.camera-rail-card.is-current');
    activeEl?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }, [focusCamera]);

  const handleResizerMouseDown = (e: React.MouseEvent) => {
    e.preventDefault();
    isDraggingRail.current = true;
    dragStartX.current = e.clientX;
    dragStartW.current = railWidth;
    document.body.style.cursor = 'col-resize';
    document.body.style.userSelect = 'none';

    const handleMouseMove = (moveEvent: MouseEvent) => {
      if (!isDraggingRail.current) return;
      const delta = dragStartX.current - moveEvent.clientX;
      const newWidth = Math.max(180, Math.min(450, dragStartW.current + delta));
      onRailWidthChange?.(newWidth);
    };

    const handleMouseUp = () => {
      isDraggingRail.current = false;
      document.body.style.cursor = '';
      document.body.style.userSelect = '';
      window.removeEventListener('mousemove', handleMouseMove);
      window.removeEventListener('mouseup', handleMouseUp);
    };

    window.addEventListener('mousemove', handleMouseMove);
    window.addEventListener('mouseup', handleMouseUp);
  };

  const handleRailWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    const el = railListRef.current;
    if (!el || !catalog || catalog.cameras.length <= 1) return;
    const isAtBottom = el.scrollHeight - el.scrollTop <= el.clientHeight + 4;
    const isAtTop = el.scrollTop <= 4;
    if (e.deltaY > 0 && isAtBottom) {
      e.preventDefault();
      el.scrollTo({ top: 0, behavior: 'smooth' });
    } else if (e.deltaY < 0 && isAtTop) {
      e.preventDefault();
      el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' });
    }
  };

  useEffect(() => {
    const el = gridWrapRef.current;
    if (!el || !catalog) return;
    const recompute = () => {
      const n = catalog.cameras.length;
      if (!n || !gridWrapRef.current) return;
      const target = gridWrapRef.current;
      const rect = target.getBoundingClientRect();
      const parentRect = target.parentElement?.getBoundingClientRect();

      const availWidth = rect.width > 100 ? rect.width : (parentRect?.width || window.innerWidth - 240);
      const availHeight = rect.height > 100 ? rect.height : (parentRect ? parentRect.height - 70 : window.innerHeight - 250);

      const W = Math.max(320, availWidth - 36);
      const H = Math.max(240, availHeight - 48);
      const gap = 16;

      let bestCols = 1;
      let maxArea = 0;
      let bestW = 320;

      for (let c = 1; c <= n; c++) {
        const r = Math.ceil(n / c);
        const colW = (W - (c - 1) * gap) / c;
        const rowH = (H - (r - 1) * gap) / r;
        if (colW <= 60 || rowH <= 40) continue;

        const fitW = Math.min(colW, rowH * (16 / 9));
        const fitH = fitW * (9 / 16);
        const area = fitW * fitH * n;

        if (area > maxArea) {
          maxArea = area;
          bestCols = c;
          bestW = fitW;
        }
      }

      const targetW = Math.max(160, Math.floor(bestW * zoom));
      let actualCols = bestCols;
      while (actualCols > 1 && (actualCols * targetW + (actualCols - 1) * gap) > W) {
        actualCols--;
      }
      const finalTileWidth = actualCols === 1 ? Math.min(W, targetW) : targetW;

      setGridCols(actualCols);
      setTileWidth(finalTileWidth);
    };

    recompute();
    const t1 = setTimeout(recompute, 60);
    const t2 = setTimeout(recompute, 200);
    const raf = requestAnimationFrame(recompute);

    const obs = new ResizeObserver(recompute);
    obs.observe(el);
    if (el.parentElement) obs.observe(el.parentElement);

    window.addEventListener('resize', recompute);

    return () => {
      clearTimeout(t1);
      clearTimeout(t2);
      cancelAnimationFrame(raf);
      obs.disconnect();
      window.removeEventListener('resize', recompute);
    };
  }, [catalog?.cameras.length, zoom]);

  useEffect(() => {
    const onWheel = (e: WheelEvent) => {
      if (!e.ctrlKey) return;
      e.preventDefault();
      setZoom(prev => {
        const factor = e.deltaY < 0 ? 1.12 : 0.89;
        return Math.min(3, Math.max(0.4, Number((prev * factor).toFixed(2))));
      });
    };
    window.addEventListener('wheel', onWheel, { passive: false });
    return () => window.removeEventListener('wheel', onWheel);
  }, []);

  // Auto-poll catalog when background jobs are processing
  useEffect(() => {
    const isAnyProcessing = catalog?.assets.some(
      a => a.processing_status === 'processing' || (a.privacy_status === 'processing' && !a.privacy_ready)
    );
    if (!isAnyProcessing) return;
    const interval = window.setInterval(() => {
      onRefresh();
    }, 3500);
    return () => window.clearInterval(interval);
  }, [catalog?.assets, onRefresh]);

  const handleDeleteAsset = async (asset: WorkspaceAsset) => {
    setDeletingAssetId(asset.asset_id);
    setDeleteError('');
    try {
      const next = await deleteWorkspaceAsset(asset.asset_id);
      onCatalog(next);
      setDeleteTarget(null);
      onRefresh();
    } catch (error) {
      setDeleteError(`${t('deleteVideoError')} ${error instanceof Error ? error.message : String(error)}`);
    } finally {
      setDeletingAssetId(null);
    }
  };

  if (!catalog) return <div className="workspace-placeholder" role="status">
    {catalogError
      ? <><strong>{t('catalogLoadError')}</strong><p>{catalogError}</p><button type="button" onClick={onRetry}>{t('retry')}</button></>
      : t('catalogLoading')}
  </div>;

  const selected = catalog.cameras.find(camera => camera.camera_id === focusCamera) ?? null;
  const catalogAssetIds = new Set(catalog.assets.map(asset => asset.asset_id));
  const libraryUploadQueue = uploadQueue.filter(item => !item.assetId || !catalogAssetIds.has(item.assetId));
  const visibleAssets = catalog.assets.filter(asset => asset.title.toLocaleLowerCase().includes(videoFilter.trim().toLocaleLowerCase()));
  const currentIndex = catalog.cameras.findIndex(camera => camera.camera_id === focusCamera);
  const goToPrevCam = () => {
    if (catalog.cameras.length <= 1) return;
    const prevIdx = (currentIndex - 1 + catalog.cameras.length) % catalog.cameras.length;
    const prevCam = catalog.cameras[prevIdx];
    onFocus(prevCam.camera_id);
    onSelectCamera?.(prevCam.camera_id);
  };

  const goToNextCam = () => {
    if (catalog.cameras.length <= 1) return;
    const nextIdx = (currentIndex + 1) % catalog.cameras.length;
    const nextCam = catalog.cameras[nextIdx];
    onFocus(nextCam.camera_id);
    onSelectCamera?.(nextCam.camera_id);
  };

  const player = selected
    ? <CameraPlaylistPlayer
        key={selected.camera_id}
        camera={selected}
        assets={catalog.assets}
        onClose={onCloseFocus}
        onRefresh={onRefresh}
        onPrevCamera={goToPrevCam}
        onNextCamera={goToNextCam}
      />
    : null;

  if (section === 'live') {
    if (selected) {
      return (
        <section className="workspace-view focus-workspace-view">
          <div className="focus-body-layout">
            <div className="focus-center-col">
              <div className="workspace-heading">
                <div className="live-heading-content">
                  <div className="live-heading-title" style={{ display: 'flex', alignItems: 'center', gap: '12px', width: '100%' }}>
                    <button
                      type="button"
                      className="primary-button focus-back-btn"
                      onClick={() => {
                        onSelectCamera?.('');
                        onCloseFocus();
                      }}
                      title="Quay lại tất cả camera (Esc)"
                    >
                      ← Tất cả camera
                    </button>
                    <h1>{selected.name}</h1>
                    <button
                      type="button"
                      className="secondary-button live-request-access-btn"
                      onClick={() => setFocusRequestModalOpen(true)}
                      title="Gửi yêu cầu xem video gốc không che mờ cho camera này"
                      style={{ marginLeft: 'auto', display: 'inline-flex', alignItems: 'center', gap: '6px' }}
                    >
                      🛡️ Yêu cầu truy cập nhạy cảm
                    </button>
                  </div>
                </div>
              </div>
              <div className="focus-main-area">
                {player}
              </div>
              {searchDock && (
                <div className="focus-dock-wrap">
                  {searchDock}
                </div>
              )}
            </div>
            <aside
              className="focus-camera-rail"
              style={{ width: `${railWidth}px` }}
              aria-label="Danh sách camera"
            >
              <div
                className="focus-rail-resizer"
                onMouseDown={handleResizerMouseDown}
                title="Kéo sang trái/phải để điều chỉnh độ rộng danh sách camera"
                role="separator"
                aria-orientation="vertical"
              />
              <div className="focus-camera-rail-header">
                <span className="focus-camera-rail-title">Camera ({catalog.cameras.length})</span>
                <div className="focus-camera-rail-nav">
                  <button
                    type="button"
                    className="focus-rail-nav-btn"
                    onClick={goToPrevCam}
                    title="Camera trước (← hoặc ↑) - Xoay vòng"
                    aria-label="Camera trước"
                  >
                    ▲
                  </button>
                  <button
                    type="button"
                    className="focus-rail-nav-btn"
                    onClick={goToNextCam}
                    title="Camera sau (→ hoặc ↓) - Xoay vòng"
                    aria-label="Camera sau"
                  >
                    ▼
                  </button>
                </div>
              </div>
              <div
                ref={railListRef}
                className="focus-camera-rail-list"
                onWheel={handleRailWheel}
              >
                {catalog.cameras.map(cam => {
                  const isCur = cam.camera_id === selected.camera_id;
                  return (
                    <div
                      key={cam.camera_id}
                      className={`camera-rail-card ${isCur ? 'is-current' : ''}`}
                      onClick={() => {
                        onFocus(cam.camera_id);
                        onSelectCamera?.(cam.camera_id);
                      }}
                      title={`${cam.name}${isCur ? ' (Đang xem)' : ' - Bấm để chuyển camera'}`}
                    >
                      <div className="camera-rail-thumb">
                        <CameraPreview
                          camera={cam}
                          assets={catalog.assets}
                          onRefresh={onRefresh}
                          onPlayingChange={() => {}}
                          onOpen={() => {
                            onFocus(cam.camera_id);
                            onSelectCamera?.(cam.camera_id);
                          }}
                          openLabel={cam.name}
                        />
                        {isCur && <span className="camera-rail-badge">Đang xem</span>}
                      </div>
                      <div className="camera-rail-info">
                        <span className="camera-rail-name">{cam.name}</span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </aside>
          </div>

          {focusRequestModalOpen && (
            <AccessRequestModal
              isOpen={focusRequestModalOpen}
              onClose={() => setFocusRequestModalOpen(false)}
              catalog={catalog}
              initialCameraId={selected.camera_id}
              initialAssetId={selected.playback_asset_id ?? selected.asset_ids[0]}
              cameraName={selected.name}
            />
          )}
        </section>
      );
    }

    return (
      <section className="workspace-view live-workspace-view">
        <div className="workspace-heading">
          <div className="live-heading-content">
            <div className="live-heading-title" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '10px' }}>
              <div style={{ display: 'flex', alignItems: 'baseline', gap: '8px' }}>
                <h1>{t(sectionTitle.live)}</h1>
              </div>
              <div className="live-zoom-widget" role="group" aria-label="Điều khiển thu phóng">
                <span className="live-zoom-label">Thu phóng</span>
                <span className="live-zoom-val">{Math.round(zoom * 100)}%</span>
                <span className="live-zoom-divider" />
                <button type="button" className="live-zoom-btn" onClick={() => setZoom(z => Math.max(0.4, z * 0.88))} title="Thu nhỏ">−</button>
                <button type="button" className="live-zoom-btn" onClick={() => setZoom(z => Math.min(3, z * 1.14))} title="Phóng to">＋</button>
                <span className="live-zoom-divider" />
                <button
                  type="button"
                  className="live-zoom-btn live-zoom-fit"
                  onClick={() => {
                    setZoom(1);
                    gridWrapRef.current?.scrollTo({ top: 0, behavior: 'smooth' });
                  }}
                  title="Vừa màn hình"
                >
                  Vừa màn hình
                </button>
              </div>
            </div>
          </div>
        </div>

        {catalog.cameras.length === 0 ? (
          <div className="workspace-empty-state">
            <span className="empty-state-icon" aria-hidden="true">◫</span>
            <h2>{t('liveNoCamerasTitle')}</h2>
            <p>{t(catalog.assets.length ? 'liveNoCamerasWithVideosDescription' : 'liveNoCamerasEmptyDescription')}</p>
            {canManage && (
              <div className="empty-state-actions">
                <button type="button" className="primary-button" onClick={() => catalog.assets.length ? navigateTo('/app/cameras') : navigateTo('/app/videos')}>
                  {t(catalog.assets.length ? 'liveCreateCamera' : 'liveImportVideos')}
                </button>
                <button type="button" className="secondary-button" onClick={() => catalog.assets.length ? navigateTo('/app/videos') : navigateTo('/app/cameras')}>
                  {t(catalog.assets.length ? 'liveImportVideos' : 'liveCreateCamera')}
                </button>
              </div>
            )}
          </div>
        ) : (
          <div ref={gridWrapRef} className="live-grid-container">
            <div
              className="live-responsive-grid"
              style={{
                display: 'grid',
                gap: '16px',
                justifyContent: 'center',
                gridTemplateColumns: tileWidth ? `repeat(${gridCols}, ${tileWidth}px)` : `repeat(${gridCols}, 1fr)`,
                margin: 'auto 0',
              }}
            >
              {catalog.cameras.map(camera => (
                <CameraTile
                  key={camera.camera_id}
                  camera={camera}
                  assets={catalog.assets}
                  isSelected={selectedCameraId === camera.camera_id}
                  onFocus={() => {
                    onFocus(camera.camera_id);
                    onSelectCamera?.(camera.camera_id);
                  }}
                  onRefresh={onRefresh}
                />
              ))}
            </div>
          </div>
        )}
        {searchDock && (
          <div className="live-grid-dock-wrap">
            {searchDock}
          </div>
        )}
      </section>
    );
  }

  if (section === 'cameras') return <CameraManager catalog={catalog} onChanged={onCatalog} onRefresh={onRefresh} onImport={() => navigateTo('/app/videos')} />;

  if (section === 'videos') return <section className="workspace-view">
    <div className="workspace-heading">
      <div><h1>{t(sectionTitle.videos)}</h1></div>
      <div className="video-library-actions">
        <span className="archive-pill">{t('videoCountBadge', { count: catalog.assets.length })}</span>
        <button type="button" className="primary-button" onClick={onOpenImport}>{t('videoImportAction')}</button>
      </div>
    </div>
    {libraryUploadQueue.length > 0 && <section className="upload-activity" aria-label={t('uploadLibraryQueueTitle')}>
      <div className="upload-activity-heading">
        <div><h2>{t('uploadLibraryQueueTitle')}</h2><p>{t('uploadLibraryQueueDescription')}</p></div>
        <span className="archive-pill">{t('uploadLibraryQueueCount', { count: libraryUploadQueue.length })}</span>
      </div>
      <ul className="upload-activity-list">{libraryUploadQueue.map(item => {
        const errorState = item.state === 'failed' || item.state === 'invalid' || item.state === 'cancelled';
        const status = item.state === 'queued' && item.message ? item.message
          : item.state === 'queued' ? t('uploadQueued')
          : item.state === 'uploading' ? t('uploadProgress', { percent: Math.round(item.loaded / Math.max(item.total, 1) * 100) })
            : item.state === 'preparing' ? t('uploadPreparing')
              : item.state === 'failed' ? t('uploadFailed')
                : item.state === 'invalid' ? t('uploadUnsupported')
                    : item.state === 'cancelled' ? t('uploadCancelled') : t('uploadSyncing');
        const statusClass = errorState ? 'is-unavailable' : item.state === 'done' ? 'is-ready' : 'is-pending';
        return <li className="upload-activity-item" key={item.id}>
          {item.thumbnail
            ? <img src={item.thumbnail} alt={t('videoThumbnailAlt', { title: item.fileName })} />
            : <span className="upload-activity-placeholder" aria-hidden="true">▣</span>}
          <div className="upload-activity-copy">
            <div className="upload-activity-title"><strong title={item.fileName}>{item.fileName}</strong><span className={`asset-status ${statusClass}`}>{status}</span></div>
            <small>{formatFileSize(item.fileSize)}{item.durationMs ? ` · ${t('videoDuration', { time: formatDuration(item.durationMs) })}` : ''}</small>
            {item.state === 'uploading' && <progress aria-label={t('uploadProgressFor', { title: item.fileName })} max={Math.max(item.total, 1)} value={item.loaded} />}
            {errorState && item.message && <small className="asset-processing-error" role="alert">{item.message}</small>}
          </div>
          <button type="button" className="secondary-button" onClick={onOpenImport}>{t('uploadViewQueue')}</button>
        </li>;
      })}</ul>
    </section>}
    {(catalog.assets.length > 3 || videoFilter) && <div className="video-library-toolbar">
      <label>
        <span>{t('videoSearchLabel')}</span>
        <input type="search" value={videoFilter} onChange={event => setVideoFilter(event.target.value)} placeholder={t('videoSearchPlaceholder')} />
      </label>
      {videoFilter.trim() && <span className="muted">{t('videoCountBadge', { count: visibleAssets.length })}</span>}
    </div>}
    {catalog.assets.length === 0 ? (libraryUploadQueue.length > 0 ? <div className="workspace-empty-state">
      <span className="empty-state-icon" aria-hidden="true">◷</span>
      <h2>{t('uploadLibraryWaitingTitle')}</h2>
      <p>{t('uploadLibraryWaitingDescription')}</p>
      <button type="button" className="secondary-button" onClick={onOpenImport}>{t('uploadViewQueue')}</button>
    </div> : <div className="workspace-empty-state">
      <span className="empty-state-icon" aria-hidden="true">▣</span>
      <h2>{t('emptyVideoLibraryTitle')}</h2>
      <p>{t('emptyVideoLibraryDescription')}</p>
    </div>) : visibleAssets.length === 0 ? <div className="workspace-empty-state" role="status">
      <h2>{t('videoNoMatches')}</h2>
      <button type="button" className="secondary-button" onClick={() => setVideoFilter('')}>{t('clearFilter')}</button>
    </div> : <div className="asset-library">{visibleAssets.map(asset => <article className="asset-library-card" key={asset.asset_id}>
      <AssetMedia asset={asset} isDeleting={deletingAssetId === asset.asset_id} />
      <div className="asset-library-heading">
        <h2 title={asset.title}>{asset.title}</h2>
        <AssetStatusBadges asset={asset} showProcessing={false} />
      </div>
      {asset.processing_status === 'processing' && (
        <AssetProgressTracker asset={asset} onOpenDetails={() => navigateTo('/app/jobs', { assetId: asset.asset_id })} />
      )}
      {asset.processing_status === 'failed' && <ProcessingFailure assetId={asset.asset_id} canManage={canManage} onCatalog={onCatalog} onRefresh={onRefresh} />}
      <small>{asset.width}×{asset.height} · {asset.duration_ms === null ? t('durationUnknown') : t('durationSeconds', { count: Math.round(asset.duration_ms / 1000) })}</small>
      <div className="asset-card-actions">
        <button type="button" className="camera-delete-btn" disabled={deletingAssetId === asset.asset_id} onClick={() => { setDeleteError(''); setDeleteTarget(asset); }} title={t('deleteVideo')}>
          {deletingAssetId === asset.asset_id ? t('deleting') : t('deleteVideo')}
        </button>
      </div>
      </article>)}</div>}
    {deleteTarget && <ConfirmDialog
      title={t('deleteVideo')}
      description={t('confirmDeleteVideo', { title: deleteTarget.title })}
      confirmLabel={t('deleteVideo')}
      cancelLabel={t('commonCancel')}
      busy={deletingAssetId === deleteTarget.asset_id}
      error={deleteError}
      onCancel={() => { if (deletingAssetId === null) { setDeleteTarget(null); setDeleteError(''); } }}
      onConfirm={() => handleDeleteAsset(deleteTarget)}
    />}
  </section>;

  if (section === 'jobs') return <ProcessingJobs catalog={catalog} uploadQueue={uploadQueue} canManage={canManage} onCatalog={onCatalog} onRefresh={onRefresh} />;

  return <section className="workspace-view">
    <div className="workspace-heading"><div><h1>{t(sectionTitle.settings)}</h1></div></div>
    <article className="workspace-info-card settings-card">
      <h2>{t('appearance')}</h2>
      <ThemeSelector value={themeMode} onChange={onThemeModeChange} />
      {onSelectThemePreset && (
        <ThemePresetSelector
          activePreset={themePreset || (themeMode === 'light' ? 'light' : 'dark')}
          onSelectPreset={onSelectThemePreset}
        />
      )}
      <div className="settings-language" role="group" aria-label={t('languageLabel')}>
        <span>{t('languageLabel')}</span>
        <div>
          <button type="button" className="secondary-button" aria-pressed={locale === 'vi'} onClick={() => setLocale('vi')}>{t('languageVi')}</button>
          <button type="button" className="secondary-button" aria-pressed={locale === 'en'} onClick={() => setLocale('en')}>{t('languageEn')}</button>
        </div>
      </div>
    </article>
  </section>;
}

function CameraTile({
  camera,
  assets,
  isSelected,
  onFocus,
  onRefresh,
}: {
  camera: WorkspaceCamera;
  assets: WorkspaceAsset[];
  isSelected?: boolean;
  onFocus: () => void;
  onRefresh: () => void;
}) {
  const { t } = useI18n();
  const playlist = camera.asset_ids.map(id => assets.find(asset => asset.asset_id === id)).filter((asset): asset is WorkspaceAsset => Boolean(asset));
  const available = playlist.some(asset => asset.media_available && Boolean(asset.media_url));
  const [playing, setPlaying] = useState(false);
  const status = playing ? t('cameraPlaying') : available ? t('cameraReady') : playlist.length ? t('mediaUnavailable') : t('noVideo');

  return (
    <article className={`camera-tile live-camera-tile ${isSelected ? 'is-selected' : ''}`}>
      <div className="camera-tile-preview" onClick={onFocus} style={{ cursor: 'pointer' }}>
        <CameraPreview
          camera={camera}
          assets={assets}
          onRefresh={onRefresh}
          onPlayingChange={setPlaying}
          onOpen={onFocus}
          openLabel={t('cameraOpen', { name: camera.name, status })}
        />
        <div className="camera-tile-hud">
          <span className="camera-tile-live-badge">● LIVE</span>
        </div>
        <button
          type="button"
          className="camera-tile-name"
          onClick={event => {
            event.stopPropagation();
            onFocus();
          }}
          title={`Xem và lọc theo ${camera.name}`}
        >
          {camera.name}
        </button>
      </div>
    </article>
  );
}
