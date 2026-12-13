import { useCallback, useEffect, useRef, useState, useId } from 'react';
import { createPortal } from 'react-dom';
import { useI18n } from './locale';
import type { WorkspaceAsset, WorkspaceCamera, WorkspaceCatalog } from './api';
import ConfirmDialog from './ConfirmDialog';
import { ClockTimePickerModal } from './ClockTimePickerModal';
import { cameraTimePattern, formatCameraTime, isValidCameraTime, readCameraPlayback, saveCameraProgress, shouldSyncCameraProgress } from './cameraPlaybackState';
import { saveWorkspaceCameraPlayback } from './api';
import {
  ApiError,
  createWorkspaceCamera,
  deleteWorkspaceCamera,
  renameWorkspaceCamera,
  saveWorkspacePlaylist,
} from './api';
import { selectSearchCamera } from './navigation';

type Props = {
  catalog: WorkspaceCatalog;
  onChanged: (catalog: WorkspaceCatalog) => void;
  onRefresh: () => void;
  onImport: () => void;
};

export default function CameraManager({ catalog, onChanged, onRefresh, onImport }: Props) {
  const { t } = useI18n();
  const [showCreateModal, setShowCreateModal] = useState(false);
  const [editingCamera, setEditingCamera] = useState<WorkspaceCamera | null>(null);
  const [deletingCamera, setDeletingCamera] = useState<WorkspaceCamera | null>(null);
  const [playingCameraId, setPlayingCameraId] = useState<string | null>(null);
  const [cameraFilter, setCameraFilter] = useState('');
  const [error, setError] = useState('');
  const [statusMessage, setStatusMessage] = useState('');
  const [busy, setBusy] = useState(false);
  const filteredCameras = catalog.cameras.filter(camera =>
    camera.name.toLocaleLowerCase().includes(cameraFilter.trim().toLocaleLowerCase())
  );
  const assetIds = new Set(catalog.assets.map(asset => asset.asset_id));
  const camerasWithVideos = catalog.cameras.filter(camera => camera.asset_ids.some(id => assetIds.has(id))).length;
  const playingCamera = catalog.cameras.find(camera => camera.camera_id === playingCameraId) ?? null;
  const playingAsset = playingCamera?.asset_ids
    .map(id => catalog.assets.find(asset => asset.asset_id === id))
    .find((asset): asset is WorkspaceAsset => Boolean(asset)) ?? null;

  const mutate = async (action: () => Promise<WorkspaceCatalog>) => {
    setBusy(true);
    setError('');
    try {
      const next = await action();
      onChanged(next);
      return true;
    } catch (e) {
      const message = e instanceof Error ? e.message : t('cameraSaveError');
      setError(message);
      setStatusMessage('');
      if (e instanceof ApiError && (e.status === 409 || e.status === 0)) onRefresh();
      return false;
    } finally {
      setBusy(false);
    }
  };

  const handleCreateCamera = async (name: string, selectedAssetId: string | null, startTime: string) => {
    if (!name.trim()) return;
    setStatusMessage(t('cameraCreating'));
    const created = await mutate(() => createWorkspaceCamera(
      name.trim(), catalog.version, selectedAssetId ? [selectedAssetId] : [], startTime
    ));
    if (created) {
      setShowCreateModal(false);
      setStatusMessage(t('cameraCreated'));
    }
  };

  const handleDeleteCamera = async (camera: WorkspaceCamera) => {
    setStatusMessage(t('cameraDeletingNamed', { name: camera.name }));
    const saved = await mutate(() => deleteWorkspaceCamera(camera.camera_id, catalog.version));
    if (saved) {
      setDeletingCamera(null);
      setStatusMessage(t('cameraDeletedNamed', { name: camera.name }));
    }
  };

  return (
    <section className="camera-manager">
      <div className="workspace-heading">
        <div>
          <h1>{t('navCameras')}</h1>
        </div>
        <div className="video-library-actions">
          <button type="button" className="primary-button camera-create-action" onClick={() => { setError(''); setStatusMessage(''); setShowCreateModal(true); }}>
            <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" aria-hidden="true"><path d="M10 4v12M4 10h12"/></svg>
            {t('liveCreateCamera')}
          </button>
          {catalog.assets.some(asset => asset.processing_status === 'failed') && <button type="button" className="secondary-button" onClick={onRefresh}>{t('refreshStatus')}</button>}
        </div>
      </div>

      <div className="camera-overview" role="group" aria-label={t('cameraOverviewLabel')}>
        <div className="camera-stat-card">
          <span className="camera-stat-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"><rect x="3" y="6" width="13" height="12" rx="2"/><path d="m16 10 5-3v10l-5-3"/></svg></span>
          <span className="camera-stat-label">{t('cameraSummaryTotal')}</span>
          <strong>{catalog.cameras.length}</strong>
        </div>
        <div className="camera-stat-card">
          <span className="camera-stat-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"><path d="M4 7.5 12 3l8 4.5v9L12 21l-8-4.5z"/><path d="m8.5 12 2.2 2.2 4.8-5"/></svg></span>
          <span className="camera-stat-label">{t('cameraSummaryWithVideos')}</span>
          <strong>{camerasWithVideos}</strong>
        </div>
        <div className="camera-stat-card">
          <span className="camera-stat-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"><rect x="4" y="5" width="14" height="14" rx="2"/><path d="M8 3v4m6-4v4m4 3h3v10H8v-1"/><path d="m10 11 4 2-4 2z"/></svg></span>
          <span className="camera-stat-label">{t('cameraSummaryLibraryVideos')}</span>
          <strong>{catalog.assets.length}</strong>
        </div>
      </div>

      {catalog.assets.length === 0 && catalog.cameras.length > 0 && <div className="workspace-data-notice" role="status">
        <div><strong>{t('cameraNoVideosTitle')}</strong><p>{t('cameraNoVideosDescription')}</p></div>
        <button type="button" className="secondary-button" onClick={onImport}>{t('liveImportVideos')}</button>
      </div>}

      {error && !showCreateModal && !editingCamera && !deletingCamera && (
        <p className="inline-error" role="alert">
          {error} <button type="button" className="inline-link" onClick={onRefresh}>{t('cameraReloadCatalog')}</button>
        </p>
      )}
      <p className="playlist-status" role="status" aria-live="polite">
        {statusMessage}
      </p>

      {catalog.cameras.length > 0 && <div className="camera-list-toolbar">
        <div className="camera-list-heading"><h2>{t('cameraListTitle')}</h2></div>
        {(catalog.cameras.length > 2 || cameraFilter) && <label>
          <span>{t('cameraFilterLabel')}</span>
          <input type="search" value={cameraFilter} onChange={event => setCameraFilter(event.target.value)} placeholder={t('cameraFilterPlaceholder')} />
        </label>}
      </div>}
      {filteredCameras.length > 0 ? <div className="camera-catalog-grid">
        {filteredCameras.map(camera => {
          const video = camera.asset_ids
            .map(id => catalog.assets.find(a => a.asset_id === id))
            .find((asset): asset is WorkspaceAsset => Boolean(asset)) ?? null;
          const isActive = Boolean(video?.media_available && video.media_url);

          return (
            <article className="catalog-card camera-admin-card" key={camera.camera_id}>
              <div className="camera-card-top-section">
                <span className="camera-card-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"><rect x="3" y="6" width="13" height="12" rx="2"/><path d="m16 10 5-3v10l-5-3"/></svg></span>
                <div className="camera-card-identity">
                  <h2
                    title={camera.name}
                    style={{ cursor: 'pointer' }}
                    onClick={() => selectSearchCamera(camera.camera_id)}
                  >
                    {camera.name}
                  </h2>
                  <span className={`camera-state ${isActive ? 'is-active' : ''}`}>{t(isActive ? 'cameraActive' : 'cameraInactive')}</span>
                </div>
              </div>

              <div className="camera-manager-video">
                {video?.media_available && video.media_url
                  ? <video preload="metadata" playsInline src={video.media_url} aria-hidden="true" />
                  : <div className="camera-manager-video-empty" role="status">{video ? t('mediaUnavailable') : t('cameraEmptyCardHint')}</div>}
                {video && <div className="camera-manager-video-heading"><strong title={video.title}>{video.title}</strong><span>{video.duration_ms ? t('durationSeconds', { count: Math.round(video.duration_ms / 1000) }) : t('durationUnknown')}</span></div>}
              </div>
              <div className="camera-card-actions">
                <button
                  type="button"
                  className="primary-button play-cam-btn"
                  onClick={() => {
                    selectSearchCamera(camera.camera_id);
                    setPlayingCameraId(camera.camera_id);
                  }}
                  disabled={!video?.media_available || !video.media_url}
                >
                  {t('cameraPlayAction')}
                </button>
                <button type="button" className="secondary-button edit-cam-btn" onClick={() => { setError(''); setStatusMessage(''); setEditingCamera(camera); }}>{t('cameraEditAction')}</button>
                <button type="button" className="camera-delete-btn" onClick={() => { setError(''); setStatusMessage(''); setDeletingCamera(camera); }} disabled={busy} aria-label={t('cameraDeleteNamed', { name: camera.name })} title={t('cameraDeleteNamed', { name: camera.name })}>
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M4 7h16M9 7V4h6v3m3 0-1 13H7L6 7m4 4v5m4-5v5"/></svg>
                </button>
              </div>
            </article>
          );
        })}
      </div> : catalog.cameras.length > 0 && <div className="workspace-empty-state camera-empty-state" role="status">
        <h2>{t('cameraNoMatches')}</h2>
        <button type="button" className="secondary-button" onClick={() => setCameraFilter('')}>{t('clearFilter')}</button>
      </div>}

      {catalog.cameras.length === 0 && (
        <div className="workspace-empty-state camera-empty-state">
          <span className="empty-state-icon" aria-hidden="true">▣</span>
          <h2>{t('cameraNoCamerasTitle')}</h2>
          <p>{t('cameraNoCamerasDescription')}</p>
          {catalog.assets.length === 0 && <button type="button" className="secondary-button" onClick={onImport}>{t('liveImportVideos')}</button>}
        </div>
      )}

      {/* Modal Sửa camera */}
      {editingCamera && (
        <CameraEditModal
          camera={editingCamera}
          assets={catalog.assets}
          busy={busy}
          error={error}
          onRefresh={onRefresh}
          onSave={async (newName, newAssetIds, startTime) => {
            const needRename = newName.trim() !== editingCamera.name;
            const needVideoChange =
              newAssetIds.length !== editingCamera.asset_ids.length ||
              newAssetIds.some((id, i) => id !== editingCamera.asset_ids[i]);

            const needStartTimeChange = startTime !== editingCamera.recorded_start_time;

            if (!needRename && !needVideoChange && !needStartTimeChange) {
              setEditingCamera(null);
              return;
            }

            setStatusMessage(t('cameraUpdating'));
            const ok = await mutate(async () => {
              let currentCatalog = catalog;
              if (needRename || needStartTimeChange) {
                currentCatalog = await renameWorkspaceCamera(
                  editingCamera.camera_id,
                  newName.trim(),
                  currentCatalog.version,
                  startTime
                );
              }
              if (needVideoChange) {
                currentCatalog = await saveWorkspacePlaylist(
                  editingCamera.camera_id,
                  newAssetIds,
                  currentCatalog.version
                );
              }
              return currentCatalog;
            });

            if (ok) {
              setEditingCamera(null);
              setStatusMessage(t('cameraUpdated'));
            }
          }}
          onClose={() => { setEditingCamera(null); setError(''); setStatusMessage(''); }}
        />
      )}

      {/* Modal Xác nhận xóa camera */}
      {deletingCamera && <ConfirmDialog
        title={t('cameraDeleteTitle')}
        description={t('cameraDeleteDescription', { name: deletingCamera.name })}
        confirmLabel={t('cameraDeleteConfirm')}
        cancelLabel={t('commonCancel')}
        busy={busy}
        error={error}
        onCancel={() => { setDeletingCamera(null); setError(''); setStatusMessage(''); }}
        onConfirm={() => handleDeleteCamera(deletingCamera)}
      />}
      {showCreateModal && <CameraCreateModal
        assets={catalog.assets}
        busy={busy}
        error={error}
        onRefresh={onRefresh}
        onCreate={handleCreateCamera}
        onClose={() => { setShowCreateModal(false); setError(''); setStatusMessage(''); }}
      />}
      {playingCamera && <CameraPlaybackDialog
        camera={playingCamera}
        asset={playingAsset}
        onClose={() => setPlayingCameraId(null)}
        onRefresh={onRefresh}
      />}
    </section>
  );
}

function CameraCreateModal({
  assets,
  busy,
  error,
  onRefresh,
  onCreate,
  onClose,
}: {
  assets: WorkspaceAsset[];
  busy: boolean;
  error: string;
  onRefresh: () => void;
  onCreate: (name: string, assetId: string | null, startTime: string) => Promise<void>;
  onClose: () => void;
}) {
  const { t } = useI18n();
  const titleId = useId();
  const nameId = useId();
  const dialogRef = useRef<HTMLElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const busyRef = useRef(busy);
  const closeHandler = useRef(onClose);
  const [name, setName] = useState('');
  const [selectedAssetId, setSelectedAssetId] = useState<string | null>(null);
  const [startTime, setStartTime] = useState('00:00:00');
  const [isTimePickerOpen, setIsTimePickerOpen] = useState(false);
  busyRef.current = busy;
  closeHandler.current = onClose;

  useEffect(() => {
    const previous = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    closeRef.current?.focus();
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        if (!busyRef.current) closeHandler.current();
        return;
      }
      if (event.key !== 'Tab') return;
      const focusable = Array.from(dialogRef.current?.querySelectorAll<HTMLElement>(
        'button:not(:disabled),a[href],input:not(:disabled),select:not(:disabled),textarea:not(:disabled),video[controls],[tabindex]:not([tabindex="-1"])',
      ) ?? []).filter(element => element.offsetParent !== null);
      if (!focusable.length) {
        event.preventDefault();
        dialogRef.current?.focus();
        return;
      }
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('keydown', handleKeyDown);
      if (previous?.isConnected) previous.focus();
    };
  }, []);

  useEffect(() => {
    const available = new Set(assets.map(asset => asset.asset_id));
    setSelectedAssetId(id => id && available.has(id) ? id : null);
  }, [assets]);

  return createPortal(
    <div className="modal-backdrop" onMouseDown={event => { if (event.target === event.currentTarget && !busyRef.current) closeHandler.current(); }}>
      <section ref={dialogRef} className="camera-edit-modal" role="dialog" aria-modal="true" aria-labelledby={titleId} tabIndex={-1}>
        <header className="modal-header">
          <div>
            <p className="eyebrow">{t('navCameras')}</p>
            <h2 id={titleId}>{t('cameraAddTitle')}</h2>
            <p>{t('cameraCreateHint')}</p>
          </div>
          <button ref={closeRef} type="button" className="icon-close" onClick={onClose} disabled={busy} aria-label={t('cameraCloseDialog')}>×</button>
        </header>
        <form className="camera-create-modal-form" onSubmit={event => { event.preventDefault(); void onCreate(name, selectedAssetId, startTime); }}>
          <div className="modal-body-scrollable">
            {error && <p className="inline-error" role="alert">{error} <button type="button" className="inline-link" onClick={onRefresh}>{t('cameraReloadCatalog')}</button></p>}
          <div className="edit-section">
            <label htmlFor={nameId} className="edit-section-title">{t('cameraNameLabel')}</label>
            <input
              id={nameId}
              className="edit-input"
              placeholder={t('cameraNamePlaceholder')}
              value={name}
              onChange={event => setName(event.target.value)}
              disabled={busy}
              required
            />
          </div>
          <div className="edit-section camera-recording-time">
            <label htmlFor={`${nameId}-start-time`} className="edit-section-title">{t('cameraStartTime')}</label>
            <div className="camera-time-input-wrap">
              <input
                id={`${nameId}-start-time`}
                className="edit-input camera-time-input"
                type="text"
                inputMode="numeric"
                pattern={cameraTimePattern}
                maxLength={8}
                placeholder="HH:MM:SS"
                value={startTime}
                onChange={event => setStartTime(event.currentTarget.value)}
                onClick={() => setIsTimePickerOpen(true)}
                required
                disabled={busy}
              />
              <button
                type="button"
                className="camera-time-picker-btn"
                onClick={() => setIsTimePickerOpen(true)}
                title="Mở đồng hồ chọn giờ"
                aria-label="Mở đồng hồ chọn giờ"
              >
                🕒
              </button>
            </div>
            <small className="edit-tip">{t('cameraStartTimeHelp')}</small>
            <ClockTimePickerModal
              isOpen={isTimePickerOpen}
              initialTime={startTime || '00:00:00'}
              onConfirm={newTime => setStartTime(newTime)}
              onClose={() => setIsTimePickerOpen(false)}
            />
          </div>
          <div className="edit-section">
            <span className="edit-section-title">{t('cameraSelectOneVideo')}</span>
            <p className="edit-tip">{t('cameraSelectVideosHelp')}</p>
            {assets.length === 0 && <p className="empty-tip">{t('cameraNoVideosDescription')}</p>}
            <div className="create-video-grid" role="radiogroup" aria-label={t('cameraAttachVideoTitle')}>
              <label className={`create-video-item ${selectedAssetId === null ? 'selected' : ''}`}>
                <input type="radio" name={`${nameId}-video`} checked={selectedAssetId === null} onChange={() => setSelectedAssetId(null)} disabled={busy} />
                <div className="create-video-info"><strong>{t('cameraNoVideosShort')}</strong></div>
              </label>
              {assets.map(asset => {
                const selected = selectedAssetId === asset.asset_id;
                return <label key={asset.asset_id} className={`create-video-item ${selected ? 'selected' : ''}`}>
                  <input type="radio" name={`${nameId}-video`} checked={selected} onChange={() => setSelectedAssetId(asset.asset_id)} disabled={busy} />
                  <div className="create-video-info">
                    <strong>{asset.title}</strong>
                    <small>
                      {asset.duration_ms ? `${Math.round(asset.duration_ms / 1000)}s` : t('durationUnknown')} · {asset.media_available ? t('readyToPlay') : t('mediaUnavailable')}
                      {asset.processing_status === 'failed' ? ` · ${t('assetFailed')}` : asset.processing_status === 'pending' ? ` · ${t('assetQueued')}` : asset.processing_status === 'processing' ? ` · ${t('assetProcessing')}` : ''}
                    </small>
                    {asset.processing_status === 'failed' && <small className="asset-processing-error">{t('assetProcessingError')}</small>}
                  </div>
                </label>;
              })}
            </div>
          </div>
          </div>
          <footer className="modal-footer">
            <button type="button" className="secondary-button" onClick={onClose} disabled={busy}>{t('commonCancel')}</button>
            <button type="submit" className="primary-button" disabled={busy || !name.trim()}>{busy ? t('cameraSaving') : t('liveCreateCamera')}</button>
          </footer>
        </form>
      </section>
    </div>,
    document.body,
  );
}

function CameraPlaybackDialog({
  camera,
  asset,
  onClose,
  onRefresh,
}: {
  camera: WorkspaceCamera;
  asset: WorkspaceAsset | null;
  onClose: () => void;
  onRefresh: () => void;
}) {
  const { t } = useI18n();
  const titleId = useId();
  const dialogRef = useRef<HTMLElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const video = useRef<HTMLVideoElement>(null);
  const lastSavedSecond = useRef(-1);
  const restoredVideo = useRef<HTMLVideoElement | null>(null);
  const [currentTime, setCurrentTime] = useState(0);
  const startTime = camera.recorded_start_time;
  const syncPlayback = useCallback((seconds: number, force = false) => {
    if (!asset) return;
    saveCameraProgress(camera.camera_id, camera.viewer_id, asset.asset_id, seconds);
    if (shouldSyncCameraProgress(camera.camera_id, camera.viewer_id, asset.asset_id, force)) {
      void saveWorkspaceCameraPlayback(camera.camera_id, asset.asset_id, seconds).catch(() => {});
    }
  }, [asset?.asset_id, camera.camera_id]);
  const closeHandler = useRef(onClose);
  closeHandler.current = onClose;

  useEffect(() => {
    const previous = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    closeRef.current?.focus();
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        closeHandler.current();
        return;
      }
      if (event.key !== 'Tab') return;
      const focusable = Array.from(dialogRef.current?.querySelectorAll<HTMLElement>(
        'button:not(:disabled),a[href],input:not(:disabled),select:not(:disabled),textarea:not(:disabled),video[controls],[tabindex]:not([tabindex="-1"])',
      ) ?? []).filter(element => element.offsetParent !== null);
      if (!focusable.length) {
        event.preventDefault();
        dialogRef.current?.focus();
        return;
      }
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('keydown', handleKeyDown);
      if (previous?.isConnected) previous.focus();
    };
  }, [camera.camera_id]);

  useEffect(() => {
    const player = video.current;
    return () => {
      if (player && restoredVideo.current === player) syncPlayback(player.currentTime, true);
      player?.pause();
    };
  }, [asset?.asset_id, camera.camera_id, syncPlayback]);

  return createPortal(
    <div className="modal-backdrop" onMouseDown={event => { if (event.target === event.currentTarget) closeHandler.current(); }}>
      <section ref={dialogRef} className="camera-play-dialog" role="dialog" aria-modal="true" aria-labelledby={titleId} tabIndex={-1}>
        <header className="modal-header">
          <div>
            <p className="eyebrow">{t('cameraPlayAction')}</p>
            <h2 id={titleId}>{camera.name}</h2>
            <p>{asset?.title ?? t('cameraNoVideosShort')}</p>
          </div>
          <button ref={closeRef} type="button" className="icon-close" onClick={onClose} aria-label={t('cameraClosePlayback')}>×</button>
        </header>
        <div className="camera-playback-body">
          {asset?.media_available && asset.media_url
            ? <div className="camera-playback-screen">
                <video
                  key={asset.asset_id}
                  ref={video}
                  controls
                  autoPlay
                  muted
                  loop
                  playsInline
                  preload="metadata"
                  src={asset.media_url}
                  aria-label={t('cameraVideoPreview', { name: camera.name })}
                  onLoadedMetadata={event => {
                    const player = event.currentTarget;
                    const saved = readCameraPlayback(camera.camera_id, camera);
                    if (saved?.assetId === asset.asset_id && saved.seconds < player.duration) player.currentTime = saved.seconds;
                    restoredVideo.current = player;
                    setCurrentTime(player.currentTime);
                  }}
                  onTimeUpdate={event => {
                    if (restoredVideo.current !== event.currentTarget) return;
                    const seconds = event.currentTarget.currentTime;
                    setCurrentTime(seconds);
                    const wholeSecond = Math.floor(seconds);
                    if (wholeSecond !== lastSavedSecond.current) {
                      lastSavedSecond.current = wholeSecond;
                      syncPlayback(seconds);
                    } else if (shouldSyncCameraProgress(camera.camera_id, camera.viewer_id, asset.asset_id)) {
                      void saveWorkspaceCameraPlayback(camera.camera_id, asset.asset_id, seconds).catch(() => {});
                    }
                  }}
                  onPause={event => { if (restoredVideo.current === event.currentTarget) syncPlayback(event.currentTarget.currentTime, true); }}
                />
                <span className="camera-tile-name">{camera.name}</span>
                <span className="focus-timecode" aria-label={`${t('cameraRecordedTime')}: ${formatCameraTime(startTime, currentTime)}`}>
                  {formatCameraTime(startTime, currentTime)}
                </span>
              </div>
            : <div className="camera-playback-empty" role="status">
                <strong>{asset ? t('mediaUnavailable') : t('cameraEmptyCardHint')}</strong>
                {asset && <button type="button" className="secondary-button" onClick={onRefresh}>{t('cameraReloadCatalog')}</button>}
              </div>}
        </div>
      </section>
    </div>,
    document.body,
  );
}

/** Cửa sổ modal chỉnh tên camera và chọn tối đa một video. */
function CameraEditModal({
  camera,
  assets,
  busy,
  error,
  onRefresh,
  onSave,
  onClose,
}: {
  camera: WorkspaceCamera;
  assets: WorkspaceAsset[];
  busy: boolean;
  error: string;
  onRefresh: () => void;
  onSave: (name: string, assetIds: string[], startTime: string) => Promise<void>;
  onClose: () => void;
}) {
  const { t } = useI18n();
  const titleId = useId();
  const dialogRef = useRef<HTMLElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const busyRef = useRef(busy);
  const closeHandler = useRef(onClose);
  busyRef.current = busy;
  closeHandler.current = onClose;
  const [draftName, setDraftName] = useState(camera.name);
  const [selectedAssetId, setSelectedAssetId] = useState<string | null>(camera.asset_ids.find(id => assets.some(asset => asset.asset_id === id)) ?? null);
  const [startTime, setStartTime] = useState(camera.recorded_start_time);
  const [isTimePickerOpen, setIsTimePickerOpen] = useState(false);
  const [filterText, setFilterText] = useState('');

  useEffect(() => {
    const previous = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    closeRef.current?.focus();
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        if (!busyRef.current) closeHandler.current();
        return;
      }
      if (event.key !== 'Tab') return;
      const focusable = Array.from(dialogRef.current?.querySelectorAll<HTMLElement>(
        'button:not(:disabled),a[href],input:not(:disabled),select:not(:disabled),textarea:not(:disabled),[tabindex]:not([tabindex="-1"])',
      ) ?? []).filter(element => element.offsetParent !== null);
      if (!focusable.length) {
        event.preventDefault();
        dialogRef.current?.focus();
        return;
      }
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('keydown', handleKeyDown);
      if (previous?.isConnected) previous.focus();
    };
  }, []);

  useEffect(() => {
    const available = new Set(assets.map(asset => asset.asset_id));
    setSelectedAssetId(id => id && available.has(id) ? id : camera.asset_ids.find(assetId => available.has(assetId)) ?? null);
  }, [assets, camera.asset_ids]);

  const filteredAssets = assets.filter(a =>
    a.title.toLowerCase().includes(filterText.toLowerCase().trim())
  );

  return (
    <div className="modal-backdrop">
      <section ref={dialogRef} className="camera-edit-modal" role="dialog" aria-modal="true" aria-labelledby={titleId} tabIndex={-1}>
        <header className="modal-header">
          <div>
            <p className="eyebrow">{t('cameraEditEyebrow')}</p>
            <h2 id={titleId}>{t('cameraEditTitle', { name: camera.name })}</h2>
          </div>
          <button ref={closeRef} type="button" className="icon-close" onClick={onClose} aria-label={t('cameraCloseDialog')}>
            ×
          </button>
        </header>

        <div className="modal-body-scrollable">
          {error && <p className="inline-error" role="alert">{error} <button type="button" className="inline-link" onClick={onRefresh}>{t('cameraReloadCatalog')}</button></p>}
          {/* Cập nhật tên camera */}
          <div className="edit-section">
            <label htmlFor="edit-cam-name" className="edit-section-title">
              {t('cameraNameLabel')}
            </label>
            <input
              id="edit-cam-name"
              className="edit-input"
              value={draftName}
              onChange={e => setDraftName(e.target.value)}
              placeholder={t('cameraNameEditPlaceholder')}
              disabled={busy}
            />
          </div>

          <div className="edit-section camera-recording-time">
            <label className="edit-section-title" htmlFor="edit-cam-start-time">{t('cameraStartTime')}</label>
            <div className="camera-time-input-wrap">
              <input
                id="edit-cam-start-time"
                className="edit-input camera-time-input"
                type="text"
                inputMode="numeric"
                pattern={cameraTimePattern}
                maxLength={8}
                placeholder="HH:MM:SS"
                value={startTime}
                onChange={event => setStartTime(event.currentTarget.value)}
                onClick={() => setIsTimePickerOpen(true)}
                required
                disabled={busy}
              />
              <button
                type="button"
                className="camera-time-picker-btn"
                onClick={() => setIsTimePickerOpen(true)}
                title="Mở đồng hồ chọn giờ"
                aria-label="Mở đồng hồ chọn giờ"
              >
                🕒
              </button>
            </div>
            <small className="edit-tip">{t('cameraStartTimeHelp')}</small>
            <ClockTimePickerModal
              isOpen={isTimePickerOpen}
              initialTime={startTime || '00:00:00'}
              onConfirm={newTime => setStartTime(newTime)}
              onClose={() => setIsTimePickerOpen(false)}
            />
          </div>

          {/* Mỗi camera gắn tối đa một video để phát và xem trước. */}
          <div className="edit-section">
            <div className="edit-section-header">
              <span className="edit-section-title">{t('cameraSelectOneVideo')}</span>
              {assets.length > 5 && (
                <input
                  type="search"
                  className="mini-search"
                  aria-label={t('cameraFilterVideos')}
                  placeholder={t('cameraFilterVideos')}
                  value={filterText}
                  onChange={e => setFilterText(e.target.value)}
                />
              )}
            </div>
            <p className="edit-tip">{t('cameraSelectVideosHelp')}</p>
            <div className="edit-available-assets" role="radiogroup" aria-label={t('cameraSelectOneVideo')}>
              <label className={`asset-check-row ${selectedAssetId === null ? 'checked' : ''}`}>
                <input
                  type="radio"
                  name={`${camera.camera_id}-edit-video`}
                  checked={selectedAssetId === null}
                  onChange={() => setSelectedAssetId(null)}
                  disabled={busy}
                />
                <div className="asset-check-text"><strong>{t('cameraNoVideosShort')}</strong></div>
              </label>
              {filteredAssets.map(asset => {
                const selected = selectedAssetId === asset.asset_id;
                return (
                  <label key={asset.asset_id} className={`asset-check-row ${selected ? 'checked' : ''}`}>
                    <input
                      type="radio"
                      name={`${camera.camera_id}-edit-video`}
                      checked={selected}
                      onChange={() => setSelectedAssetId(asset.asset_id)}
                      disabled={busy}
                    />
                    <div className="asset-check-text">
                      <strong>{asset.title}</strong>
                      <small>
                        {asset.duration_ms ? `${Math.round(asset.duration_ms / 1000)}s` : t('durationUnknown')} ·{' '}
                        {asset.media_available ? t('readyToPlay') : t('mediaUnavailable')}
                        {asset.processing_status === 'failed' ? ` · ${t('assetFailed')}`
                          : asset.processing_status === 'pending' ? ` · ${t('assetQueued')}`
                            : asset.processing_status === 'processing' ? ` · ${t('assetProcessing')}` : ''}
                      </small>
                      {asset.processing_status === 'failed' && <small className="asset-processing-error">{t('assetProcessingError')}</small>}
                    </div>
                  </label>
                );
              })}
            </div>
            {filterText && filteredAssets.length === 0 && <p className="empty-tip" role="status">{t('cameraNoVideosMatch')}</p>}
          </div>
        </div>

        <footer className="modal-footer">
          <button type="button" className="secondary-button" onClick={onClose} disabled={busy}>
            {t('commonCancel')}
          </button>
          <button
            type="button"
            className="primary-button"
            disabled={busy || !draftName.trim() || !isValidCameraTime(startTime)}
            onClick={() => onSave(draftName, selectedAssetId ? [selectedAssetId] : [], startTime)}
          >
            {busy ? t('cameraSaving') : t('cameraSaveChanges')}
          </button>
        </footer>
      </section>
    </div>
  );
}
