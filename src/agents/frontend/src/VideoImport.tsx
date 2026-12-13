import { useEffect, useRef, useState } from 'react';
import type { WorkspaceCatalog } from './api';
import { ApiError, getUploadProgress, resumeWorkspaceAsset, uploadWorkspaceAsset } from './api';
import { useI18n } from './locale';
import { acquireSingleFlight } from './requestState';

type Item = {
  id: string;
  file: File;
  state: 'queued' | 'uploading' | 'preparing' | 'done' | 'failed' | 'cancelled' | 'invalid';
  loaded: number;
  total: number;
  assetId?: string;
  width?: number;
  height?: number;
  durationMs?: number | null;
  thumbnail?: string | null;
  previewState?: 'loading' | 'ready' | 'unavailable';
  message?: string;
};

export type UploadQueueItem = Pick<Item, 'id' | 'state' | 'loaded' | 'total' | 'assetId' | 'width' | 'height' | 'durationMs' | 'thumbnail' | 'message'> & {
  fileName: string;
  fileSize: number;
};

type VideoPreview = { durationMs: number | null; width: number; height: number; thumbnail: string | null };

const allowedExtensions = new Set(['.mp4', '.mov', '.mkv', '.avi']);
const supportsFile = (file: File) => allowedExtensions.has(file.name.slice(file.name.lastIndexOf('.')).toLowerCase());
export const formatFileSize = (bytes: number) => bytes < 1024 * 1024
  ? bytes === 0 ? '0 B' : `${Math.max(1, Math.round(bytes / 1024))} KB`
  : bytes < 1024 ** 3 ? `${(bytes / (1024 * 1024)).toFixed(1)} MB` : `${(bytes / (1024 ** 3)).toFixed(2)} GB`;
const fileFormat = (file: File) => file.name.split('.').pop()?.toUpperCase() || 'VIDEO';
export const formatDuration = (durationMs: number) => {
  const seconds = Math.floor(durationMs / 1000);
  const minutes = Math.floor((seconds % 3600) / 60);
  const clock = `${String(minutes).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}`;
  return seconds >= 3600 ? `${Math.floor(seconds / 3600)}:${clock}` : clock;
};
const readVideoPreview = (file: File): Promise<VideoPreview | null> => new Promise(resolve => {
  const source = URL.createObjectURL(file);
  const video = document.createElement('video');
  let settled = false;
  let metadata: VideoPreview | null = null;
  const finish = (preview: VideoPreview | null) => {
    if (settled) return;
    settled = true;
    window.clearTimeout(timeout);
    video.onloadedmetadata = null;
    video.onloadeddata = null;
    video.onseeked = null;
    video.onerror = null;
    video.pause();
    video.removeAttribute('src');
    video.load();
    URL.revokeObjectURL(source);
    resolve(preview);
  };
  const timeout = window.setTimeout(() => finish(metadata), 8000);
  video.preload = 'metadata';
  video.muted = true;
  video.playsInline = true;
  video.onloadedmetadata = () => {
    const durationMs = Number.isFinite(video.duration) && video.duration > 0 ? Math.round(video.duration * 1000) : null;
    const width = video.videoWidth;
    const height = video.videoHeight;
    metadata = { durationMs, width, height, thumbnail: null };
    const drawThumbnail = () => {
      let thumbnail: string | null = null;
      if (width > 0 && height > 0) {
        try {
          const scale = Math.min(1, 320 / width, 180 / height);
          const canvas = document.createElement('canvas');
          canvas.width = Math.max(1, Math.round(width * scale));
          canvas.height = Math.max(1, Math.round(height * scale));
          canvas.getContext('2d')?.drawImage(video, 0, 0, canvas.width, canvas.height);
          thumbnail = canvas.toDataURL('image/jpeg', 0.72);
        } catch {
          thumbnail = null;
        }
      }
      finish({ durationMs, width, height, thumbnail });
    };
    if (video.duration > 0.15) {
      video.onseeked = drawThumbnail;
      try {
        video.currentTime = Math.min(video.duration * 0.12, 1.5);
      } catch {
        drawThumbnail();
      }
    } else {
      video.onloadeddata = drawThumbnail;
    }
  };
  video.onerror = () => finish(null);
  video.src = source;
  video.load();
});
const UPLOAD_CONCURRENCY = 2;
const PREVIEW_CONCURRENCY = 2;
const DEFAULT_CAPACITY_RETRY_MS = 15_000;
const waitForCapacity = (delayMs: number, signal: AbortSignal) => new Promise<void>((resolve, reject) => {
  if (signal.aborted) {
    reject(new ApiError(0, 'aborted', 'aborted'));
    return;
  }
  let timer: number;
  const abort = () => {
    window.clearTimeout(timer);
    signal.removeEventListener('abort', abort);
    reject(new ApiError(0, 'aborted', 'aborted'));
  };
  timer = window.setTimeout(() => {
    signal.removeEventListener('abort', abort);
    resolve();
  }, delayMs);
  signal.addEventListener('abort', abort, { once: true });
});
const generateId = () => {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') return crypto.randomUUID();
  const bytes = new Uint8Array(16);
  if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') crypto.getRandomValues(bytes);
  else for (let i = 0; i < bytes.length; i++) bytes[i] = Math.floor(Math.random() * 256);
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, byte => byte.toString(16).padStart(2, '0')).join('');
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
};

export default function VideoImport({
  open,
  onClose,
  onQueueChange,
  onCatalog,
  onRefresh,
  catalog,
  catalogVersion,
}: {
  open: boolean;
  onClose: () => void;
  onQueueChange: (items: UploadQueueItem[]) => void;
  onCatalog: (catalog: WorkspaceCatalog) => void;
  onRefresh: () => void;
  catalog: WorkspaceCatalog;
  catalogVersion: number;
}) {
  const { t } = useI18n();
  const [items, setItems] = useState<Item[]>([]);
  const [running, setRunning] = useState(false);
  const [notice, setNotice] = useState('');
  const [dragOver, setDragOver] = useState(false);
  const [completedUpload, setCompletedUpload] = useState<{ fileName: string; fileSize: number; assetId: string } | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const itemsRef = useRef<Item[]>([]);
  const mounted = useRef(true);
  const singleFlight = useRef(false);
  const batchGeneration = useRef(0);
  const cancelRequested = useRef(false);
  const activeAborts = useRef(new Map<string, AbortController>());
  const previewQueue = useRef<{ id: string; file: File }[]>([]);
  const activePreviews = useRef(0);
  const catalogVersionRef = useRef(catalogVersion);
  const queueNotification = useRef<number | null>(null);
  const closeButton = useRef<HTMLButtonElement>(null);
  const dialog = useRef<HTMLElement>(null);

  useEffect(() => {
    catalogVersionRef.current = Math.max(catalogVersionRef.current, catalogVersion);
  }, [catalogVersion]);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      batchGeneration.current++;
      activeAborts.current.forEach(controller => controller.abort());
      activeAborts.current.clear();
      previewQueue.current = [];
      if (queueNotification.current !== null) window.clearTimeout(queueNotification.current);
    };
  }, []);

  useEffect(() => {
    if (!open) return;
    const previouslyFocused = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    closeButton.current?.focus();
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose();
      if (event.key !== 'Tab') return;
      const focusable = dialog.current?.querySelectorAll<HTMLElement>('button:not(:disabled), input:not(:disabled), [tabindex]:not([tabindex="-1"])');
      if (!focusable?.length) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
      else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
    };
    document.addEventListener('keydown', closeOnEscape);
    return () => {
      document.removeEventListener('keydown', closeOnEscape);
      previouslyFocused?.focus();
    };
  }, [open, onClose]);

  const serializeQueue = (items: Item[]): UploadQueueItem[] => items.map(item => ({
    id: item.id,
    fileName: item.file.name,
    fileSize: item.file.size,
    state: item.state,
    loaded: item.loaded,
    total: item.total,
    assetId: item.assetId,
    width: item.width,
    height: item.height,
    durationMs: item.durationMs,
    thumbnail: item.thumbnail,
    message: item.message,
  }));

  const updateItems = (change: (current: Item[]) => Item[], notifyImmediately = true) => {
    if (!mounted.current) return;
    const current = itemsRef.current;
    const next = change(current);
    if (next === current) return;
    itemsRef.current = next;
    setItems(next);
    if (notifyImmediately) {
      if (queueNotification.current !== null) window.clearTimeout(queueNotification.current);
      queueNotification.current = null;
      onQueueChange(serializeQueue(next));
    } else if (queueNotification.current === null) {
      queueNotification.current = window.setTimeout(() => {
        queueNotification.current = null;
        if (mounted.current) onQueueChange(serializeQueue(itemsRef.current));
      }, 250);
    }
  };

  const patch = (id: string, update: Partial<Item>, notifyImmediately = true) => {
    updateItems(current => current.some(item => item.id === id)
      ? current.map(item => item.id === id ? { ...item, ...update } : item)
      : current, notifyImmediately);
  };

  const removeQueuedItem = (id: string) => {
    previewQueue.current = previewQueue.current.filter(item => item.id !== id);
    updateItems(current => current.filter(item => item.id !== id));
  };

  function schedulePreviews() {
    while (activePreviews.current < PREVIEW_CONCURRENCY && previewQueue.current.length) {
      const item = previewQueue.current.shift();
      if (!item) return;
      activePreviews.current++;
      void readVideoPreview(item.file)
        .then(preview => patch(item.id, preview ? { ...preview, previewState: 'ready' } : { previewState: 'unavailable' }))
        .catch(() => patch(item.id, { previewState: 'unavailable' }))
        .finally(() => {
          activePreviews.current--;
          schedulePreviews();
        });
    }
  }

  useEffect(() => {
    const assets = new Map(catalog.assets.map(asset => [asset.asset_id, asset]));
    updateItems(current => {
      const next = current.filter(item => !item.assetId || !assets.has(item.assetId));
      return next.length === current.length ? current : next;
    });
  }, [catalog.assets]);

  const addFiles = (files: FileList | File[] | null) => {
    if (!files) return;
    const added = Array.from(files).map(file => ({
      id: generateId(),
      file,
      state: supportsFile(file) ? 'queued' as const : 'invalid' as const,
      loaded: 0,
      total: file.size,
      previewState: supportsFile(file) ? 'loading' as const : undefined,
      message: supportsFile(file) ? undefined : t('unsupportedVideoHelp'),
    }));
    updateItems(old => [...old, ...added]);
    previewQueue.current.push(...added.filter(item => item.state === 'queued').map(({ id, file }) => ({ id, file })));
    schedulePreviews();
    setNotice('');
    if (input.current) input.current.value = '';
  };

  const acceptCatalog = (next: WorkspaceCatalog) => {
    if (next.version < catalogVersionRef.current) {
      setNotice(t('uploadStaleCatalogResponse', { version: next.version, current: catalogVersionRef.current }));
      onRefresh();
      return;
    }
    catalogVersionRef.current = next.version;
    onCatalog(next);
  };

  const startBatch = async (ids: string[]) => {
    const release = acquireSingleFlight(singleFlight);
    if (!release) return;
    const generation = ++batchGeneration.current;
    cancelRequested.current = false;
    setRunning(true);
    setNotice('');
    let nextIndex = 0;

    const uploadOne = async (id: string) => {
      if (!mounted.current || generation !== batchGeneration.current || cancelRequested.current) return;
      const item = itemsRef.current.find(value => value.id === id);
      if (!item || item.state !== 'queued') return;
      const controller = new AbortController();
      activeAborts.current.set(id, controller);
      try {
        let result: Awaited<ReturnType<typeof uploadWorkspaceAsset>>;
        for (;;) {
          patch(id, { state: 'uploading', loaded: 0, message: undefined });
          try {
            result = await uploadWorkspaceAsset(
              item.file,
              (loaded, total) => patch(id, { loaded, total }, false),
              () => {
                if (mounted.current && !cancelRequested.current) {
                  patch(id, { state: 'preparing', loaded: item.file.size, total: item.file.size });
                }
              },
              controller.signal,
              id,
            );
            break;
          } catch (error) {
            if (!(error instanceof ApiError)
              || error.status !== 429
              || cancelRequested.current) {
              throw error;
            }
            const waitingMessage = t('uploadWaitingForCapacity');
            patch(id, { state: 'queued', loaded: 0, message: waitingMessage });
            setNotice(waitingMessage);
            await waitForCapacity(error.retryAfterMs ?? DEFAULT_CAPACITY_RETRY_MS, controller.signal);
          }
        }
        if (!mounted.current) return;
        acceptCatalog(result);
        patch(id, { state: 'done', assetId: result.imported_asset_id, message: undefined });
        setCompletedUpload({ fileName: item.file.name, fileSize: item.file.size, assetId: result.imported_asset_id });
      } catch (error) {
        if (!mounted.current) return;
        const cancelled = cancelRequested.current || (error instanceof ApiError && error.code === 'aborted');
        const message = error instanceof Error ? error.message : t('uploadFailed');
        patch(id, {
          state: cancelled ? 'cancelled' : 'failed',
          message: cancelled ? t('uploadCancelUncertain', { message }) : message,
        });
        if (cancelled) {
          onRefresh();
          window.setTimeout(() => { if (mounted.current) onRefresh(); }, 900);
        } else if (error instanceof ApiError && (error.status === 0 || error.status === 409)) {
          onRefresh();
        }
      } finally {
        activeAborts.current.delete(id);
      }
    };

    const worker = async () => {
      while (mounted.current && generation === batchGeneration.current && !cancelRequested.current) {
        const id = ids[nextIndex++];
        if (id === undefined) return;
        await uploadOne(id);
      }
    };

    try {
      await Promise.all(Array.from({ length: Math.min(UPLOAD_CONCURRENCY, ids.length) }, () => worker()));
      if (mounted.current) onRefresh();
    } finally {
      release();
      if (mounted.current) setRunning(false);
    }
  };

  const uploadAll = () => {
    if (singleFlight.current) return;
    const queued = itemsRef.current.filter(item => item.state === 'queued').map(item => item.id);
    if (queued.length) void startBatch(queued);
  };

  const retry = async (id: string) => {
    const item = itemsRef.current.find(value => value.id === id);
    if (singleFlight.current || item?.state !== 'failed') return;
    try {
      const measured = await getUploadProgress(id);
      if (measured.stages.some(stage => stage.id === 'prepare' && stage.status === 'failed')) {
        patch(id, { state: 'preparing', message: undefined });
        const next = await resumeWorkspaceAsset(`asset-${id.replaceAll('-', '')}`, 'prepare');
        acceptCatalog(next);
        patch(id, { state: 'done', assetId: `asset-${id.replaceAll('-', '')}` });
        return;
      }
    } catch (error) {
      if (!(error instanceof ApiError && error.status === 404)) {
        patch(id, { state: 'failed', message: error instanceof Error ? error.message : String(error) });
        return;
      }
    }
    patch(id, { state: 'queued', loaded: 0 });
    void startBatch([id]);
  };

  const cancelBatch = () => {
    if (!singleFlight.current) return;
    cancelRequested.current = true;
    batchGeneration.current++;
    activeAborts.current.forEach(controller => controller.abort());
    updateItems(current => current.map(item => item.state === 'queued'
      ? { ...item, state: 'cancelled', message: t('uploadCancelledBeforeStart') }
      : item));
    setNotice(t('uploadCancelNotice'));
    onRefresh();
    window.setTimeout(() => { if (mounted.current) onRefresh(); }, 900);
  };

  if (!open) return null;

  const queuedCount = items.filter(item => item.state === 'queued').length;
  const totalSize = items.reduce((sum, item) => sum + item.file.size, 0);
  return <div className="video-import-backdrop" onClick={event => { if (event.target === event.currentTarget) onClose(); }}>
    <section ref={dialog} className="video-import-modal" role="dialog" aria-modal="true" aria-labelledby="video-import-title">
      <header className="video-import-header">
        <div><h2 id="video-import-title">{t('videoImportAction')}</h2><p>{t('uploadDescription')}</p></div>
        <button ref={closeButton} type="button" className="icon-close" aria-label={t('uploadClose')} onClick={onClose}>×</button>
      </header>
      <div className="video-import-content">
      {completedUpload && (
        <div className="import-success-card" role="alert">
          <div className="import-success-icon">✓</div>
          <div className="import-success-body">
            <h3>Tải lên video thành công!</h3>
            <p>
              Tệp <strong>{completedUpload.fileName}</strong> ({formatFileSize(completedUpload.fileSize)}) đã được lưu trữ an toàn trên hệ thống.
            </p>
            <div className="import-success-pipeline-info">
              <span className="pipeline-badge">Tiến trình AI đang thực hiện:</span>
              <ol className="pipeline-steps-mini">
                <li className="is-done">✓ 1. Đã lưu trữ & chuẩn hóa video (H.264 MP4 1080p)</li>
                <li className="is-active">⟳ 2. Trích xuất frame & theo vết đối tượng (YOLOv8 + ByteTrack)</li>
                <li>⏳ 3. Bóc tách thuộc tính thị giác (VLM: áo, quần, mũ, balo, xe)</li>
                <li>⏳ 4. Lập chỉ mục tìm kiếm (Vector Qdrant & BM25)</li>
              </ol>
            </div>
            <div className="import-success-actions">
              <button
                type="button"
                className="primary-button"
                onClick={() => {
                  setCompletedUpload(null);
                  onClose();
                  onRefresh();
                }}
              >
                Đến kho video & Theo dõi tiến trình
              </button>
              <button
                type="button"
                className="secondary-button"
                onClick={() => setCompletedUpload(null)}
              >
                Tải thêm video khác
              </button>
            </div>
          </div>
        </div>
      )}
      <div className="workspace-info-card import-card">
      <h2>{t('uploadModalSectionTitle')}</h2>
      <p>{t('uploadFormatsDescription')}</p>
      <div
        className={`import-dropzone ${dragOver ? 'is-drag-over' : ''}`}
        onDragOver={event => { event.preventDefault(); if (!running) setDragOver(true); }}
        onDragLeave={event => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragOver(false); }}
        onDrop={event => { event.preventDefault(); setDragOver(false); if (!running) addFiles(event.dataTransfer.files); }}
      >
        <span className="import-upload-icon" aria-hidden="true">⇧</span>
        <strong>{t('uploadDropHint')}</strong><span>{t('uploadOr')}</span>
        <button type="button" className="primary-button" disabled={running} onClick={() => input.current?.click()}>{t('chooseVideos')}</button>
        <small>{t('uploadSupportedTypes')}</small>
        <input ref={input} className="visually-hidden-input" type="file" multiple accept=".mp4,.mov,.mkv,.avi" aria-label={t('uploadInputLabel')} onChange={event => addFiles(event.currentTarget.files)} />
      </div>
      {notice && <p role="status" aria-live="polite">{notice}</p>}
      {items.length > 0 && <section className="import-queue" aria-label={t('uploadQueueTitle')}>
        <div className="import-queue-summary">
          <strong>{t('uploadQueueTitle')}</strong>
          <span>{t('uploadQueueSummary', { count: items.length, size: formatFileSize(totalSize) })}</span>
        </div>
        <ul className="import-list">
          {items.map(item => {
            const isError = item.state === 'failed' || item.state === 'invalid' || item.state === 'cancelled';
            const progress = Math.round(item.loaded / Math.max(item.total, 1) * 100);
            const status = item.state === 'queued' && item.message ? item.message
              : item.state === 'queued' ? t('uploadQueued')
              : item.state === 'uploading' ? t('uploadProgress', { percent: progress })
                : item.state === 'preparing' ? t('uploadPreparing')
                : item.state === 'failed' ? t('uploadFailed')
                      : item.state === 'invalid' ? t('uploadUnsupported')
                        : item.state === 'cancelled' ? t('uploadCancelled') : t('uploadSyncing');
            const statusClass = isError ? 'is-unavailable'
              : item.state === 'done' ? 'is-ready' : 'is-pending';
            return <li key={item.id} className="import-list-item">
              {item.thumbnail
                ? <img className="import-video-thumbnail" src={item.thumbnail} alt={t('videoThumbnailAlt', { title: item.file.name })} />
                : <span className="import-video-icon" aria-hidden="true">
                    <svg viewBox="0 0 24 24" fill="none"><rect x="3" y="5" width="13" height="14" rx="2" /><path d="m16 10 5-3v10l-5-3" /></svg>
                  </span>}
              <div className="import-item-details">
                <div className="import-item-heading">
                  <strong title={item.file.name}>{item.file.name}</strong>
                  <span className="import-file-format">{fileFormat(item.file)}</span>
                </div>
                <div className="import-item-meta">
                  <span>{formatFileSize(item.file.size)}</span>
                  {typeof item.durationMs === 'number' && <span>{t('videoDuration', { time: formatDuration(item.durationMs) })}</span>}
                  {item.width && item.height && <span>{t('videoResolution', { width: item.width, height: item.height })}</span>}
                  {item.previewState === 'loading' && <span className="import-preview-hint">{t('previewLoading')}</span>}
                  {item.previewState === 'unavailable' && !item.thumbnail && <span className="import-preview-hint">{t('previewUnavailable')}</span>}
                  <span className={`import-status ${statusClass ? ` ${statusClass}` : ''}`}>{status}</span>
                </div>
                {isError && <small className="asset-processing-error" role="alert">{item.message}</small>}
                {item.state === 'uploading' && <progress aria-label={t('uploadProgressFor', { title: item.file.name })} max={Math.max(item.total, 1)} value={item.loaded} />}
              </div>
              <div className="import-item-actions">
                {item.state === 'failed' && <button type="button" disabled={running} onClick={() => retry(item.id)}>{t('retryUpload')}</button>}
                {['queued', 'invalid', 'failed'].includes(item.state) && <button
                  type="button"
                  className="import-remove-button"
                  aria-label={t('removeQueuedVideo', { title: item.file.name })}
                  title={t('removeQueuedVideo', { title: item.file.name })}
                  onClick={() => removeQueuedItem(item.id)}
                >×</button>}
              </div>
            </li>;
          })}
        </ul>
      </section>}
      <div className="import-actions">
        <span role="status" aria-live="polite">{running ? t('uploadWorking') : ''}</span>
        {running && !cancelRequested.current && <button className="quiet-button" onClick={cancelBatch}>{t('uploadCancelBatch')}</button>}
        <button className="primary-button" disabled={running || queuedCount === 0} onClick={uploadAll}>
          {t(queuedCount === 1 ? 'uploadSubmitSingle' : 'uploadSubmit', { count: queuedCount })}
        </button>
      </div>
      </div>
      </div>
    </section>
  </div>;
}
