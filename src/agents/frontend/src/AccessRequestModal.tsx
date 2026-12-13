import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import { createPortal } from 'react-dom';
import { sendAccessRequest, type AccessRequest, type WorkspaceCatalog } from './api';
import { useI18n } from './locale';
import { navigateTo } from './navigation';
import { formatAccessTime as formatTimeMs, parseAccessTime as parseTimeToMs, resolveAccessScope, validAccessInterval } from './accessRequest';

export type AccessRequestModalProps = {
  isOpen: boolean;
  onClose: () => void;
  catalog: WorkspaceCatalog;
  initialCameraId?: string;
  initialAssetId?: string;
  initialStartMs?: number;
  initialEndMs?: number;
  initialThumbnail?: string;
  cameraName?: string;
  onSuccess?: (request: AccessRequest) => void;
};

export default function AccessRequestModal({
  isOpen,
  onClose,
  catalog,
  initialCameraId,
  initialAssetId,
  initialStartMs = 0,
  initialEndMs = 20_000,
  initialThumbnail,
  cameraName,
  onSuccess,
}: AccessRequestModalProps) {
  const { locale } = useI18n();
  const vi = locale === 'vi';

  const initialScope = resolveAccessScope(catalog, initialCameraId, initialAssetId);
  const [selectedCameraId, setSelectedCameraId] = useState(initialScope.cameraId);

  const availableAssets = useMemo(() => {
    const camera = catalog.cameras.find(c => c.camera_id === selectedCameraId);
    if (!camera) return [];
    return camera.asset_ids
      .map(id => catalog.assets.find(a => a.asset_id === id))
      .filter((a): a is NonNullable<typeof a> => Boolean(a));
  }, [catalog.cameras, catalog.assets, selectedCameraId]);

  const [selectedAssetId, setSelectedAssetId] = useState(initialScope.assetId);

  const selectedAsset = useMemo(
    () => availableAssets.find(a => a.asset_id === selectedAssetId),
    [availableAssets, selectedAssetId]
  );

  const selectedCamera = useMemo(
    () => catalog.cameras.find(c => c.camera_id === selectedCameraId),
    [catalog.cameras, selectedCameraId]
  );

  const maxDurationMs = selectedAsset?.duration_ms;
  const initialDuration = catalog.assets.find(asset => asset.asset_id === initialScope.assetId)?.duration_ms;
  const initialEnd = Math.min(initialEndMs, initialStartMs + 600_000, initialDuration ?? Infinity);

  const [startTimeStr, setStartTimeStr] = useState(formatTimeMs(initialStartMs));
  const [endTimeStr, setEndTimeStr] = useState(formatTimeMs(initialEnd));
  const [reason, setReason] = useState('');
  const [caseReference, setCaseReference] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [createdRequest, setCreatedRequest] = useState<AccessRequest | null>(null);

  const dialogRef = useRef<HTMLElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const submittingRef = useRef(false);
  const wasOpenRef = useRef(false);
  const onCloseRef = useRef(onClose);

  useEffect(() => { onCloseRef.current = onClose; }, [onClose]);

  // Initialize on opening; catalog polling must not overwrite a draft.
  useEffect(() => {
    const opening = isOpen && !wasOpenRef.current;
    wasOpenRef.current = isOpen;
    if (opening) {
      setSelectedCameraId(initialScope.cameraId);
      setSelectedAssetId(initialScope.assetId);
      setStartTimeStr(formatTimeMs(initialStartMs));
      setEndTimeStr(formatTimeMs(initialEnd));
      setReason('');
      setCaseReference('');
      setError('');
      setCreatedRequest(null);
    }
  }, [isOpen, initialScope.cameraId, initialScope.assetId, initialStartMs, initialEnd]);

  // Trap focus & escape key
  useEffect(() => {
    if (!isOpen) return;
    closeRef.current?.focus();

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        if (!submittingRef.current) onCloseRef.current();
      }
      if (event.key === 'Tab') {
        const dialog = dialogRef.current;
        if (!dialog) return;
        const focusable = Array.from(
          dialog.querySelectorAll<HTMLElement>(
            'button:not([disabled]),a[href],input:not([disabled]),select:not([disabled]),textarea:not([disabled])'
          )
        ).filter(el => el.offsetParent !== null);
        if (!focusable.length) return;
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (event.shiftKey && document.activeElement === first) {
          event.preventDefault();
          last.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first.focus();
        }
      }
    };

    document.addEventListener('keydown', handleKeyDown);
    return () => document.removeEventListener('keydown', handleKeyDown);
  }, [isOpen]);

  if (!isOpen) return null;

  const parsedStart = parseTimeToMs(startTimeStr);
  const parsedEnd = parseTimeToMs(endTimeStr);
  const startMs = parsedStart ?? 0;
  const endMs = parsedEnd ?? 0;
  const durationMs = endMs - startMs;
  const isTimeValid = validAccessInterval(parsedStart, parsedEnd) && (maxDurationMs == null || startMs < maxDurationMs);
  const isReasonValid = reason.trim().length >= 15;
  const canSubmit = isTimeValid && isReasonValid && Boolean(selectedCamera) && Boolean(selectedAsset) && !busy;

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (!canSubmit || submittingRef.current) return;

    submittingRef.current = true;
    setBusy(true);
    setError('');

    try {
      const requestEndMs = maxDurationMs != null ? Math.min(endMs, maxDurationMs) : endMs;
      const res = await sendAccessRequest({
        camera_id: selectedCameraId,
        asset_id: selectedAssetId,
        start_ms: startMs,
        end_ms: requestEndMs,
        reason: reason.trim(),
        case_reference: caseReference.trim() || undefined,
      });
      setCreatedRequest(res);
      onSuccess?.(res);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : String(problem));
    } finally {
      submittingRef.current = false;
      setBusy(false);
    }
  };

  const handleAdjustDuration = (extraSec: number) => {
    const baseSec = Math.max(0, Math.floor((parsedStart ?? 0) / 1000));
    const newEndSec = baseSec + extraSec;
    const sec = newEndSec % 60;
    const totalMin = Math.floor(newEndSec / 60);
    if (totalMin >= 60) {
      const hr = Math.floor(totalMin / 60);
      const min = totalMin % 60;
      setEndTimeStr(`${String(hr).padStart(2, '0')}:${String(min).padStart(2, '0')}:${String(sec).padStart(2, '0')}`);
    } else {
      setEndTimeStr(`${String(totalMin).padStart(2, '0')}:${String(sec).padStart(2, '0')}`);
    }
  };

  const displayName = selectedCamera?.name || cameraName || selectedCameraId;

  return createPortal(
    <div
      className="modal-backdrop access-modal-backdrop"
      onMouseDown={e => {
        if (e.target === e.currentTarget && !busy) onClose();
      }}
    >
      <section
        ref={dialogRef}
        className="access-request-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="access-request-title"
        tabIndex={-1}
      >
        <header className="access-modal-header">
          <div className="access-modal-header-icon" aria-hidden="true">
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
            </svg>
          </div>
          <div className="access-modal-header-text">
            <h2 id="access-request-title">
              {vi ? 'Yêu cầu truy cập nhạy cảm' : 'Sensitive Access Request'}
            </h2>
            <p>
              {vi
                ? 'Yêu cầu quyền xem video không che mờ (khuôn mặt, biển số) phục vụ công tác điều tra, xác minh.'
                : 'Request permission to view unblurred footage for official investigation purposes.'}
            </p>
          </div>
          <button
            ref={closeRef}
            type="button"
            className="access-modal-close"
            onClick={onClose}
            aria-label={vi ? 'Đóng' : 'Close'}
            disabled={busy}
          >
            ×
          </button>
        </header>

        {createdRequest ? (
          <div className="access-modal-success">
            <div className="access-success-icon" aria-hidden="true">
              <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="var(--accent)" strokeWidth="2.2">
                <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14" />
                <polyline points="22 4 12 14.01 9 11.01" />
              </svg>
            </div>
            <h3>{vi ? 'Đã gửi yêu cầu thành công!' : 'Request submitted successfully!'}</h3>
            <p>
              {vi
                ? `Yêu cầu mã #${createdRequest.id.slice(0, 8)} đã được chuyển đến ban quản trị xét duyệt. Bạn có thể theo dõi tiến độ và nhận quyền xem clip gốc tại trung tâm yêu cầu.`
                : `Request #${createdRequest.id.slice(0, 8)} has been routed to administrators for review. You can track its status in the Request Center.`}
            </p>

            <div className="access-summary-badge">
              <strong>{displayName}</strong>
              <span> · </span>
              <code>
                {formatTimeMs(createdRequest.start_ms)} – {formatTimeMs(createdRequest.end_ms)}
              </code>
            </div>

            <div className="access-success-actions">
              <button
                type="button"
                className="primary-button"
                onClick={() => {
                  onClose();
                  navigateTo('/app/requests');
                }}
              >
                {vi ? 'Xem tại Yêu cầu của tôi' : 'View in My Requests'}
              </button>
              <button type="button" className="secondary-button" onClick={onClose}>
                {vi ? 'Hoàn tất' : 'Done'}
              </button>
            </div>
          </div>
        ) : (
          <form className="access-modal-form" onSubmit={handleSubmit}>
            <fieldset disabled={busy} style={{ border: 0, padding: 0, margin: 0, display: 'contents' }}>
            {error && (
              <div className="access-modal-alert is-error" role="alert">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <circle cx="12" cy="12" r="10" />
                  <line x1="12" y1="8" x2="12" y2="12" />
                  <line x1="12" y1="16" x2="12.01" y2="16" />
                </svg>
                <span>{error}</span>
              </div>
            )}

            {/* Scope card */}
            <div className="access-scope-card">
              {initialThumbnail && (
                <div className="access-scope-thumb">
                  <img src={initialThumbnail} alt="Thumbnail đối tượng" />
                </div>
              )}
              <div className="access-scope-info">
                <span className="access-scope-tag">{vi ? 'Phạm vi trích xuất' : 'Requested Scope'}</span>
                <strong className="access-scope-cam">{displayName}</strong>
                <span className="access-scope-sub">
                  {selectedAsset ? selectedAsset.title : (vi ? 'Chưa chọn video' : 'No asset selected')}
                </span>
              </div>
            </div>

            {/* Camera & Asset Selector if not locked */}
            <div className="access-form-grid">
              <label className="access-form-field">
                <span>{vi ? 'Camera giám sát' : 'Security Camera'}</span>
                <select
                  value={selectedCameraId}
                  onChange={e => {
                    const camera = catalog.cameras.find(item => item.camera_id === e.target.value);
                    setSelectedCameraId(e.target.value);
                    setSelectedAssetId(camera?.asset_ids[0] ?? '');
                  }}
                  disabled={Boolean(initialCameraId)}
                >
                  {!selectedCamera && <option value="">{vi ? 'Chọn camera' : 'Select camera'}</option>}
                  {catalog.cameras.map(c => (
                    <option key={c.camera_id} value={c.camera_id}>
                      {c.name} ({c.asset_ids.length} video)
                    </option>
                  ))}
                </select>
              </label>

              <label className="access-form-field">
                <span>{vi ? 'Tệp video nguồn' : 'Source Video'}</span>
                <select
                  value={selectedAssetId}
                  onChange={e => setSelectedAssetId(e.target.value)}
                  disabled={availableAssets.length === 0 || (availableAssets.length === 1 && Boolean(selectedAsset))}
                >
                  {!selectedAsset && availableAssets.length > 0 && <option value="">{vi ? 'Chọn lại video nguồn' : 'Select source video'}</option>}
                  {availableAssets.length === 0 ? (
                    <option value="">{vi ? '(Camera chưa có video)' : '(No videos)'}</option>
                  ) : (
                    availableAssets.map(a => (
                      <option key={a.asset_id} value={a.asset_id}>
                        {a.title} ({formatTimeMs(a.duration_ms ?? 0)})
                      </option>
                    ))
                  )}
                </select>
              </label>
            </div>

            {/* Time interval selection */}
            <div className="access-time-row">
              <label className="access-form-field">
                <span>{vi ? 'Thời điểm bắt đầu (mm:ss)' : 'Start Time (mm:ss)'}</span>
                <input
                  type="text"
                  required
                  placeholder="00:00"
                  value={startTimeStr}
                  onChange={e => setStartTimeStr(e.target.value)}
                />
              </label>

              <label className="access-form-field">
                <span>{vi ? 'Thời điểm kết thúc (mm:ss)' : 'End Time (mm:ss)'}</span>
                <input
                  type="text"
                  required
                  placeholder="00:20"
                  value={endTimeStr}
                  onChange={e => setEndTimeStr(e.target.value)}
                />
              </label>

              <div className="access-time-helpers">
                <span className="access-helper-label">{vi ? 'Khoảng nhanh:' : 'Quick:'}</span>
                <button type="button" className="access-chip-btn" onClick={() => handleAdjustDuration(30)}>
                  +30s
                </button>
                <button type="button" className="access-chip-btn" onClick={() => handleAdjustDuration(60)}>
                  +1m
                </button>
                <button type="button" className="access-chip-btn" onClick={() => handleAdjustDuration(120)}>
                  +2m
                </button>
                <button type="button" className="access-chip-btn" onClick={() => handleAdjustDuration(300)}>
                  +5m
                </button>
              </div>
            </div>

            {/* Time duration note */}
            <div className="access-duration-info">
              {parsedStart === null || parsedEnd === null ? (
                <span className="access-duration-err">{vi ? 'Thời gian không hợp lệ. Nhập mm:ss hoặc hh:mm:ss (có thể thêm .sss).' : 'Enter mm:ss or hh:mm:ss (optional .sss).'}</span>
              ) : endMs <= startMs ? (
                <span className="access-duration-err">
                  ⚠️ {vi ? 'Thời điểm kết thúc phải lớn hơn thời điểm bắt đầu.' : 'End time must be after start time.'}
                </span>
              ) : durationMs > 600_000 ? (
                <span className="access-duration-err">
                  ⚠️ {vi ? 'Khoảng thời gian không được vượt quá 10 phút (tối đa 600s).' : 'Duration cannot exceed 10 minutes.'}
                </span>
              ) : maxDurationMs != null && startMs >= maxDurationMs ? (
                <span className="access-duration-err">
                  ⚠️ {vi ? `Thời điểm bắt đầu vượt quá độ dài video (${formatTimeMs(maxDurationMs)}).` : `Start time exceeds video duration (${formatTimeMs(maxDurationMs)}).`}
                </span>
              ) : maxDurationMs != null && endMs > maxDurationMs ? (
                <span className="access-duration-ok">
                  ⏱ {vi ? `Độ dài đoạn trích xuất: ${Math.round(durationMs / 1000)} giây (video dài ${formatTimeMs(maxDurationMs)}, sẽ lấy đến hết video)` : `Clip duration: ${Math.round(durationMs / 1000)}s (video is ${formatTimeMs(maxDurationMs)}, will clip to end of video)`}
                </span>
              ) : (
                <span className="access-duration-ok">
                  ⏱ {vi ? `Độ dài đoạn trích xuất: ${Math.round(durationMs / 1000)} giây (tối đa 10 phút)` : `Clip duration: ${Math.round(durationMs / 1000)}s (max 10m)`}
                </span>
              )}
            </div>

            {/* Reason */}
            <label className="access-form-field">
              <div className="access-field-header">
                <span>{vi ? 'Lý do yêu cầu truy cập nhạy cảm *' : 'Reason for Access Request *'}</span>
                <span className={`access-char-count ${reason.trim().length >= 15 ? 'is-valid' : ''}`}>
                  {reason.trim().length}/2000 {vi ? '(tối thiểu 15 ký tự)' : '(min 15 chars)'}
                </span>
              </div>
              <textarea
                required
                rows={3}
                minLength={15}
                maxLength={2000}
                placeholder={
                  vi
                    ? 'Mô tả cụ thể mục đích nghiệp vụ, tình huống điều tra xác minh hoặc đặc điểm đối tượng cần nhận dạng không che mờ...'
                    : 'Detail the operational purpose or investigative rationale for viewing unblurred faces or plates...'
                }
                value={reason}
                onChange={e => setReason(e.target.value)}
              />
            </label>

            {/* Case Reference */}
            <label className="access-form-field">
              <span>{vi ? 'Mã vụ việc / Số quyết định nghiệp vụ (nếu có)' : 'Case Reference (optional)'}</span>
              <input
                type="text"
                maxLength={100}
                placeholder={vi ? 'Ví dụ: HS-2026-089, QĐ-114/XMV...' : 'e.g. CASE-2026-042'}
                value={caseReference}
                onChange={e => setCaseReference(e.target.value)}
              />
            </label>

            <footer className="access-modal-footer">
              <button
                type="button"
                className="secondary-button"
                onClick={onClose}
                disabled={busy}
              >
                {vi ? 'Hủy' : 'Cancel'}
              </button>
              <button
                type="submit"
                className="primary-button"
                disabled={!canSubmit}
              >
                {busy ? (vi ? 'Đang gửi…' : 'Submitting…') : (vi ? 'Gửi yêu cầu phê duyệt' : 'Submit Request')}
              </button>
            </footer>
            </fieldset>
          </form>
        )}
      </section>
    </div>,
    document.body
  );
}
