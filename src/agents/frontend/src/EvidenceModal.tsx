import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import { createPortal } from 'react-dom';
import type { WorkspaceMatch } from './api';
import { sendAccessRequest, videoUrl } from './api';
import EvidencePlayer from './EvidencePlayer';
import { useI18n } from './locale';
import { objectLabel, vehicleFieldLabel, vehicleValueLabel } from './objectPresentation';
import { accessScopeForMatch, validAccessInterval } from './accessRequest';

type Props = { matches: WorkspaceMatch[]; cameraLabel: string; onClose: () => void };
const clock = (ms: number) => {
  const seconds = Math.floor(ms / 1000);
  return `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}.${String(ms % 1000).padStart(3, '0')}`;
};

export default function EvidenceModal({ matches, cameraLabel, onClose }: Props) {
  const { t, locale } = useI18n();
  const match = matches[0];
  const record = match.record;
  const startMs = Math.min(...matches.map(item => item.record.start_ms));
  const endMs = Math.max(...matches.map(item => item.record.end_ms));
  const evidence = record.evidence.find(item => item.sample_id === match.preview_sample_id) ?? record.evidence[0];
  const sampleId = evidence?.sample_id ?? '';
  const closeRef = useRef<HTMLButtonElement>(null);
  const dialogRef = useRef<HTMLElement>(null);
  const restore = useRef<HTMLElement | null>(null);
  const media = match.sample_media.find(item => item.sample_id === sampleId) ?? match.sample_media[0];
  const video = useMemo(() => {
    if (record.video_id?.startsWith('asset-')) {
      return `/api/v1/workspace/assets/${encodeURIComponent(record.video_id)}/media`;
    }
    return videoUrl(record.camera_id, record.video_id);
  }, [record.camera_id, record.video_id]);
  const [requestOpen, setRequestOpen] = useState(false);
  const [reason, setReason] = useState('');
  const [caseReference, setCaseReference] = useState('');
  const [requestBusy, setRequestBusy] = useState(false);
  const [requestMessage, setRequestMessage] = useState('');
  const submittingRef = useRef(false);
  const onCloseRef = useRef(onClose);
  useEffect(() => { onCloseRef.current = onClose; }, [onClose]);
  const scope = accessScopeForMatch(match);
  const canRequest = Boolean(scope.assetId && scope.cameraId) && matches.every(item =>
    item.record.video_id === record.video_id && item.record.camera_id === record.camera_id);
  const validRequest = validAccessInterval(startMs, endMs) && reason.trim().length >= 15;
  const submitRequest = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!canRequest || !validRequest || submittingRef.current) return;
    submittingRef.current = true;
    setRequestBusy(true); setRequestMessage('');
    try {
      await sendAccessRequest({camera_id:scope.cameraId,asset_id:scope.assetId,start_ms:startMs,end_ms:endMs,reason:reason.trim(),case_reference:caseReference.trim()});
      setRequestMessage(locale === 'vi' ? 'Đã gửi yêu cầu. Bạn có thể theo dõi tại Yêu cầu của tôi.' : 'Request sent. Track it in My requests.');
      setRequestOpen(false);
    } catch (problem) {
      setRequestMessage(problem instanceof Error ? problem.message : String(problem));
    } finally { submittingRef.current = false; setRequestBusy(false); }
  };

  useEffect(() => {
    restore.current = document.activeElement as HTMLElement | null;
    closeRef.current?.focus();
    const handle = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        event.stopPropagation();
        if (!submittingRef.current) onCloseRef.current();
      }
      if (event.key === 'Tab') {
        const dialog = dialogRef.current;
        if (!dialog) return;
        const focusable = Array.from(dialog.querySelectorAll<HTMLElement>('button:not([disabled]),a[href],input:not([disabled]),select:not([disabled]),textarea:not([disabled]),video[controls],[tabindex]:not([tabindex="-1"])')).filter(element => element.offsetParent !== null);
        if (!focusable.length) {
          event.preventDefault();
          closeRef.current?.focus();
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
      }
    };
    document.addEventListener('keydown', handle);
    return () => {
      document.removeEventListener('keydown', handle);
      if (restore.current?.isConnected) restore.current.focus();
    };
  }, []);

  if (!evidence) return null;

  return createPortal(
    <div className="modal-backdrop" onMouseDown={event => { if (event.target === event.currentTarget && !submittingRef.current) onClose(); }}>
      <section ref={dialogRef} className="evidence-modal" role="dialog" aria-modal="true" aria-labelledby="evidence-title" aria-describedby="evidence-description" tabIndex={-1}>
        <header className="modal-header">
          <div>
            <p className="eyebrow">{t('evidenceTitle')}</p>
            <h2 id="evidence-title">{cameraLabel}</h2>
            <p id="evidence-description">{t('evidenceAppearanceRange', { start: clock(startMs), end: clock(endMs) })}</p>
          </div>
          <button ref={closeRef} className="icon-close" onClick={onClose} disabled={requestBusy} aria-label={t('evidenceClose')}>×</button>
        </header>
        <div className="evidence-content">
          <EvidencePlayer video={video} evidence={evidence} media={media} trackId={matches.length === 1 ? record.track_id : undefined} startMs={startMs} endMs={endMs} />
          <aside className="evidence-side">
            <section className="person-crop-card">
              <div style={{ display: 'flex', justifyContent: 'space-between', width: '100%', alignItems: 'center', marginBottom: '8px' }}>
                <strong style={{ fontSize: '12px', color: 'var(--accent)' }}>{t('evidenceSubjectFrame')}</strong>
                <span style={{ fontSize: '10px', color: 'var(--text-dim)' }}>{record.object_type === 'vehicle' ? objectLabel(record.object_class, locale) : t('evidenceOnlyPerson')}</span>
              </div>
              <div className="person-crop-box">
                {media?.available ? <img src={media.url} alt={t('evidenceFrameImageAlt')} /> : <span>{t('searchImageUnavailable')}</span>}
              </div>
              <p className="person-crop-hint">{record.object_type === 'vehicle' ? objectLabel(record.object_class, locale) : t('evidenceFullBody')}</p>
            </section>
            <section className="attribute-box">
              <p className="description-box">{record.description?.text ?? t('evidenceNoDescription')}</p>
              {record.object_type === 'vehicle' && record.vehicle_attributes ? <dl>
                {Object.entries(record.vehicle_attributes).map(([field, observation]) => <div key={field}>
                  <dt>{vehicleFieldLabel(field, locale)}</dt>
                  <dd>{vehicleValueLabel(observation.value, locale, field)}</dd>
                </div>)}
              </dl> : null}
            </section>
          </aside>
        </div>
        {canRequest && <section className="evidence-access-request" aria-label={locale === 'vi' ? 'Yêu cầu truy cập nhạy cảm' : 'Sensitive access request'}>
          <button type="button" className="secondary-button" disabled={requestBusy} aria-expanded={requestOpen} onClick={() => setRequestOpen(value => !value)}>{locale === 'vi' ? 'Yêu cầu truy cập nhạy cảm' : 'Request sensitive access'}</button>
          {requestOpen && <form onSubmit={event => void submitRequest(event)}>
            <fieldset disabled={requestBusy} style={{ border: 0, padding: 0, margin: 0, display: 'contents' }}>
            <p>{locale === 'vi' ? `Phạm vi: ${cameraLabel}, ${clock(startMs)}–${clock(endMs)}. Quyền sẽ được quản trị xét duyệt.` : `Scope: ${cameraLabel}, ${clock(startMs)}–${clock(endMs)}. An administrator will review it.`}</p>
            <label>{locale === 'vi' ? 'Lý do yêu cầu' : 'Reason'}<textarea required minLength={15} maxLength={2000} value={reason} onChange={event => setReason(event.target.value)} /></label>
            <label>{locale === 'vi' ? 'Mã vụ việc (nếu có)' : 'Case reference (optional)'}<input maxLength={100} value={caseReference} onChange={event => setCaseReference(event.target.value)} /></label>
            {!validAccessInterval(startMs, endMs) && <p role="alert">{locale === 'vi' ? 'Khoảng yêu cầu phải lớn hơn 0 và không quá 10 phút. Hãy tạo yêu cầu tại mục Yêu cầu của tôi để chọn lại thời gian.' : 'The interval must be positive and at most 10 minutes. Use My Requests to select a different interval.'}</p>}
            <button type="submit" className="primary-button" disabled={requestBusy || !validRequest}>{requestBusy ? (locale === 'vi' ? 'Đang gửi…' : 'Sending…') : (locale === 'vi' ? 'Gửi yêu cầu' : 'Send request')}</button>
            </fieldset>
          </form>}
          {requestMessage && <p role="status">{requestMessage}</p>}
        </section>}
        <footer className="modal-footer">
          <button className="primary-button" onClick={onClose} disabled={requestBusy}>{t('evidenceCloseAction')}</button>
        </footer>
      </section>
    </div>,
    document.body,
  );
}
