import { useEffect, useRef, useState } from 'react';
import { resumeWorkspaceAsset, type ProcessingProgress, type ProcessingStage, type ProcessingStageId, type WorkspaceAsset, type WorkspaceCatalog } from './api';
import { formatDuration, formatFileSize, type UploadQueueItem } from './VideoImport';
import { useI18n } from './locale';
import ProcessingWorkflow from './ProcessingWorkflow';
import { PROCESSING_LABELS as LABELS, PROCESSING_STAGES as STAGES } from './processingStages';
import './processingJobs.css';

export { stageResults } from './processingStages';

type Row = { id: string; title: string; asset?: WorkspaceAsset; upload?: UploadQueueItem; progress?: ProcessingProgress };

// The first progress API exposed combined attributes/evidence/index stages.
// Normalize those records so older uploads render in the new branched workflow.
function normalizeStages(stages: ProcessingStage[]): ProcessingStage[] {
  const result: ProcessingStage[] = [];
  for (const stage of stages) {
    const id = stage.id as string;
    const branchIds = id === 'attributes' ? ['person_attributes', 'vehicle_attributes']
      : id === 'evidence' ? ['person_evidence', 'vehicle_evidence']
        : id === 'index' ? ['person_index', 'vehicle_index'] : [id];
    for (const nextId of branchIds) result.push({ ...stage, id: nextId as ProcessingStageId, branch: nextId.startsWith('person_') ? 'person' : nextId.startsWith('vehicle_') ? 'vehicle' : stage.branch });
  }
  return result;
}

function localStages(item: UploadQueueItem): ProcessingStage[] {
  const uploaded = item.state === 'preparing' || item.state === 'done';
  const failed = ['failed', 'invalid', 'cancelled'].includes(item.state);
  return STAGES.map<ProcessingStage>(id => {
    const metrics: ProcessingStage['metrics'] = {};
    if (id === 'upload') { metrics.bytes = item.loaded; metrics.total_bytes = item.total; }
    return {
    id, status: id === 'upload' ? uploaded ? 'completed' : failed ? 'failed' : item.state === 'uploading' ? 'running' : 'pending'
      : id === 'prepare' && item.state === 'preparing' ? 'running' : id === 'prepare' && item.state === 'done' ? 'completed' : 'pending',
    percent: id === 'upload' ? uploaded ? 100 : Math.min(99, Math.round(item.loaded / Math.max(item.total, 1) * 100))
      : id === 'prepare' && item.state === 'preparing' ? null : id === 'prepare' && item.state === 'done' ? 100 : 0,
    metrics,
    error: id === 'upload' && failed ? { code: item.state, message: item.message || '' } : null,
    started_at: null, finished_at: null, attempt: 0,
    };
  });
}

export default function ProcessingJobs({ catalog, uploadQueue, canManage, onCatalog, onRefresh }: {
  catalog: WorkspaceCatalog; uploadQueue: UploadQueueItem[]; canManage: boolean;
  onCatalog: (catalog: WorkspaceCatalog) => void; onRefresh: () => void;
}) {
  const { locale } = useI18n();
  const vi = locale === 'vi';
  const [expanded, setExpanded] = useState<Set<string>>(() => new Set());
  const [filter, setFilter] = useState('all');
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<{ id: string; stage: ProcessingStageId; message: string } | null>(null);
  const request = useRef<AbortController | null>(null);
  useEffect(() => () => request.current?.abort(), []);

  const rows = new Map<string, Row>(catalog.assets.map(asset => [asset.asset_id,
    { id: asset.asset_id, title: asset.title, asset, progress: asset.processing_progress }]));
  for (const upload of catalog.uploads ?? []) if (!rows.has(upload.asset_id)) rows.set(upload.asset_id,
    { id: upload.asset_id, title: upload.title, progress: upload.processing_progress });
  for (const upload of uploadQueue) {
    const id = upload.assetId || `asset-${upload.id.replaceAll('-', '')}`;
    const row = rows.get(id);
    if (row) row.upload = upload;
    else rows.set(id, { id, title: upload.fileName, upload });
  }
  const stagesFor = (row: Row) => row.progress ? normalizeStages(row.progress.stages) : (row.upload ? localStages(row.upload) : STAGES.map(id => ({
    id, status: 'unknown' as const, percent: null, metrics: {}, error: null, started_at: null, finished_at: null, attempt: 0,
  })));
  const statusFor = (row: Row) => {
    const stages = stagesFor(row);
    if (row.asset?.processing_status === 'partial' && stages.some(stage => stage.status === 'failed') && !stages.some(stage => stage.status === 'running')) return 'partial';
    if (stages.some(stage => stage.status === 'failed') || row.asset?.processing_status === 'failed' || row.asset?.privacy_status === 'failed') return 'failed';
    if (stages.every(stage => stage.status === 'completed') || row.asset?.processing_status === 'indexed_mock' && row.asset.privacy_status === 'ready') return 'completed';
    if (stages.some(stage => stage.status === 'running')) return 'running';
    return 'pending';
  };
  const allRows = [...rows.values()];
  const visible = allRows.filter(row => filter === 'all' || statusFor(row) === filter
    || filter === 'failed' && statusFor(row) === 'partial'
    || filter === 'running' && stagesFor(row).some(stage => stage.status === 'running'));
  const resume = async (id: string, stage: ProcessingStageId) => {
    if (request.current) return;
    const controller = new AbortController();
    request.current = controller;
    setBusy(id);
    setError(null);
    try { onCatalog(await resumeWorkspaceAsset(id, stage, controller.signal)); onRefresh(); }
    catch (problem) { if (!controller.signal.aborted) setError({ id, stage, message: problem instanceof Error ? problem.message : String(problem) }); }
    finally { if (!controller.signal.aborted) setBusy(null); request.current = null; }
  };

  return <section className="workspace-view processing-jobs">
    <div className="workspace-heading"><div><h1>{vi ? 'Tiến trình xử lý video' : 'Video processing'}</h1></div>
      <button type="button" className="secondary-button" onClick={onRefresh}>{vi ? 'Cập nhật' : 'Refresh'}</button></div>
    <div className="processing-summary"><span>{allRows.length} {vi ? 'video' : 'videos'}</span>
      <span className="is-completed">{allRows.filter(row => statusFor(row) === 'completed').length} {vi ? 'hoàn thành' : 'completed'}</span>
      <span className="is-partial">{allRows.filter(row => statusFor(row) === 'partial').length} {vi ? 'hoàn thành một phần' : 'partially completed'}</span>
      <span className="is-running">{allRows.filter(row => stagesFor(row).some(stage => stage.status === 'running')).length} {vi ? 'đang xử lý' : 'running'}</span>
      <span className="is-failed">{allRows.filter(row => ['failed', 'partial'].includes(statusFor(row))).length} {vi ? 'có lỗi' : 'failed'}</span>
      <label>{vi ? 'Lọc trạng thái' : 'Filter status'}<select value={filter} onChange={event => setFilter(event.target.value)}>
        {[['all', vi ? 'Tất cả' : 'All'], ['pending', vi ? 'Đang chờ' : 'Queued'], ['running', vi ? 'Đang xử lý' : 'Running'], ['failed', vi ? 'Có lỗi' : 'Failed'], ['partial', vi ? 'Hoàn thành một phần' : 'Partially completed'], ['completed', vi ? 'Hoàn thành' : 'Completed']].map(([value, label]) => <option key={value} value={value}>{label}</option>)}</select></label>
    </div>
    {allRows.length === 0 ? <div className="workspace-empty-state"><h2>{vi ? 'Chưa có video' : 'No videos yet'}</h2><p>{vi ? 'Tải lên video từ kho video để xem tiến trình xử lý.' : 'Upload videos from the Video Library to view processing progress.'}</p></div>
      : visible.length === 0 ? <p role="status">{vi ? 'Không có video ở trạng thái này.' : 'No videos with this status.'}</p>
        : <ul className="processing-video-list">{visible.map(row => {
          const stages = stagesFor(row);
          const state = statusFor(row);
          const active = stages.find(stage => stage.status === 'failed') ?? stages.find(stage => stage.status === 'running');
          const width = row.asset?.width ?? row.upload?.width;
          const height = row.asset?.height ?? row.upload?.height;
          const duration = row.asset?.duration_ms ?? row.upload?.durationMs;
          const open = expanded.has(row.id);
          return <li key={row.id} className={`processing-video-row is-${state}`}>
            <button type="button" className="processing-video-toggle" aria-expanded={open} aria-controls={`details-${row.id}`} onClick={() => setExpanded(current => {
              const next = new Set(current);
              if (next.has(row.id)) next.delete(row.id); else next.add(row.id);
              return next;
            })}>
              <span className="processing-video-symbol" aria-hidden="true">▣</span><span className="processing-video-title"><strong>{row.title}</strong>
                <small>{width && height ? `${width} × ${height} px` : (vi ? 'Đang đọc thông tin video' : 'Reading video metadata')}{duration ? ` · ${formatDuration(duration)}` : ''}{row.upload ? ` · ${formatFileSize(row.upload.fileSize)}` : ''}</small></span>
              <span className={`processing-row-status is-${state}`}>{state === 'partial' ? (vi ? 'Hoàn thành một phần · Có nhánh lỗi' : 'Partially completed · Branch failed') : active ? `${LABELS[active.id][vi ? 0 : 1]}${active.percent !== null ? ` · ${active.percent}%` : ''}` : state === 'completed' ? (vi ? 'Hoàn thành' : 'Completed') : (vi ? 'Chờ xử lý' : 'Queued')}</span>
              <span aria-hidden="true">{open ? '⌃' : '⌄'}</span>
            </button>
            {open && <div className="processing-details" id={`details-${row.id}`}>
              {row.progress?.updated_at && <div className="processing-detail-note"><small>{vi ? 'Cập nhật' : 'Updated'} {new Date(row.progress.updated_at).toLocaleTimeString(vi ? 'vi-VN' : 'en-US')}</small></div>}
              <ProcessingWorkflow title={row.title} stages={stages} vi={vi} canManage={canManage} busy={busy !== null} resumeError={error?.id === row.id ? error : null}
                onResume={id => void resume(row.id, id)} />
              {row.progress?.measured === false && <p>{vi ? 'Video này được xử lý trước khi có đo tiến độ từng bước. Không có phần trăm lịch sử để hiển thị.' : 'This video predates stage instrumentation. Historical percentages are unavailable.'}</p>}
              {row.asset?.processing_status === 'failed' && !stages.some(stage => stage.status === 'failed') && <div className="processing-stage-error" role="alert"><p>{row.asset.processing_error}</p>{canManage && <button type="button" disabled={busy !== null} onClick={() => void resume(row.id, 'tracking')}>{vi ? 'Tiếp tục xử lý' : 'Resume processing'}</button>}</div>}
              {error?.id === row.id && <p className="processing-stage-error" role="alert">{error.message}</p>}
            </div>}
          </li>;
        })}</ul>}
  </section>;
}
