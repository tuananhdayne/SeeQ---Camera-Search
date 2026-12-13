import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState, type PointerEvent, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import type { ProcessingStage, ProcessingStageId } from './api';
import { PROCESSING_LABELS, PROCESSING_STAGES, STAGE_DEPENDENCIES, STAGE_DESCRIPTIONS, stagePercent, stageResults, stageStateLabel } from './processingStages';

type IconName = 'upload' | 'film' | 'scan' | 'image' | 'person' | 'vehicle' | 'shield' | 'database' | 'workflow' | 'plus' | 'minus' | 'fit' | 'close' | 'arrow';

const ICON_PATHS: Record<IconName, ReactNode> = {
    upload: <><path d="M12 16V4m-4 4 4-4 4 4"/><path d="M4 15v5h16v-5"/></>,
    film: <><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 4v16M17 4v16M3 9h4m-4 6h4m10-6h4m-4 6h4m-10-5 4 3-4 3z"/></>,
    scan: <><path d="M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5"/><circle cx="12" cy="10" r="3"/><path d="M7 18c0-4 10-4 10 0"/></>,
    image: <><rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="8" cy="9" r="1.5"/><path d="m3 17 5-5 4 4 4-7 5 7"/></>,
    person: <><circle cx="12" cy="7" r="3"/><path d="M5 21v-3c0-7 14-7 14 0v3M8 18v3m8-3v3"/></>,
    vehicle: <><path d="m5 8 2-4h10l2 4m-16 2h18v8H3zm3 8v3m12-3v3M3 10l2-2h14l2 2"/><path d="M6 14h2m8 0h2"/></>,
    shield: <><path d="M12 3 3 6v6c0 6 9 9 9 9s9-3 9-9V6z"/><path d="m8 12 3 3 5-6"/></>,
    database: <><ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 4 16 4 16 0V5M4 12c0 4 16 4 16 0"/></>,
    workflow: <><rect x="2" y="9" width="5" height="6" rx="1"/><rect x="17" y="2" width="5" height="6" rx="1"/><rect x="17" y="16" width="5" height="6" rx="1"/><path d="M7 12h5V5h5m-5 7v7h5"/></>,
    plus: <path d="M12 5v14M5 12h14"/>, minus: <path d="M5 12h14"/>,
    fit: <><path d="M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5"/><rect x="8" y="8" width="8" height="8" rx="1"/></>,
    close: <path d="m6 6 12 12M6 18 18 6"/>, arrow: <path d="M4 12h16m-6-6 6 6-6 6"/>,
};

function WorkflowIcon({ name }: { name: IconName }) {
  return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{ICON_PATHS[name]}</svg>;
}

const NODE_WIDTH = 160;
const NODE_HEIGHT = 136;
const GRAPH_WIDTH = 1280;
const GRAPH_HEIGHT = 506;
const MIN_ZOOM = 0.2;
const MAX_ZOOM = 1.8;
type View = { x: number; y: number; scale: number };
type NodeMeta = { x: number; y: number; icon: IconName; label: [string, string]; hint: [string, string]; kind: 'shared' | 'person' | 'vehicle' | 'privacy' };
const NODES: Record<ProcessingStageId, NodeMeta> = {
  upload: { x: 40, y: 238, icon: 'upload', label: ['Nhận video', 'Upload video'], hint: ['File nguồn', 'Source file'], kind: 'shared' },
  prepare: { x: 216, y: 238, icon: 'film', label: ['Chuẩn hóa', 'Prepare video'], hint: ['Video', 'Video'], kind: 'shared' },
  tracking: { x: 392, y: 238, icon: 'scan', label: ['Tracking', 'Tracking'], hint: ['YOLO + ReID', 'YOLO + ReID'], kind: 'shared' },
  selection: { x: 568, y: 238, icon: 'image', label: ['Chọn ảnh', 'Select images'], hint: ['Ảnh rõ nhất', 'Best images'], kind: 'shared' },
  privacy: { x: 392, y: 48, icon: 'shield', label: ['Làm mờ video', 'Blur video'], hint: ['Đầu/mặt · Biển số', 'Head/face · Plates'], kind: 'privacy' },
  person_attributes: { x: 744, y: 140, icon: 'person', label: ['Mô tả người', 'Describe people'], hint: ['VLM', 'VLM'], kind: 'person' },
  person_evidence: { x: 920, y: 140, icon: 'shield', label: ['Ảnh an toàn', 'Safe evidence'], hint: ['Người', 'People'], kind: 'person' },
  person_index: { x: 1096, y: 140, icon: 'database', label: ['Lập chỉ mục', 'Search index'], hint: ['Người', 'People'], kind: 'person' },
  vehicle_attributes: { x: 744, y: 336, icon: 'vehicle', label: ['Màu xe', 'Vehicle color'], hint: ['Intel 0042', 'Intel 0042'], kind: 'vehicle' },
  vehicle_evidence: { x: 920, y: 336, icon: 'shield', label: ['Ảnh an toàn', 'Safe evidence'], hint: ['Phương tiện', 'Vehicles'], kind: 'vehicle' },
  vehicle_index: { x: 1096, y: 336, icon: 'database', label: ['Lập chỉ mục', 'Search index'], hint: ['Phương tiện', 'Vehicles'], kind: 'vehicle' },
};
const EDGES = PROCESSING_STAGES.flatMap(target => STAGE_DEPENDENCIES[target].map(source => ({ source, target })));

function edgePath(source: ProcessingStageId, target: ProcessingStageId): string {
  const a = NODES[source];
  const b = NODES[target];
  const x1 = a.x + NODE_WIDTH;
  const y1 = a.y + NODE_HEIGHT / 2;
  const x2 = b.x;
  const y2 = b.y + NODE_HEIGHT / 2;
  const bend = Math.max((x2 - x1) / 2, 8);
  return `M ${x1} ${y1} C ${x1 + bend} ${y1}, ${x2 - bend} ${y2}, ${x2} ${y2}`;
}

function zoomAt(view: View, scale: number, x: number, y: number): View {
  const next = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, scale));
  return { x: x - (x - view.x) * next / view.scale, y: y - (y - view.y) * next / view.scale, scale: next };
}

function StageInspector({ stage, stages, title, vi, canManage, busy, canResume, resumeError, id, opener, onClose, onSelect, onResume }: {
  stage: ProcessingStage; stages: ProcessingStage[]; title: string; vi: boolean; canManage: boolean; busy: boolean;
  canResume: boolean; resumeError?: string | null; id: string; opener: HTMLElement | null; onClose: () => void;
  onSelect: (id: ProcessingStageId) => void; onResume: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    const element = dialog.current;
    if (!element) return;
    element.showModal();
    return () => { element.close(); opener?.focus({ preventScroll: true }); };
  }, [opener]);
  useEffect(() => {
    heading.current?.closest('.workflow-inspector-body')?.scrollTo({ top: 0 });
    heading.current?.focus({ preventScroll: true });
  }, [stage.id]);
  const label = PROCESSING_LABELS[stage.id][vi ? 0 : 1];
  const results = stageResults(stage, vi);
  const dependencies = stage.depends_on ?? STAGE_DEPENDENCIES[stage.id];
  const next = EDGES.filter(edge => edge.source === stage.id).map(edge => edge.target);
  const duration = stage.started_at && stage.finished_at ? (Date.parse(stage.finished_at) - Date.parse(stage.started_at)) / 1000 : null;
  const timestamp = (value: string | null) => value ? new Date(value).toLocaleString(vi ? 'vi-VN' : 'en-US') : '—';
  const needsUpload = stage.id === 'upload' || stage.retryable === false;
  const relations = (ids: ProcessingStageId[]) => ids.map(key => {
    const item = stages.find(candidate => candidate.id === key);
    return <button type="button" key={key} className={`workflow-related-node is-${item?.status ?? 'unknown'}`} onClick={() => onSelect(key)}>
      <WorkflowIcon name={NODES[key].icon} /><span>{PROCESSING_LABELS[key][vi ? 0 : 1]}</span><WorkflowIcon name="arrow" />
    </button>;
  });
  return createPortal(<dialog ref={dialog} id={id} className="workflow-inspector" aria-labelledby={`${id}-title`}
    onCancel={event => { event.preventDefault(); onClose(); }}
    onClick={event => {
      if (event.target !== event.currentTarget) return;
      const box = event.currentTarget.getBoundingClientRect();
      if (event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom) onClose();
    }}>
    <div className="workflow-inspector-layout">
      <header className="workflow-inspector-header"><div><span>{vi ? 'CHI TIẾT NODE' : 'NODE DETAILS'}</span><p>{title}</p></div>
        <button type="button" className="workflow-tool" onClick={onClose} aria-label={vi ? 'Đóng chi tiết node' : 'Close node details'}><WorkflowIcon name="close" /></button></header>
      <div className="workflow-inspector-body">
        <div className={`workflow-inspector-title is-${stage.status}`}><span className={`workflow-node-icon kind-${NODES[stage.id].kind}`}><WorkflowIcon name={NODES[stage.id].icon} /></span>
          <div><h2 ref={heading} tabIndex={-1} id={`${id}-title`}>{label}</h2><span className={`workflow-status is-${stage.status}`}><i aria-hidden="true" />{stageStateLabel(stage.status, vi)}</span></div></div>
        <p className="workflow-description">{STAGE_DESCRIPTIONS[stage.id][vi ? 0 : 1]}</p>
        <section className={`workflow-detail-progress is-${stage.status}`} aria-label={vi ? 'Tiến độ thực tế' : 'Measured progress'}>
          <div><span>{vi ? 'Tiến độ' : 'Progress'}</span><strong>{stagePercent(stage, vi)}</strong></div>
          {stage.percent === null ? <div className="workflow-unknown-bar" aria-hidden="true" />
            : <progress max={100} value={stage.percent} aria-label={vi ? 'Phần trăm hoàn thành' : 'Completion percentage'} />}
          {stage.percent === null && <p>{vi ? 'Chưa có số liệu đo cho bước này.' : 'Measurements for this step are not yet available.'}</p>}
        </section>
        <section className="workflow-detail-section"><h3>{vi ? 'Số liệu & kết quả' : 'Metrics & results'}</h3>
          {results.length ? <ul className="workflow-detail-results">{results.map(result => <li key={result}><span aria-hidden="true">↳</span>{result}</li>)}</ul>
            : <p className="workflow-detail-empty">{vi ? 'Bước này chưa trả về số liệu.' : 'This step has not reported any measurements.'}</p>}
          {stage.metrics.empty_branch === true && <p className="workflow-detail-empty">{vi ? 'Không có đối tượng cần lập chỉ mục trong nhánh này.' : 'There are no objects to index in this branch.'}</p>}
        </section>
        <dl className="workflow-detail-times">
          <div><dt>{vi ? 'Bắt đầu' : 'Started'}</dt><dd>{timestamp(stage.started_at)}</dd></div>
          <div><dt>{vi ? 'Kết thúc' : 'Finished'}</dt><dd>{timestamp(stage.finished_at)}</dd></div>
          <div><dt>{vi ? 'Thời gian xử lý' : 'Processing time'}</dt><dd>{duration !== null && duration >= 0 ? `${duration.toFixed(1)} ${vi ? 'giây' : 'seconds'}` : '—'}</dd></div>
          <div><dt>{vi ? 'Lượt xử lý' : 'Attempt'}</dt><dd>{stage.attempt || '—'}</dd></div>
        </dl>
        {stage.error && <section className="workflow-detail-error" role="alert"><h3>{vi ? 'Thông tin lỗi' : 'Error details'}</h3><code>{stage.error.code}</code><p>{stage.error.message || (vi ? 'Tác vụ bị gián đoạn.' : 'Task interrupted.')}</p></section>}
        <section className="workflow-detail-section"><h3>{vi ? 'Đầu vào từ' : 'Input from'}</h3>
          {dependencies.length ? relations(dependencies) : <p className="workflow-detail-empty">{vi ? 'File video được tải lên từ thiết bị.' : 'The video file uploaded from your device.'}</p>}</section>
        <section className="workflow-detail-section"><h3>{vi ? 'Bước tiếp theo' : 'Next steps'}</h3>
          {next.length ? relations(next) : <p className="workflow-detail-empty">{vi ? 'Điểm kết thúc của nhánh này.' : 'This is the end of this branch.'}</p>}</section>
      </div>
      <footer className="workflow-inspector-footer">
        {resumeError && <p className="workflow-action-error" role="alert">{vi ? 'Chưa thể tiếp tục: ' : 'Unable to resume: '}{resumeError}</p>}
        {stage.status === 'failed' && canManage ? <>
          {needsUpload
            ? <p>{vi ? 'Tải lại video từ mục Kho video để bắt đầu lại quá trình xử lý.' : 'Upload the video again from Video Library to restart processing.'}</p>
            : <>
                {!canResume && <p>{vi ? 'Có thể tiếp tục khi nhánh đang chạy kết thúc.' : 'Resume after the active branch finishes.'}</p>}
                <button type="button" className="primary-button" disabled={busy || !canResume} onClick={onResume}>
                  {busy ? (vi ? 'Đang tiếp tục…' : 'Resuming…') : (vi ? 'Tiếp tục từ node này' : 'Resume from this node')}<WorkflowIcon name="arrow" /></button>
              </>}
        </> : <p>{vi ? 'Tiến độ cập nhật theo số liệu xử lý thực tế.' : 'Progress follows actual processing measurements.'}</p>}
      </footer>
    </div>
  </dialog>, document.body);
}

export default function ProcessingWorkflow({ stages, title, vi, canManage, busy, resumeError, onResume }: {
  stages: ProcessingStage[]; title: string; vi: boolean; canManage: boolean; busy: boolean;
  resumeError?: { stage: ProcessingStageId; message: string } | null; onResume: (stage: ProcessingStageId) => void;
}) {
  const id = useId();
  const viewport = useRef<HTMLDivElement>(null);
  const opener = useRef<HTMLElement | null>(null);
  const pan = useRef<{ pointer: number; x: number; y: number; view: View } | null>(null);
  const [view, setView] = useState<View>({ x: 0, y: 0, scale: 1 });
  const [dragging, setDragging] = useState(false);
  const [selected, setSelected] = useState<ProcessingStageId | null>(null);
  const byId = new Map(stages.map(stage => [stage.id, stage]));
  const active = selected ? byId.get(selected) : null;
  const mainRunning = stages.some(stage => stage.id !== 'privacy' && stage.status === 'running');
  const fit = useCallback((mobileStart = false) => {
    const element = viewport.current;
    if (!element) return;
    const { clientWidth: width, clientHeight: height } = element;
    const scale = mobileStart && width < 600 ? 0.85 : Math.max(MIN_ZOOM, Math.min((width - 48) / GRAPH_WIDTH, (height - 48) / GRAPH_HEIGHT, 1));
    setView({ x: mobileStart && width < 600 ? 24 : (width - GRAPH_WIDTH * scale) / 2, y: (height - GRAPH_HEIGHT * scale) / 2, scale });
  }, []);
  useLayoutEffect(() => {
    const element = viewport.current;
    if (!element) return;
    const observer = new ResizeObserver(() => fit(true));
    observer.observe(element);
    return () => observer.disconnect();
  }, [fit]);
  useEffect(() => {
    const element = viewport.current;
    if (!element) return;
    const wheel = (event: WheelEvent) => {
      if (!event.ctrlKey && !event.metaKey) return;
      event.preventDefault();
      const box = element.getBoundingClientRect();
      setView(current => zoomAt(current, current.scale * Math.exp(-event.deltaY * 0.004), event.clientX - box.left, event.clientY - box.top));
    };
    element.addEventListener('wheel', wheel, { passive: false });
    return () => element.removeEventListener('wheel', wheel);
  }, []);
  const zoom = (amount: number) => {
    const element = viewport.current;
    if (element) setView(current => zoomAt(current, current.scale * amount, element.clientWidth / 2, element.clientHeight / 2));
  };
  const stopPan = (event: PointerEvent<HTMLDivElement>) => {
    if (pan.current?.pointer !== event.pointerId) return;
    pan.current = null;
    setDragging(false);
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId);
  };
  return <div className="workflow-shell">
    <div className="workflow-toolbar"><div className="workflow-toolbar-title"><WorkflowIcon name="workflow" /><strong>{vi ? 'Quy trình xử lý' : 'Processing workflow'}</strong><span>{stages.length} {vi ? 'node' : 'nodes'}</span></div>
      <div className="workflow-tools"><button type="button" className="workflow-tool" onClick={() => zoom(1 / 1.2)} disabled={view.scale <= MIN_ZOOM} aria-label={vi ? 'Thu nhỏ sơ đồ' : 'Zoom out'}><WorkflowIcon name="minus" /></button>
        <output className="workflow-zoom-value" aria-label={vi ? 'Mức thu phóng' : 'Zoom level'}>{Math.round(view.scale * 100)}%</output>
        <button type="button" className="workflow-tool" onClick={() => zoom(1.2)} disabled={view.scale >= MAX_ZOOM} aria-label={vi ? 'Phóng to sơ đồ' : 'Zoom in'}><WorkflowIcon name="plus" /></button>
        <span className="workflow-tool-divider"/><button type="button" className="workflow-tool" onClick={() => fit()} aria-label={vi ? 'Xem toàn bộ sơ đồ' : 'Fit workflow to view'} title={vi ? 'Vừa khung' : 'Fit to view'}><WorkflowIcon name="fit" /></button></div></div>
    <div className={`workflow-viewport${dragging ? ' is-dragging' : ''}`} ref={viewport} role="group" aria-label={vi ? `Sơ đồ xử lý ${title}` : `Processing workflow for ${title}`}
      onPointerDown={event => {
        if (!event.isPrimary || event.button !== 0 || (event.target instanceof Element && event.target.closest('button'))) return;
        pan.current = { pointer: event.pointerId, x: event.clientX, y: event.clientY, view };
        event.currentTarget.setPointerCapture(event.pointerId);
        setDragging(true);
      }} onPointerMove={event => {
        const start = pan.current;
        if (start?.pointer === event.pointerId) setView({ ...start.view, x: start.view.x + event.clientX - start.x, y: start.view.y + event.clientY - start.y });
      }} onPointerUp={stopPan} onPointerCancel={stopPan} onLostPointerCapture={() => { pan.current = null; setDragging(false); }}>
      <div className="workflow-scene" style={{ width: GRAPH_WIDTH, height: GRAPH_HEIGHT, transform: `translate(${view.x}px, ${view.y}px) scale(${view.scale})` }}>
        <div className="workflow-lane kind-person" style={{ left: 728, top: 126, width: 544, height: 164 }}/>
        <div className="workflow-lane kind-vehicle" style={{ left: 728, top: 322, width: 544, height: 164 }}/>
        <span className="workflow-branch-label kind-privacy" style={{ left: 368, top: 16 }}>{vi ? 'Quyền riêng tư · Độc lập' : 'Privacy · Independent'}</span>
        <span className="workflow-branch-label kind-person" style={{ left: 744, top: 106 }}>{vi ? 'Người · VLM' : 'People · VLM'}</span>
        <span className="workflow-branch-label kind-vehicle" style={{ left: 744, top: 302 }}>{vi ? 'Phương tiện · Intel 0042' : 'Vehicles · Intel 0042'}</span>
        <svg className="workflow-edges" width={GRAPH_WIDTH} height={GRAPH_HEIGHT} aria-hidden="true">
          {EDGES.map(edge => {
            const source = byId.get(edge.source);
            const target = byId.get(edge.target);
            const status = target?.status === 'failed' ? 'failed' : source?.status === 'completed' && target?.status === 'completed' ? 'completed'
              : source?.status === 'completed' && target?.status === 'running' ? 'running' : 'pending';
            return source && target ? <g key={`${edge.source}-${edge.target}`} className={`workflow-edge is-${status}`}><path className="workflow-edge-underlay" d={edgePath(edge.source, edge.target)}/><path d={edgePath(edge.source, edge.target)}/></g> : null;
          })}
        </svg>
        {PROCESSING_STAGES.map(key => {
          const stage = byId.get(key);
          const node = NODES[key];
          if (!stage) return null;
          const fullLabel = PROCESSING_LABELS[key][vi ? 0 : 1];
          return <button key={key} type="button" data-stage-id={key}
            className={`workflow-node kind-${node.kind} is-${stage.status}${selected === key ? ' is-selected' : ''}${!STAGE_DEPENDENCIES[key].length ? ' is-source' : ''}${!EDGES.some(edge => edge.source === key) ? ' is-terminal' : ''}`}
            style={{ left: node.x, top: node.y, width: NODE_WIDTH, height: NODE_HEIGHT }}
            aria-label={`${fullLabel}: ${stageStateLabel(stage.status, vi)}, ${stagePercent(stage, vi)}. ${vi ? 'Xem chi tiết' : 'View details'}`}
            aria-haspopup="dialog" aria-controls={`${id}-inspector`} aria-expanded={selected === key}
            onClick={event => { opener.current = event.currentTarget; setSelected(key); }}>
            <span className="workflow-node-top"><span className={`workflow-node-icon kind-${node.kind}`}><WorkflowIcon name={node.icon} /></span>
              <span className={`workflow-node-mark is-${stage.status}`} aria-hidden="true">{stage.status === 'completed' ? '✓' : stage.status === 'failed' ? '!' : stage.status === 'running' ? <i/> : stage.status === 'blocked' ? '−' : '·'}</span></span>
            <strong>{node.label[vi ? 0 : 1]}</strong><span className="workflow-node-hint">{node.hint[vi ? 0 : 1]}</span>
            <span className="workflow-node-footer"><span>{stageStateLabel(stage.status, vi, true)}</span><b>{stagePercent(stage, vi)}</b></span>
          </button>;
        })}
      </div>
    </div>
    <div className="workflow-footer"><div className="workflow-legend">{(['completed', 'running', 'failed', 'pending'] as const).map(status => <span key={status} className={`workflow-status is-${status}`}><i aria-hidden="true" />{stageStateLabel(status, vi, true)}</span>)}</div>
      <span className="workflow-pan-hint">{vi ? 'Kéo để di chuyển · Ctrl + cuộn để thu phóng' : 'Drag to pan · Ctrl + scroll to zoom'}</span>
      <label className="workflow-node-picker"><span className="sr-only">{vi ? 'Chọn node để xem chi tiết' : 'Select a node to inspect'}</span><select aria-label={vi ? 'Chọn node để xem chi tiết' : 'Select a node to inspect'} value={selected ?? ''} onChange={event => {
        if (event.target.value) { opener.current = event.currentTarget; setSelected(event.target.value as ProcessingStageId); }
      }}><option value="">{vi ? 'Chọn node để xem…' : 'Select a node…'}</option>{stages.map(stage => <option key={stage.id} value={stage.id}>{PROCESSING_LABELS[stage.id][vi ? 0 : 1]} · {stageStateLabel(stage.status, vi, true)}</option>)}</select></label></div>
    {active && <StageInspector id={`${id}-inspector`} stage={active} stages={stages} title={title} vi={vi} canManage={canManage} busy={busy}
      canResume={active.id === 'privacy' || !mainRunning} resumeError={resumeError?.stage === active.id ? resumeError.message : null} opener={opener.current} onClose={() => setSelected(null)} onSelect={setSelected}
       onResume={() => onResume(active.id)} />}
  </div>;
}
