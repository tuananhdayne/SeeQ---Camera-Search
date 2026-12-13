import { useCallback, useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react';
import { ApiError, chatWithAgent, transcribeAudio, type WorkspaceCatalog, type WorkspaceMatch, type WorkspaceSearchResponse, type StructuredQuery, type TimeRange } from './api';
import EvidenceModal from './EvidenceModal';
import { useI18n } from './locale';
import { navigateTo, SELECT_CAMERA_EVENT } from './navigation';
import { objectLabel } from './objectPresentation';

type Props = {
  catalog: WorkspaceCatalog;
  hidden?: boolean;
  onClose?: () => void;
  canManage: boolean;
  onRefresh: () => void;
  focusedCameraId?: string | null;
};
type Scope = { cameraIds: string[] | null; timeRange: TimeRange | null; label: string };
type Turn = {
  id: number;
  question: string;
  scope: Scope;
  response?: WorkspaceSearchResponse;
  query?: StructuredQuery;
  error?: string;
  stale?: boolean;
  agentResponse?: string;
  agentAnalysis?: string;
  matches?: WorkspaceMatch[];
  guardrailBlocked?: boolean;
  guardrailInfo?: Record<string, unknown>;
  clarification?: string;
  progress?: 'searching';
};
const clock = (ms: number) => { const seconds = Math.floor(ms / 1000); return `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}`; };
const parseClock = (value: string) => {
  if (!/^\d{1,5}:[0-5]\d$/.test(value)) return null;
  const [minutes, seconds] = value.split(':').map(Number);
  const parsed = (minutes * 60 + seconds) * 1000;
  return Number.isSafeInteger(parsed) ? parsed : null;
};
type Translator = ReturnType<typeof useI18n>['t'];
const describeScope = (cameraIds: string[] | null, timeRange: TimeRange | null, catalog: WorkspaceCatalog, t: Translator) => `${cameraIds === null ? t('searchAllCameras') : cameraIds.map(id => catalog.cameras.find(camera => camera.camera_id === id)?.name ?? id).join(', ')} · ${timeRange ? `${clock(timeRange.start_ms)}–${clock(timeRange.end_ms)}` : t('searchAnyTime')}`;
function headline(response: WorkspaceSearchResponse, t: Translator) {
  if (response.status === 'not_ready') return t('searchNotReady');
  if (response.status === 'needs_clarification') return t('searchNeedsClarification');
  if (response.status === 'error') return t('searchCouldNotFinish');
  if (response.total === 0) return t('searchNoResults');
  const groups = groupMatches(response.matches);
  return response.truncated
    ? t('searchResultCountShown', { total: response.total, shown: response.matches.length })
    : t('searchResultCount', { count: groups.length });
}
function groupMatches(matches: WorkspaceMatch[]): WorkspaceMatch[][] {
  const groups = new Map<string, WorkspaceMatch[]>();
  for (const match of matches) {
    const key = match.person_group_id ?? `${match.record.camera_id}/${match.record.video_id}/${match.record.track_id}`;
    const group = groups.get(key) ?? [];
    group.push(match);
    groups.set(key, group);
  }
  return [...groups.values()].map(group => group.sort((a, b) => a.record.start_ms - b.record.start_ms));
}
function comparisonNotice(response: WorkspaceSearchResponse, query: StructuredQuery | null | undefined, t: Translator) {
  if (!query?.semantic_query?.trim()) return '';
  if (response.semantic_status === 'partial') return t('searchPartialSemantic');
  if (response.semantic_status === 'unavailable' || response.semantic_status === 'disabled') return t('searchSemanticUnavailable');
  return '';
}
function errorText(error: unknown, t: Translator) {
  if (error instanceof ApiError && error.code === 'network') return t('searchNetworkError');
  if (error instanceof ApiError && error.code === 'timeout') return t('searchTimeoutError');
  if (error instanceof ApiError) return error.status === 409 ? t('searchCatalogChanged') : error.status === 422 ? t('searchInvalidQuery') : t('searchGenericError');
  if (error instanceof Error) return error.message;
  return t('searchGenericError');
}

function formatInlineMarkdown(text: string): ReactNode[] {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return parts.map((part, i) => {
    if (part.startsWith('**') && part.endsWith('**')) {
      return <strong key={i} style={{ color: 'var(--text, #fff)' }}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith('`') && part.endsWith('`')) {
      return (
        <code
          key={i}
          style={{
            background: 'rgba(255, 255, 255, 0.09)',
            padding: '2px 5px',
            borderRadius: '4px',
            fontFamily: 'var(--font-mono, monospace)',
            fontSize: '0.88em',
            color: 'var(--accent, #00e5ff)',
            wordBreak: 'break-all',
          }}
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    return part;
  });
}

function renderAgentText(text: string) {
  const lines = text.split('\n');
  return lines.map((line, idx) => {
    const trimmed = line.trim();
    if (!trimmed) return <div key={idx} style={{ height: '6px' }} />;
    const isBullet = trimmed.startsWith('* ') || trimmed.startsWith('- ');
    const content = isBullet ? trimmed.substring(2) : trimmed;
    const formatted = formatInlineMarkdown(content);

    if (isBullet) {
      return (
        <div key={idx} style={{ display: 'flex', gap: '7px', margin: '4px 0 4px 10px', alignItems: 'baseline' }}>
          <span style={{ color: 'var(--accent, #00e5ff)', fontSize: '10px' }}>•</span>
          <div style={{ flex: 1, minWidth: 0 }}>{formatted}</div>
        </div>
      );
    }
    return <p key={idx} style={{ margin: '4px 0', lineHeight: '1.5' }}>{formatted}</p>;
  });
}

function getDisplayCameraInfo(
  match: WorkspaceMatch,
  catalog: WorkspaceCatalog
): { cameraLabel: string } {
  const context = match.playlist_contexts[0];
  const camera = catalog.cameras.find(item => item.camera_id === context?.camera_id);
  return {
    cameraLabel: camera?.name ?? context?.camera_name ?? match.record.camera_id,
  };
}

export default function ChatPanel({
  catalog,
  hidden = false,
  onClose,
  canManage,
  onRefresh,
  focusedCameraId,
}: Props) {
  const { t, locale } = useI18n();
  const [allMode, setAllMode] = useState(true);
  const [cameraIds, setCameraIds] = useState<string[]>([]);
  const [start, setStart] = useState('');
  const [end, setEnd] = useState('');
  const [text, setText] = useState('');
  const [voiceLanguage, setVoiceLanguage] = useState<'vi' | 'en'>(locale);
  const [voiceStatus, setVoiceStatus] = useState<'idle' | 'recording' | 'transcribing'>('idle');
  const [voiceError, setVoiceError] = useState('');
  const recorder = useRef<MediaRecorder | null>(null);
  const voiceRequest = useRef<AbortController | null>(null);
  const voiceTimer = useRef<number | null>(null);
  const voiceSequence = useRef(0);
  const [turns, setTurns] = useState<Turn[]>([]);
  const submitRef = useRef<((overrideQuery?: string) => void) | null>(null);
  const [busy, setBusy] = useState(false);
  const [searchSeconds, setSearchSeconds] = useState(0);
  const [error, setError] = useState('');
  const [selected, setSelected] = useState<{ matches: WorkspaceMatch[]; cameraLabel: string } | null>(null);

  useEffect(() => {
    if (!busy) {
      setSearchSeconds(0);
      return;
    }
    setSearchSeconds(0);
    const interval = window.setInterval(() => {
      setSearchSeconds(prev => prev + 1);
    }, 1000);
    return () => window.clearInterval(interval);
  }, [busy]);

  useEffect(() => { setVoiceLanguage(locale); }, [locale]);
  const discardVoice = useCallback(() => {
    voiceSequence.current++;
    voiceRequest.current?.abort();
    voiceRequest.current = null;
    if (voiceTimer.current !== null) window.clearTimeout(voiceTimer.current);
    voiceTimer.current = null;
    if (recorder.current && recorder.current.state !== 'inactive') recorder.current.stop();
    recorder.current?.stream.getTracks().forEach(track => track.stop());
    recorder.current = null;
    setVoiceStatus('idle');
  }, []);
  useEffect(() => () => discardVoice(), [discardVoice]);
  const toggleVoice = async () => {
    if (voiceStatus === 'recording') {
      if (recorder.current?.state === 'recording') recorder.current.stop();
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      setVoiceError(t('voiceUnsupported'));
      return;
    }
    const id = ++voiceSequence.current;
    setVoiceError('');
    let stream: MediaStream | null = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const capturedStream = stream;
      if (id !== voiceSequence.current) { capturedStream.getTracks().forEach(track => track.stop()); return; }
      const mimeType = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg']
        .find(type => MediaRecorder.isTypeSupported(type));
      const current = new MediaRecorder(capturedStream, mimeType ? { mimeType } : undefined);
      const chunks: Blob[] = [];
      recorder.current = current;
      current.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
      current.onerror = () => { if (id === voiceSequence.current) { setVoiceError(t('voiceRecordError')); discardVoice(); } };
      current.onstop = async () => {
        capturedStream.getTracks().forEach(track => track.stop());
        recorder.current = null;
        if (voiceTimer.current !== null) window.clearTimeout(voiceTimer.current);
        voiceTimer.current = null;
        if (id !== voiceSequence.current) return;
        const audio = new Blob(chunks, { type: current.mimeType.split(';')[0] });
        if (!audio.size) { setVoiceStatus('idle'); setVoiceError(t('voiceRecordError')); return; }
        const controller = new AbortController();
        voiceRequest.current = controller;
        setVoiceStatus('transcribing');
        try {
          const result = await transcribeAudio(audio, voiceLanguage, controller.signal);
          if (id === voiceSequence.current) {
            const recognized = result.text.trim();
            setVoiceStatus('idle');
            voiceRequest.current = null;
            if (recognized) {
              setText(recognized);
              submitRef.current?.(recognized);
            } else {
              requestAnimationFrame(() => textareaRef.current?.focus());
            }
          }
        } catch (problem) {
          if (id === voiceSequence.current) setVoiceError(problem instanceof ApiError && problem.code === 'whisper_unavailable' ? t('voiceUnavailable') : t('voiceTranscriptionError'));
        } finally {
          if (id === voiceSequence.current) { voiceRequest.current = null; setVoiceStatus('idle'); }
        }
      };
      current.start();
      setVoiceStatus('recording');
      voiceTimer.current = window.setTimeout(() => { if (current.state === 'recording') current.stop(); }, 60_000);
    } catch {
      stream?.getTracks().forEach(track => track.stop());
      if (id === voiceSequence.current) { setVoiceStatus('idle'); setVoiceError(t('voicePermissionError')); }
    }
  };

  useEffect(() => {
    const handleSelectCamera = (event: Event) => {
      const custom = event as CustomEvent<{ cameraId: string }>;
      const cid = custom.detail?.cameraId;
      if (cid && catalog.cameras.some(c => c.camera_id === cid)) {
        setAllMode(false);
        setCameraIds([cid]);
      }
    };
    window.addEventListener(SELECT_CAMERA_EVENT, handleSelectCamera);
    return () => window.removeEventListener(SELECT_CAMERA_EVENT, handleSelectCamera);
  }, [catalog.cameras]);

  useEffect(() => {
    if (focusedCameraId && catalog.cameras.some(c => c.camera_id === focusedCameraId)) {
      setAllMode(false);
      setCameraIds([focusedCameraId]);
    }
  }, [focusedCameraId, catalog.cameras]);
  const seq = useRef(0);
  const active = useRef<{ id: number; controller: AbortController } | null>(null);
  const conflict = useRef(false);
  const streamRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const previousCatalogVersion = useRef(catalog.version);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    const newHeight = Math.min(Math.max(el.scrollHeight, 38), 180);
    el.style.height = `${newHeight}px`;
  }, [text]);

  const record = (label: string, data?: unknown) => {
    void label;
    void data;
  };

  const cameraScope = allMode ? null : cameraIds.filter(id => catalog.cameras.some(camera => camera.camera_id === id));
  const startMs = start === '' ? null : parseClock(start);
  const endMs = end === '' ? null : parseClock(end);
  const currentTime = startMs !== null && endMs !== null
    ? { start_ms: startMs, end_ms: endMs }
    : null;
  const scopeError = !allMode && cameraScope?.length === 0
    ? t('searchCameraRequired')
    : (start !== '' || end !== '') && (startMs === null || endMs === null || startMs > endMs)
      ? t('searchTimeInvalid')
      : '';
  const currentScope = (): Scope => ({ cameraIds: cameraScope, timeRange: currentTime, label: describeScope(cameraScope, currentTime, catalog, t) });

  const cancel = useCallback((reason: string) => {
    const activeId = active.current?.id;
    seq.current++;
    active.current?.controller.abort(reason);
    active.current = null;
    setBusy(false);
    setSelected(null);
    if (activeId !== undefined) setTurns(previous => previous.map(turn => turn.id === activeId ? { ...turn, progress: undefined, error: t('searchScopeChangedCancel') } : turn));
  }, [t]);
  const updateScope = (update: () => void) => { cancel('scope changed'); update(); setError(''); };
  const prepareBroaderSearch = (question: string) => {
    updateScope(() => {
      setAllMode(true);
      setCameraIds([]);
      setStart('');
      setEnd('');
    });
    setText(question);
    requestAnimationFrame(() => textareaRef.current?.focus());
  };

  useEffect(() => {
    if (previousCatalogVersion.current === catalog.version) return;
    previousCatalogVersion.current = catalog.version;
    const pendingId = active.current?.id;
    seq.current++;
    active.current?.controller.abort('catalog changed');
    active.current = null;
    setBusy(false);
    setSelected(null);
    setError(conflict.current ? t('searchCatalogChanged') : '');
    conflict.current = false;
    setTurns(previous => previous.map(turn => ({ ...turn, progress: undefined, response: undefined, stale: Boolean(turn.stale || turn.response) || turn.id === pendingId, error: turn.id === pendingId ? t('searchCatalogChangedCancel') : undefined })));
    setCameraIds(previous => previous.filter(id => catalog.cameras.some(camera => camera.camera_id === id)));
  }, [catalog.version]);

  useEffect(() => {
    if (!hidden) { textareaRef.current?.focus(); return; }
    const pendingId = active.current?.id;
    seq.current++;
    active.current?.controller.abort('chat closed');
    active.current = null;
    setBusy(false);
    setSelected(null);
    if (pendingId !== undefined) setTurns(previous => previous.map(turn => turn.id === pendingId ? { ...turn, progress: undefined, error: t('searchStoppedOnClose') } : turn));
  }, [hidden]);
  useEffect(() => () => { seq.current++; active.current?.controller.abort('unmounted'); }, []);
  useEffect(() => { if (streamRef.current) streamRef.current.scrollTop = streamRef.current.scrollHeight; }, [turns, busy]);

  const submit = async (event?: FormEvent, overrideQuery?: string) => {
    event?.preventDefault();
    const question = (overrideQuery !== undefined ? overrideQuery : text).trim();
    if (!question || busy || active.current) return;
    if (scopeError) { setError(scopeError); return; }

    let queryText = question;
    const lastTurn = turns[turns.length - 1];
    const clarification = lastTurn?.clarification?.toLocaleLowerCase() ?? '';
    if (clarification.includes('xanh dương') && clarification.includes('xanh lá') && /\bxanh\b/i.test(lastTurn.question)) {
      const answer = question.toLocaleLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/đ/g, 'd').replace(/[.!?]/g, '').trim();
      if (/^(mau )?(xanh )?(duong|lam)$/.test(answer)) {
        queryText = lastTurn.question.replace(/\bxanh\b/i, 'xanh dương');
      } else if (/^(mau )?(xanh )?la$/.test(answer)) {
        queryText = lastTurn.question.replace(/\bxanh\b/i, 'xanh lá');
      }
    }

    const requestId = ++seq.current;
    const controller = new AbortController();
    const scope = currentScope();
    active.current = { id: requestId, controller };
    setBusy(true);
    setError('');
    setSelected(null);
    setText('');
    setTurns(previous => [...previous, { id: requestId, question, scope, progress: 'searching' }]);
    const current = () => seq.current === requestId && !controller.signal.aborted;
    try {
      record('Đang gửi tới AI Agent', { question, camera_ids: scope.cameraIds, time_range: scope.timeRange });
      const agentResult = await chatWithAgent(queryText, controller.signal, scope.cameraIds, scope.timeRange);
      if (!current()) return;
      if (agentResult.guardrail_blocked) {
        record('[GUARDRAIL BLOCKED]', {
          query: question,
          violation: agentResult.guardrail_info?.violation_type,
          reason: agentResult.response,
        });
      } else {
        record('AI Agent đã phản hồi', agentResult);
      }
      setTurns(previous => previous.map(turn => turn.id === requestId ? {
        ...turn,
        progress: undefined,
        agentResponse: agentResult.response,
        agentAnalysis: agentResult.analysis,
        matches: agentResult.matches || [],
        guardrailBlocked: agentResult.guardrail_blocked,
        guardrailInfo: agentResult.guardrail_info,
      } : turn));
    } catch (problem) {
      if (!current()) return;
      const isConflict = problem instanceof ApiError && problem.status === 409;
      if (isConflict) { conflict.current = true; onRefresh(); }
      setTurns(previous => previous.map(turn => turn.id === requestId ? { ...turn, progress: undefined, error: isConflict ? t('searchCatalogChanged') : errorText(problem, t) } : turn));
    } finally {
      if (current()) { active.current = null; setBusy(false); }
    }
  };
  useEffect(() => {
    submitRef.current = (q) => { void submit(undefined, q); };
  });
  const closeModal = useCallback(() => setSelected(null), []);
  const getSearchStatusText = (seconds: number) => {
    if (seconds < 5) return t('searchProgressInitial');
    if (seconds < 12) return t('searchProgressAnalyzing');
    if (seconds < 20) return t('searchProgressAlmostDone');
    return t('searchProgressTakingLonger');
  };

  return <main className="page chat-page" hidden={hidden}>
    <header className="chat-header">
      <div>
        <h1>{t('search')}</h1>
      </div>
      <div className="chat-header-actions">
        {onClose && (
          <button className="drawer-close" onClick={onClose} aria-label={t('searchClose')}>
            ×
          </button>
        )}
      </div>
    </header>
    {catalog.cameras.length === 0 ? <div className="chat-empty-state">
      <span className="empty-state-icon" aria-hidden="true">⌕</span>
      <strong>{t('searchEmptyCamerasTitle')}</strong>
      <p>{t(canManage ? 'searchEmptyCamerasDescription' : 'searchEmptyCamerasStaffDescription')}</p>
      {canManage && <div className="empty-state-actions">
        <button type="button" className="primary-button" onClick={() => { onClose?.(); navigateTo('/app/videos'); }}>{t('searchGoImport')}</button>
        <button type="button" className="secondary-button" onClick={() => { onClose?.(); navigateTo('/app/cameras'); }}>{t('searchGoCameras')}</button>
      </div>}
    </div> : <>
      <div ref={streamRef} className="chat-stream" aria-live="polite" aria-busy={busy}>
        {turns.length === 0 && <div className="chat-welcome"><strong>{t('searchWelcomeTitle')}</strong><p>{t('searchWelcomeDescription')}</p></div>}
        {turns.map(turn => <article className="chat-turn" key={turn.id}>
          <div className="chat-user-message"><p>{turn.question}</p><small>{turn.scope.label}</small></div>
          <div className="chat-assistant-message">
            {turn.stale ? <p className="muted">{t('searchStaleTurn')}</p>
              : turn.error ? <p className="inline-error" role="alert">{turn.error}</p>
              : turn.progress === 'searching' ? (
                <div className="chat-searching-indicator" style={{ display: 'inline-flex', alignItems: 'center', gap: '8px', color: 'var(--text-dim)', fontSize: '13px', padding: '6px 12px', background: 'var(--surface-2)', borderRadius: '8px', width: 'fit-content' }}>
                  <span className="pending-dot" />
                  <span>{getSearchStatusText(searchSeconds)}</span>
                </div>
              )
              : turn.agentResponse !== undefined ? (
                <div className="agent-response-block" style={{ display: 'grid', gap: '8px' }}>
                  <div style={{ display: 'inline-flex', alignItems: 'center', gap: '5px', padding: '3px 8px', borderRadius: '12px', background: 'rgba(0, 229, 255, 0.12)', color: 'var(--accent, #00e5ff)', fontSize: '11px', fontWeight: 600, width: 'fit-content' }}>
                    <span>SEEQ AI Agent</span>
                  </div>
                  <div className="agent-markdown" style={{ color: 'var(--text)', fontSize: '13px' }}>
                    {renderAgentText(turn.agentResponse)}
                  </div>
                  {turn.agentAnalysis && (
                    <details className="technical-details" style={{ marginTop: '4px' }}>
                      <summary style={{ cursor: 'pointer', color: 'var(--text-dim)', fontSize: '11px' }}>Chi tiết phân tích</summary>
                      <p style={{ margin: '6px 0 0', padding: '8px 10px', background: 'var(--surface-2)', borderRadius: '6px', fontSize: '11px', color: 'var(--text-dim)', lineHeight: 1.4 }}>
                        {turn.agentAnalysis}
                      </p>
                    </details>
                  )}
                  {turn.matches && turn.matches.length > 0 && (
                    <div style={{ marginTop: '12px' }}>
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '8px' }}>
                        <strong style={{ fontSize: '12px', color: 'var(--text)' }}>
                          Khung hình phát hiện &amp; Bằng chứng ({turn.matches.length} đối tượng):
                        </strong>
                        <span style={{ fontSize: '10.5px', color: 'var(--accent, #00e5ff)' }}>
                          Nhấp để xem &amp; tua lại video
                        </span>
                      </div>
                      <div className="chat-result-grid">
                        {turn.matches.map((match, index) => {
                          const { cameraLabel } = getDisplayCameraInfo(match, catalog);
                          return (
                            <ResultCard
                              key={`agent-card-${turn.id}-${index}`}
                              matches={[match]}
                              cameraLabel={cameraLabel}
                              onOpen={() => setSelected({ matches: [match], cameraLabel })}
                            />
                          );
                        })}
                      </div>
                    </div>
                  )}
                </div>
              )
              : turn.clarification ? <p>{turn.clarification}</p>
              : turn.response ? <>
                <p className="assistant-summary">{headline(turn.response, t)}</p>
                {comparisonNotice(turn.response, turn.query ?? turn.response.interpreted_query, t) && <p className="partial-note">{comparisonNotice(turn.response, turn.query ?? turn.response.interpreted_query, t)}</p>}
                {turn.response.coverage.partial && <p className="partial-note">{t('searchPartialCoverage')}</p>}
                {turn.response.status === 'ok' && turn.response.matches.length > 0 && (turn.query ?? turn.response.interpreted_query) && <div className="chat-result-grid">{groupMatches(turn.response.matches).map(matches => {
                  const match = matches[0];
                  const { cameraLabel } = getDisplayCameraInfo(match, catalog);
                  return <ResultCard key={`${turn.id}-${match.person_group_id ?? match.record.track_id}`} matches={matches} cameraLabel={cameraLabel} onOpen={() => setSelected({ matches, cameraLabel })} />;
                })}</div>}
                {turn.response.status === 'ok' && turn.response.total === 0 && <div className="chat-no-results" role="status">
                  <p>{t('searchTryBroaderScope')}</p>
                  <p>{t('searchTryDifferentWords')}</p>
                  {(turn.scope.cameraIds !== null || turn.scope.timeRange !== null) && <button type="button" className="secondary-button" onClick={() => prepareBroaderSearch(turn.question)}>{t('searchClearFilters')}</button>}
                </div>}
              </> : null}
          </div>
        </article>)}
      </div>
      <div className="chat-controls">
        <div className="chat-scope-row">
          <details className="scope-popover">
            <summary>
              {t('searchCameraLabel')}: <strong>{cameraScope === null ? t('searchAllCameras') : cameraScope.map(id => catalog.cameras.find(camera => camera.camera_id === id)?.name ?? id).join(', ') || t('searchChooseCamera')}</strong>
            </summary>
            <div className="scope-popover-content">
              <label>
                <input
                  type="checkbox"
                  checked={allMode}
                  onChange={event => updateScope(() => {
                    setAllMode(event.target.checked);
                    if (event.target.checked) setCameraIds([]);
                  })}
                />
                <strong>{t('searchAllCameras')}</strong>
              </label>
              {catalog.cameras.map(camera => (
                <label key={camera.camera_id} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px' }}>
                  <span
                    style={{ display: 'inline-flex', alignItems: 'center', gap: '6px', flex: 1, cursor: 'pointer' }}
                    onClick={() => updateScope(() => {
                      setAllMode(false);
                      setCameraIds([camera.camera_id]);
                    })}
                  >
                    <input
                      type="checkbox"
                      checked={!allMode && cameraIds.includes(camera.camera_id)}
                      onChange={event => {
                        event.stopPropagation();
                        updateScope(() => {
                          const selectedIds = allMode ? [] : cameraIds;
                          setAllMode(false);
                          setCameraIds(
                            event.target.checked
                              ? [...new Set([...selectedIds, camera.camera_id])]
                              : selectedIds.filter(id => id !== camera.camera_id)
                          );
                        });
                      }}
                    />
                    <span>{camera.name}</span>
                  </span>
                  <button
                    type="button"
                    style={{
                      fontSize: '10px',
                      padding: '2px 6px',
                      borderRadius: '4px',
                      border: '1px solid var(--border)',
                      background: 'var(--surface-2)',
                      color: 'var(--text-dim)',
                      cursor: 'pointer',
                      whiteSpace: 'nowrap',
                    }}
                    onClick={() => updateScope(() => {
                      setAllMode(false);
                      setCameraIds([camera.camera_id]);
                    })}
                    title={`Chỉ chọn ${camera.name}`}
                  >
                    Chỉ chọn
                  </button>
                </label>
              ))}
            </div>
          </details>
          <details className="scope-popover">
            <summary>
              {t('searchTimeLabel')}: {currentTime ? `${clock(currentTime.start_ms)}–${clock(currentTime.end_ms)}` : t('searchAnyTime')}
            </summary>
            <div className="scope-popover-content time-popover">
              <label>
                {t('searchFrom')} <input aria-label={t('searchFrom')} inputMode="numeric" placeholder="00:00" value={start} onChange={event => updateScope(() => setStart(event.target.value))} />
              </label>
              <label>
                {t('searchTo')} <input aria-label={t('searchTo')} inputMode="numeric" placeholder="10:00" value={end} onChange={event => updateScope(() => setEnd(event.target.value))} />
              </label>
            </div>
          </details>
        </div>
        {scopeError && <p className="inline-error" role="alert">{scopeError}</p>}
        {error && <p className="inline-error" role="alert">{error}</p>}
        <div className="voice-tools">
          <label htmlFor="voice-language">{t('voiceLanguage')}</label>
          <select id="voice-language" value={voiceLanguage} disabled={voiceStatus !== 'idle'} onChange={event => setVoiceLanguage(event.target.value as 'vi' | 'en')}>
            <option value="vi">Tiếng Việt</option><option value="en">English</option>
          </select>
          <span role="status" aria-live="polite">{voiceStatus === 'recording' ? t('voiceRecording') : voiceStatus === 'transcribing' ? t('voiceTranscribing') : t('voiceHint')}</span>
        </div>
        {voiceError && <p className="inline-error" role="alert">{voiceError}</p>}
        <form className="chat-composer" onSubmit={submit}>
          <textarea
            ref={textareaRef}
            aria-label={t('searchQuestionLabel')}
            rows={2}
            placeholder={t('searchQuestionPlaceholderUnified')}
            value={text}
            onChange={event => setText(event.target.value)}
            onKeyDown={event => { if (!event.nativeEvent.isComposing && event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); void submit(); } }}
          />
          <button type="button" className={`voice-button${voiceStatus === 'recording' ? ' is-recording' : ''}`} disabled={busy || voiceStatus === 'transcribing'} aria-label={voiceStatus === 'recording' ? t('voiceStop') : t('voiceStart')} aria-pressed={voiceStatus === 'recording'} onClick={() => void toggleVoice()}>
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><rect x="9" y="2.5" width="6" height="12" rx="3"/><path d="M5.5 10.5a6.5 6.5 0 0 0 13 0M12 17v4m-4 0h8"/></svg>
          </button>
          <button type="submit" className="primary-button" disabled={busy || voiceStatus !== 'idle' || !text.trim() || Boolean(scopeError)}>
            {busy ? t('searchSending') : t('searchSubmit')}
          </button>
        </form>
      </div>
    </>}
    {selected && <EvidenceModal matches={selected.matches} cameraLabel={selected.cameraLabel} onClose={closeModal} />}
  </main>;
}

function ResultCard({ matches, cameraLabel, onOpen }: { matches: WorkspaceMatch[]; cameraLabel: string; onOpen: () => void }) {
  const { t, locale } = useI18n();
  const match = matches[0];
  const record = match.record;
  const startMs = Math.min(...matches.map(item => item.record.start_ms));
  const endMs = Math.max(...matches.map(item => item.record.end_ms));
  const preview = match.sample_media.find(item => item.sample_id === match.preview_sample_id);
  const description = record.description?.text ?? t('searchNoDescription');
  const previewUrl = preview?.available ? preview.url : '';
  const trackTimeLabel = t('searchTrackTime', { start: clock(startMs), end: clock(endMs) });
  return <article className="chat-result-card">
    <button type="button" className="chat-card-open" onClick={onOpen} aria-label={`${t('searchOpenEvidence')}: ${cameraLabel}`}>
      <div className="chat-card-image">
        {previewUrl ? <img src={previewUrl} alt={t('searchFoundFrameAlt')} /> : <span>{t('searchImageUnavailable')}</span>}
        <span className="chat-card-badge">{record.object_type === 'vehicle' ? objectLabel(record.object_class, locale) : t('searchObject')}</span>
      </div>
      <div className="chat-card-copy">
        <div className="chat-card-top">
          <strong style={{ textTransform: 'capitalize' }}>{cameraLabel}</strong>
          <span>{trackTimeLabel}</span>
        </div>
        <p>{description}</p>
        <span className="card-action-label">{t('searchOpenEvidence')}</span>
      </div>
    </button>
  </article>;
}
