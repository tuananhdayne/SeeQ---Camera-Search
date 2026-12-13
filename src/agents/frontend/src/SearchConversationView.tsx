import { useEffect, useMemo, useRef, useState, type CSSProperties, type MouseEvent, type ReactNode } from 'react';
import type { TrackBox, WorkspaceCatalog, WorkspaceMatch, StructuredQuery, TimeRange } from './api';
import { getTrackBoxes, videoUrl } from './api';
import { useI18n } from './locale';
import AccessRequestModal from './AccessRequestModal';
import { accessScopeForMatch } from './accessRequest';
import { clampReplayTime, getReplayRange } from './replayRange';

function bboxAtPlaybackTime(boxes: TrackBox[], timeMs: number): [number, number, number, number] | undefined {
  if (!boxes.length) return undefined;
  const timestamp = (box: TrackBox) => box.time_ms ?? box.frame_id;
  const ordered = [...boxes].sort((a, b) => timestamp(a) - timestamp(b));
  const exact = ordered.find(box => timestamp(box) >= timeMs);
  if (!exact) return ordered[ordered.length - 1].bbox_xyxy;
  const index = ordered.indexOf(exact);
  if (index === 0) return exact.bbox_xyxy;
  const previous = ordered[index - 1];
  const t0 = timestamp(previous);
  const t1 = timestamp(exact);
  if (t1 <= t0 || timeMs <= t0) return previous.bbox_xyxy;
  const ratio = Math.max(0, Math.min(1, (timeMs - t0) / (t1 - t0)));
  return previous.bbox_xyxy.map((value, i) => value + (exact.bbox_xyxy[i] - value) * ratio) as [number, number, number, number];
}

export type SearchTurn = {
  id: number;
  question: string;
  scopeLabel: string;
  query?: StructuredQuery;
  error?: string;
  agentResponse?: string;
  agentAnalysis?: string;
  matches?: WorkspaceMatch[];
  progress?: 'searching';
};

export type SearchConversation = {
  id: string;
  backendSessionId?: string;
  userId?: string;
  title: string;
  createdAt: number;
  scopeLabel: string;
  cameraIds: string[] | null;
  timeRange: TimeRange | null;
  turns: SearchTurn[];
};

type Props = {
  conversation: SearchConversation;
  catalog: WorkspaceCatalog;
  searchSeconds: number;
  onBackToWall: () => void;
  onNewSearch: () => void;
  searchDock?: ReactNode;
};

function resolveCameraName(catalog: WorkspaceCatalog, match: WorkspaceMatch | null): string {
  if (!match) return 'Camera';
  const cid = match.record.camera_id || '';
  const vid = match.record.video_id || '';

  // 1. Direct camera_id lookup
  const directCam = catalog.cameras.find(c => c.camera_id === cid);
  if (directCam) return directCam.name;

  // 2. Camera contains cid or vid in its asset_ids
  const camWithAsset = catalog.cameras.find(
    c => (cid && c.asset_ids?.includes(cid)) || (vid && c.asset_ids?.includes(vid))
  );
  if (camWithAsset) return camWithAsset.name;

  // 3. Asset lookup
  const asset = catalog.assets.find(a => a.asset_id === cid || a.asset_id === vid);
  if (asset) {
    if (asset.source_camera_id) {
      const parentCam = catalog.cameras.find(c => c.camera_id === asset.source_camera_id);
      if (parentCam) return parentCam.name;
    }
    if (asset.title && !asset.title.startsWith('cam_asset-') && !asset.title.startsWith('asset-')) {
      return asset.title;
    }
  }

  // 4. Fallback if cid starts with cam_asset- or asset-
  if (cid.startsWith('cam_asset-') || cid.startsWith('asset-')) {
    if (catalog.cameras.length > 0) return catalog.cameras[0].name;
    return 'Camera';
  }

  return cid || 'Camera';
}

const clock = (ms: number) => {
  const seconds = Math.floor(ms / 1000);
  return `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}`;
};

function cleanAgentResponse(rawText: string): string {
  return rawText
    .split('\n')
    .map(line => {
      if (/^\s*[-*•]?\s*Track\s*ID\s*:/i.test(line)) return '';
      return line.replace(/^(\s*\d+\.\s*)Track\s*ID\s*:\s*[`\w-]+(?:\s*\|\s*)?/i, '$1');
    })
    .filter(line => line.trim().length > 0)
    .join('\n');
}

function fallbackAgentResponse(turn: SearchTurn): string {
  const count = turn.matches?.length ?? 0;
  if (count > 0) {
    return `Đã tìm thấy ${count} đối tượng phù hợp. Chọn khung hình bên dưới để xem bằng chứng đã làm mờ.`;
  }
  return 'Chưa có khung hình phù hợp để hiển thị. Hãy bổ sung đặc điểm, camera hoặc khoảng thời gian để thu hẹp truy vấn; nếu kết quả quá rộng, hãy xác nhận xem tất cả.';
}

function getBBoxStyle(
  bbox?: [number, number, number, number] | null,
  frameW = 1920,
  frameH = 1080
): CSSProperties | null {
  if (!bbox || bbox.length < 4) return null;
  const [x1, y1, x2, y2] = bbox;
  if (x2 <= x1 || y2 <= y1) return null;

  let leftPct: number;
  let topPct: number;
  let widthPct: number;
  let heightPct: number;

  if (x2 <= 1.0 && y2 <= 1.0) {
    leftPct = x1 * 100;
    topPct = y1 * 100;
    widthPct = (x2 - x1) * 100;
    heightPct = (y2 - y1) * 100;
  } else {
    const fw = frameW > 0 ? frameW : 1920;
    const fh = frameH > 0 ? frameH : 1080;
    leftPct = (x1 / fw) * 100;
    topPct = (y1 / fh) * 100;
    widthPct = ((x2 - x1) / fw) * 100;
    heightPct = ((y2 - y1) / fh) * 100;
  }

  leftPct = Math.max(0, Math.min(96, leftPct));
  topPct = Math.max(0, Math.min(96, topPct));
  widthPct = Math.max(2, Math.min(100 - leftPct, widthPct));
  heightPct = Math.max(2, Math.min(100 - topPct, heightPct));

  return {
    position: 'absolute',
    left: `${leftPct.toFixed(1)}%`,
    top: `${topPct.toFixed(1)}%`,
    width: `${widthPct.toFixed(1)}%`,
    height: `${heightPct.toFixed(1)}%`,
  };
}

function formatInlineMarkdown(text: string): ReactNode[] {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return parts.map((part, i) => {
    if (part.startsWith('**') && part.endsWith('**')) {
      return <strong key={i} style={{ color: 'var(--text)' }}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith('`') && part.endsWith('`')) {
      return (
        <code
          key={i}
          style={{
            background: 'var(--surface-2)',
            padding: '2px 5px',
            borderRadius: '4px',
            fontFamily: 'var(--font-mono)',
            fontSize: '0.88em',
            color: 'var(--accent)',
          }}
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    return part;
  });
}

function parseTags(q: string): string[] {
  const t: string[] = [];
  const m = q.match(/(\d\d:\d\d)\s*(?:đến|-|–)\s*(\d\d:\d\d)/);
  if (m) t.push(`🕒 ${m[1]} → ${m[2]}`);
  [
    ['áo đỏ', 'Áo đỏ'],
    ['áo trắng', 'Áo trắng'],
    ['áo đen', 'Áo đen'],
    ['túi đen', 'Túi đen'],
    ['mũ xanh', 'Mũ xanh'],
    ['xe máy', 'Xe máy'],
    ['balo', 'Balo'],
    ['người', 'Người'],
  ].forEach(([k, l]) => {
    if (q.toLowerCase().includes(k)) t.push(l);
  });
  if (t.length > 0) return t;

  const clean = q.trim().replace(/\s+/g, ' ');
  if (!clean) return [];
  if (clean.length <= 26) return [clean];
  const slice = clean.slice(0, 26);
  const lastSpace = slice.lastIndexOf(' ');
  if (lastSpace >= 12) {
    return [slice.slice(0, lastSpace).trimEnd() + '...'];
  }
  return [slice.slice(0, 23).trimEnd() + '...'];
}

function formatMatchScore(score: number | null | undefined): string {
  if (typeof score !== 'number' || !Number.isFinite(score)) return '—';
  const normalized = score <= 1 ? score * 100 : score;
  return `${Math.round(Math.max(0, Math.min(100, normalized)))}%`;
}

export default function SearchConversationView({
  conversation,
  catalog,
  searchSeconds,
  onBackToWall,
  onNewSearch,
  searchDock,
}: Props) {
  const { t } = useI18n();
  const [selectedMatch, setSelectedMatch] = useState<WorkspaceMatch | null>(null);
  const [trackBoxes, setTrackBoxes] = useState<TrackBox[]>([]);
  const [replayMode, setReplayMode] = useState(false);
  const [playbackTime, setPlaybackTime] = useState(0);
  const [replayFrameSize, setReplayFrameSize] = useState({ width: 0, height: 0 });
  const [isPlaying, setIsPlaying] = useState(false);
  const [replayMuted, setReplayMuted] = useState(true);
  const [playbackSpeed, setPlaybackSpeed] = useState(1);
  const [videoDuration, setVideoDuration] = useState(0);
  const [imgErrors, setImgErrors] = useState<Record<string, boolean>>({});
  const [accessModalOpen, setAccessModalOpen] = useState(false);
  const videoRef = useRef<HTMLVideoElement>(null);
  const replayClampSeekRef = useRef(false);
  const streamRef = useRef<HTMLDivElement>(null);
  const replayContainerRef = useRef<HTMLDivElement>(null);
  const detailDialogRef = useRef<HTMLDialogElement>(null);
  const detailOpenerRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    const dialog = detailDialogRef.current;
    if (!dialog || !selectedMatch) return;
    if (accessModalOpen && dialog.open) dialog.close();
    else if (!accessModalOpen && !dialog.open) dialog.showModal();
    return () => { if (dialog.open) dialog.close(); };
  }, [selectedMatch, accessModalOpen]);

  useEffect(() => {
    setTrackBoxes([]);
    const trackId = replayMode ? selectedMatch?.record.track_id : undefined;
    if (!trackId) return;
    const controller = new AbortController();
    getTrackBoxes(trackId, controller.signal).then(boxes => {
      if (!controller.signal.aborted) setTrackBoxes(boxes);
    });
    return () => controller.abort();
  }, [replayMode, selectedMatch?.record.track_id]);

  const toggleFullscreen = () => {
    const el = replayContainerRef.current;
    if (!el) return;
    if (!document.fullscreenElement) {
      el.requestFullscreen?.().catch(() => {});
    } else {
      document.exitFullscreen?.().catch(() => {});
    }
  };

  const replayVideoUrl = useMemo(() => {
    if (!selectedMatch) return '';
    const vid = selectedMatch.record.video_id;
    if (vid?.startsWith('asset-')) {
      return `/api/v1/workspace/assets/${encodeURIComponent(vid)}/media`;
    }
    const matchingAsset = catalog.assets.find(a => a.asset_id === vid);
    if (matchingAsset?.media_url) return matchingAsset.media_url;
    return videoUrl(selectedMatch.record.camera_id, vid);
  }, [selectedMatch, catalog.assets]);

  // Auto-scroll to bottom of conversation
  useEffect(() => {
    if (streamRef.current) {
      streamRef.current.scrollTop = streamRef.current.scrollHeight;
    }
  }, [conversation.turns]);

  const handleSelectCard = (match: WorkspaceMatch) => {
    setImgErrors(errors => ({ ...errors, detail_preview: false }));
    setReplayFrameSize({ width: 0, height: 0 });
    setVideoDuration(0);
    replayClampSeekRef.current = false;
    setSelectedMatch(match);
    setReplayMode(false);
    setIsPlaying(false);
  };

  const handleCloseDetail = () => {
    if (detailDialogRef.current?.open) detailDialogRef.current.close();
    detailOpenerRef.current?.focus();
    setSelectedMatch(null);
    setAccessModalOpen(false);
    setReplayMode(false);
    setIsPlaying(false);
  };

  const handleOpenReplay = () => {
    if (!selectedMatch) return;
    replayClampSeekRef.current = false;
    setReplayMode(true);
    setIsPlaying(replayRange.endSec > replayRange.startSec);
    setPlaybackTime(replayRange.startSec);
  };

  const handleOpenAccessRequest = () => {
    videoRef.current?.pause();
    setIsPlaying(false);
    setAccessModalOpen(true);
  };

  useEffect(() => {
    if (!replayMode || !selectedMatch || !videoRef.current) return;
    const range = getReplayRange(selectedMatch.record.start_ms, selectedMatch.record.end_ms, videoRef.current.duration);
    if (range.endSec <= range.startSec) {
      setIsPlaying(false);
      return;
    }
    replayClampSeekRef.current = false;
    videoRef.current.currentTime = range.startSec;
    setPlaybackTime(range.startSec);
    void videoRef.current.play().catch(() => setIsPlaying(false));
  }, [replayMode, selectedMatch]);

  const replayRange = selectedMatch
    ? getReplayRange(selectedMatch.record.start_ms, selectedMatch.record.end_ms, videoDuration)
    : { startSec: 0, endSec: 0 };
  const clampVideoTime = (video: HTMLVideoElement, clearGuardInRange = false) => {
    const currentTime = video.currentTime;
    const time = clampReplayTime(currentTime, replayRange);
    if (time !== currentTime && !replayClampSeekRef.current) {
      replayClampSeekRef.current = true;
      video.currentTime = time;
    } else if (time === currentTime && clearGuardInRange && currentTime < replayRange.endSec) {
      replayClampSeekRef.current = false;
    }
    return time;
  };
  const replayDurationSec = Math.max(0, replayRange.endSec - replayRange.startSec);
  const replayTimelineDurationSec = Math.max(replayDurationSec, 0.001);
  const replayElapsedSec = clampReplayTime(playbackTime, replayRange) - replayRange.startSec;

  const handleTimelineClick = (e: MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const newSec = replayRange.startSec + ratio * replayDurationSec;
    replayClampSeekRef.current = false;
    setPlaybackTime(newSec);
    if (videoRef.current) {
      videoRef.current.currentTime = newSec;
    }
  };

  const togglePlay = () => {
    const video = videoRef.current;
    if (!video) return;
    if (video.paused) {
      if (replayDurationSec <= 0) return;
      replayClampSeekRef.current = false;
      if (video.currentTime < replayRange.startSec || video.currentTime >= replayRange.endSec) {
        video.currentTime = replayRange.startSec;
        setPlaybackTime(replayRange.startSec);
      }
      setIsPlaying(true);
      video.play().catch(() => setIsPlaying(false));
    } else {
      video.pause();
      setIsPlaying(false);
    }
  };

  const skipSeconds = (sec: number) => {
    replayClampSeekRef.current = false;
    setPlaybackTime(prev => {
      const next = clampReplayTime(prev + sec, replayRange);
      if (videoRef.current) videoRef.current.currentTime = next;
      return next;
    });
  };

  return (
    <div className="search-conversation-container">
      {/* Top action bar */}
      <div className="search-conv-header">
        <div className="search-conv-header-left">
          <button
            type="button"
            className="primary-button search-nav-action-btn"
            onClick={onBackToWall}
            title="Quay lại lưới xem trực tiếp camera"
          >
            ← Tất cả camera
          </button>
          <div className="search-conv-title-block">
            <h2 title={conversation.title}>{conversation.title}</h2>
            <span className="search-conv-meta">
              {conversation.scopeLabel} · {new Date(conversation.createdAt).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
            </span>
          </div>
        </div>
        <button
          type="button"
          className="primary-button search-nav-action-btn"
          onClick={onNewSearch}
          title="Tạo cuộc tìm kiếm mới"
        >
          ＋ Cuộc tìm kiếm mới
        </button>
      </div>

      {/* Main Conversation + Detail Split */}
      <div className="search-conv-body">
        {/* Left: Message Stream + Search Dock */}
        <div className="search-stream-col">
          <div ref={streamRef} className="search-stream-pane">
          {conversation.turns.map(turn => {
            const parsedTagsList = parseTags(turn.question);
            const matchCount = turn.matches?.length ?? 0;
            const hasMatches = matchCount > 0;
            const agentResponse = hasMatches
              ? `Chào bạn, tôi là AI điều phối giám sát camera (SEEQ Agent).\n\nSau khi rà soát dữ liệu từ hệ thống camera giám sát, hệ thống đã phát hiện ${matchCount} trường hợp phù hợp với yêu cầu của bạn như sau:`
              : cleanAgentResponse(turn.agentResponse || '').trim();
            return (
              <article key={turn.id} className="search-turn-card">
                {/* User query bubble */}
                <div className="search-user-bubble">
                  <div className="search-user-text">
                    {turn.question.split('\n').map((line, idx) => {
                      const trimmed = line.trim();
                      return trimmed ? (
                        <p key={idx}>{line}</p>
                      ) : (
                        <div key={idx} className="search-bubble-spacer" />
                      );
                    })}
                  </div>
                  <small>{turn.scopeLabel}</small>
                </div>

                {/* Assistant response block */}
                <div className="search-assistant-bubble">
                  <div className="search-agent-badge">
                    <span className="search-agent-dot">●</span>
                    <strong>SEEQ AI Agent</strong>
                  </div>

                  {turn.progress === 'searching' ? (
                    <div className="search-loading-box">
                      <span className="pending-dot" />
                      <span>
                        {searchSeconds < 5
                          ? t('searchProgressInitial')
                          : searchSeconds < 12
                          ? t('searchProgressAnalyzing')
                          : searchSeconds < 20
                          ? t('searchProgressAlmostDone')
                          : t('searchProgressTakingLonger')}
                      </span>
                    </div>
                  ) : (
                    <>
                      {/* Understanding Tags */}
                      {parsedTagsList.length > 0 && !hasMatches && (
                        <div className="search-tags-row">
                          <span className="search-tags-label">Hệ thống hiểu:</span>
                          {parsedTagsList.map((tag, i) => (
                            <span key={i} className="search-tag-chip" title={tag}>{tag}</span>
                          ))}
                        </div>
                      )}

                      {/* Main explanation markdown */}
                      {(agentResponse || !hasMatches) && (
                        <div className="search-agent-text">
                          {(agentResponse || fallbackAgentResponse(turn)).split('\n').map((line, idx) => {
                            const trimmed = line.trim();
                            return trimmed ? (
                              <p key={idx}>{formatInlineMarkdown(line)}</p>
                            ) : (
                              <div key={idx} className="search-bubble-spacer" />
                            );
                          })}
                        </div>
                      )}

                      {/* Matched Frames Grid */}
                      {turn.matches && turn.matches.length > 0 && (
                        <div className="search-matches-section">
                          <div className="search-matches-header">
                            <strong>Khung hình phát hiện & Bằng chứng ({turn.matches.length} đối tượng):</strong>
                            <small>Bấm vào ảnh để xem chi tiết và phát lại video</small>
                          </div>

                          <div className="search-cards-grid">
                            {turn.matches.map((m, idx) => {
                              const preview = m.sample_media.find(s => s.sample_id === m.preview_sample_id) ?? m.sample_media[0];
                              const camLabel = resolveCameraName(catalog, m);
                              const description = m.record.description?.text?.trim() || 'Chưa có mô tả cho đối tượng này.';
                              const isSelected = selectedMatch?.record.track_id === m.record.track_id;
                              const cardKey = `m-${turn.id}-${idx}`;

                              const imageUrl = preview?.url || '';
                              const hasError = imgErrors[cardKey];

                              return (
                                <button
                                  type="button"
                                  key={cardKey}
                                  className={`search-frame-card ${isSelected ? 'is-active' : ''}`}
                                  onClick={event => {
                                    detailOpenerRef.current = event.currentTarget;
                                    handleSelectCard(m);
                                  }}
                                  title={`Xem chi tiết (${camLabel})`}
                                  aria-label={`Xem chi tiết kết quả từ camera ${camLabel}. Đặc điểm: ${description}`}
                                >
                                  <div className="search-frame-thumb">
                                    {imageUrl && !hasError ? (
                                      <img
                                        src={imageUrl}
                                        alt="Đối tượng phát hiện"
                                        onError={() => setImgErrors(prev => ({ ...prev, [cardKey]: true }))}
                                      />
                                    ) : (
                                      <div className="search-frame-placeholder">
                                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" width="28" height="28" aria-hidden="true">
                                          <rect x="2" y="3" width="20" height="14" rx="2" />
                                          <circle cx="8" cy="9" r="2" />
                                          <path d="m21 15-5-5L5 21" />
                                        </svg>
                                        <span>Khung hình ({camLabel})</span>
                                      </div>
                                    )}
                                  </div>
                                  <div className="search-frame-meta">
                                    <div className="search-frame-description">
                                      <strong>• Đặc điểm:</strong> {description}
                                    </div>
                                    <div>
                                      <strong>Camera</strong> {camLabel}
                                    </div>
                                  </div>
                                </button>
                              );
                            })}
                          </div>
                        </div>
                      )}

                    </>
                  )}
                </div>
              </article>
            );
          })}
        </div>
        {searchDock && (
          <div className="search-conv-dock-wrap">
            {searchDock}
          </div>
        )}
      </div>

        {/* Result detail dialog */}
        {selectedMatch && (
          <dialog
            ref={detailDialogRef}
            className="search-detail-pane"
            aria-labelledby="search-detail-title"
            onCancel={event => { event.preventDefault(); handleCloseDetail(); }}
            onMouseDown={event => {
              const bounds = event.currentTarget.getBoundingClientRect();
              if (event.target === event.currentTarget && (
                event.clientX < bounds.left || event.clientX > bounds.right ||
                event.clientY < bounds.top || event.clientY > bounds.bottom
              )) handleCloseDetail();
            }}
          >
            <div className="detail-pane-head">
              <h3 id="search-detail-title">{replayMode ? 'Xem lại' : 'Đối tượng phát hiện'}</h3>
              <button
                type="button"
                className="detail-close-btn"
                onClick={handleCloseDetail}
                title="Đóng chi tiết"
                aria-label="Đóng chi tiết"
              >
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" width="18" height="18" aria-hidden="true">
                  <line x1="18" y1="6" x2="6" y2="18" />
                  <line x1="6" y1="6" x2="18" y2="18" />
                </svg>
              </button>
            </div>

            <div className="detail-pane-content">
              {!replayMode ? (
                /* Static Detail View */
                <div className="detail-inspect-view">
                  <div className="detail-video-box">
                    {(() => {
                      const prev = selectedMatch.sample_media[0];
                      const imageUrl = prev?.url || '';
                      const hasErr = imgErrors['detail_preview'];

                      return (
                        <>
                          {imageUrl && !hasErr ? (
                            <img
                              src={imageUrl}
                              alt="Chi tiết đối tượng"
                              className="detail-enlarged-img"
                              onError={() => setImgErrors(p => ({ ...p, detail_preview: true }))}
                            />
                          ) : (
                            <div className="detail-placeholder-box">
                              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" width="36" height="36" aria-hidden="true">
                                <rect x="2" y="3" width="20" height="14" rx="2" />
                                <circle cx="8" cy="9" r="2" />
                                <path d="m21 15-5-5L5 21" />
                              </svg>
                              <span>Bản ghi hình ảnh camera</span>
                            </div>
                          )}
                        </>
                      );
                    })()}
                  </div>

                  <div className="detail-inspect-info">
                    <div className="detail-desc-card">
                      <strong>Mô tả đối tượng</strong>
                      <p>
                        {selectedMatch.record.description?.text ||
                          'Người mặc trang phục theo truy vấn, di chuyển trong khu vực kiểm soát camera.'}
                      </p>
                    </div>

                    <dl className="detail-meta-list">
                      <div>
                        <dt>Camera</dt>
                        <dd>{resolveCameraName(catalog, selectedMatch)}</dd>
                      </div>
                      <div>
                        <dt>Thời gian</dt>
                        <dd>{clock(selectedMatch.record.start_ms)} – {clock(selectedMatch.record.end_ms)}</dd>
                      </div>
                      <div>
                        <dt>Độ khớp</dt>
                        <dd>{formatMatchScore(selectedMatch.semantic_score)}</dd>
                      </div>
                      <div>
                        <dt>Thuộc tính</dt>
                        <dd>
                          <span className="search-tag-chip">Đối tượng khớp</span>
                          <span className="search-tag-chip">Camera giám sát</span>
                        </dd>
                      </div>
                    </dl>

                    <div className="detail-action-stack" style={{ display: 'flex', flexDirection: 'column', gap: '8px', marginTop: '14px' }}>
                      <button
                        type="button"
                        className="primary-button detail-replay-launch-btn"
                        onClick={handleOpenReplay}
                      >
                        ▶ Xem lại đoạn video
                      </button>
                      <button
                        type="button"
                        className="secondary-button detail-request-access-btn"
                        onClick={handleOpenAccessRequest}
                        title="Gửi yêu cầu phê duyệt để xem video không làm mờ"
                        style={{ display: 'inline-flex', alignItems: 'center', justifyContent: 'center', gap: '6px' }}
                      >
                        🛡️ Yêu cầu truy cập nhạy cảm
                      </button>
                    </div>
                  </div>
                </div>
              ) : (
                /* Interactive Video Replay View: Styled identical to focus view in Image 2 */
                <div className="detail-replay-view" ref={replayContainerRef}>
                  <div className="detail-video-box focus-stage" style={{ position: 'relative' }}>
                    <video
                      ref={videoRef}
                      className="detail-replay-video"
                      style={{ objectFit: 'contain' }}
                      muted={replayMuted}
                      playsInline
                      src={replayVideoUrl}
                      onLoadedMetadata={event => {
                        setReplayFrameSize({
                          width: event.currentTarget.videoWidth,
                          height: event.currentTarget.videoHeight,
                        });
                        const duration = Number.isFinite(event.currentTarget.duration) ? event.currentTarget.duration : 0;
                        setVideoDuration(duration);
                        const range = getReplayRange(selectedMatch.record.start_ms, selectedMatch.record.end_ms, duration);
                        replayClampSeekRef.current = false;
                        event.currentTarget.currentTime = range.startSec;
                        setPlaybackTime(range.startSec);
                      }}
                      onTimeUpdate={event => {
                        const video = event.currentTarget;
                        const currentTime = video.currentTime;
                        if (currentTime >= replayRange.endSec) {
                          video.pause();
                          if (currentTime > replayRange.endSec && !replayClampSeekRef.current) {
                            replayClampSeekRef.current = true;
                            video.currentTime = replayRange.endSec;
                          }
                          setPlaybackTime(replayRange.endSec);
                          setIsPlaying(false);
                          return;
                        }
                        setPlaybackTime(clampVideoTime(video, true));
                      }}
                      onSeeking={event => {
                        clampVideoTime(event.currentTarget);
                      }}
                      onEnded={event => {
                        setPlaybackTime(event.currentTarget.currentTime);
                        setIsPlaying(false);
                      }}
                      onError={() => {}}
                    />
                    {(() => {
                      const evidence = selectedMatch.record.evidence[0];
                      const preview = selectedMatch.sample_media[0];
                      const frameW = replayFrameSize.width || preview?.metadata?.frame_width || 1920;
                      const frameH = replayFrameSize.height || preview?.metadata?.frame_height || 1080;
                      const bboxStyle = getBBoxStyle(
                        bboxAtPlaybackTime(trackBoxes, playbackTime * 1000) ?? evidence?.bbox_xyxy,
                        frameW,
                        frameH,
                      );
                      return bboxStyle ? (
                        <div className="detail-bounding-box" style={bboxStyle}>
                          <em>{formatMatchScore(selectedMatch.semantic_score)}</em>
                        </div>
                      ) : null;
                    })()}

                  {/* Playback Controls matching Image 2 */}
                  <div className="replay-video-controls-overlay">
                  <div className="focus-controls replay-focus-controls" aria-label="Điều khiển phát video">
                    <div className="focus-controls-left">
                      <button
                        type="button"
                        className="focus-btn-icon"
                        aria-label={replayMuted ? 'Bật âm thanh' : 'Tắt tiếng'}
                        title={replayMuted ? 'Bật âm thanh (m)' : 'Tắt tiếng (m)'}
                        aria-pressed={!replayMuted}
                        onClick={() => {
                          setReplayMuted(m => !m);
                          if (videoRef.current) videoRef.current.muted = !replayMuted;
                        }}
                      >
                        {replayMuted ? (
                          <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor">
                            <path d="M16.5 12c0-1.77-1.02-3.29-2.5-4.03v2.21l2.45 2.45c.03-.2.05-.41.05-.63zm2.5 0c0 .94-.2 1.82-.54 2.64l1.51 1.51C20.63 14.91 21 13.5 21 12c0-4.28-2.99-7.86-7-8.77v2.06c2.89.86 5 3.54 5 6.71zM4.27 3L3 4.27 7.73 9H3v6h4l5 5v-6.73l4.25 4.25c-.67.52-1.42.93-2.25 1.18v2.06c1.38-.31 2.63-.95 3.69-1.81L19.73 21 21 19.73l-9-9L4.27 3zM12 4L9.91 6.09 12 8.18V4z" />
                          </svg>
                        ) : (
                          <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor">
                            <path d="M3 9v6h4l5 5V4L7 9H3zm13.5 3c0-1.77-1.02-3.29-2.5-4.03v8.05c1.48-.73 2.5-2.25 2.5-4.02zM14 3.23v2.06c2.89.86 5 3.54 5 6.71s-2.11 5.85-5 6.71v2.06c4.01-.91 7-4.49 7-8.77s-2.99-7.86-7-8.77z" />
                          </svg>
                        )}
                      </button>
                      <span className="focus-time-display replay-time-display">
                        {clock(replayElapsedSec * 1000)} / {clock(replayDurationSec * 1000)}
                      </span>
                    </div>

                    <div className="focus-controls-center">
                      <button
                        type="button"
                        className="focus-btn-icon"
                        onClick={() => skipSeconds(-10)}
                        aria-label="Lùi 10 giây"
                        title="Lùi 10 giây (-10s)"
                      >
                        <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor">
                          <path d="M12 5V1L7 6l5 5V7c3.31 0 6 2.69 6 6s-2.69 6-6 6-6-2.69-6-6H4c0 4.42 3.58 8 8 8s8-3.58 8-8-3.58-8-8-8z" />
                          <text x="12" y="15" textAnchor="middle" fontSize="6.5" fontWeight="bold" fill="currentColor" fontFamily="sans-serif">10</text>
                        </svg>
                      </button>

                      <button
                        type="button"
                        className="focus-btn-icon focus-btn-play"
                        aria-label={isPlaying ? 'Tạm dừng' : 'Phát'}
                        title={isPlaying ? 'Tạm dừng (Space)' : 'Phát (Space)'}
                        onClick={togglePlay}
                      >
                        {isPlaying ? (
                          <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor">
                            <path d="M6 19h4V5H6v14zm8-14v14h4V5h-4z" />
                          </svg>
                        ) : (
                          <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor" style={{ marginLeft: '2px' }}>
                            <path d="M8 5v14l11-7z" />
                          </svg>
                        )}
                      </button>

                      <button
                        type="button"
                        className="focus-btn-icon"
                        onClick={() => skipSeconds(10)}
                        aria-label="Tiến 10 giây"
                        title="Tiến 10 giây (+10s)"
                      >
                        <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor">
                          <path d="M12 5V1l5 5-5 5V7c-3.31 0-6 2.69-6 6s2.69 6 6 6 6-2.69 6-6h2c0 4.42-3.58 8-8 8s-8-3.58-8-8 3.58-8 8-8z" />
                          <text x="12" y="15" textAnchor="middle" fontSize="6.5" fontWeight="bold" fill="currentColor" fontFamily="sans-serif">10</text>
                        </svg>
                      </button>
                    </div>

                    <div className="focus-controls-right">
                      <label className="focus-speed-label" title="Tốc độ phát">
                        <span className="sr-only">Tốc độ</span>
                        <select
                          className="focus-speed-select"
                          value={playbackSpeed}
                          onChange={event => {
                            const sp = Number(event.target.value);
                            setPlaybackSpeed(sp);
                            if (videoRef.current) videoRef.current.playbackRate = sp;
                          }}
                        >
                          <option value={0.5}>0.5×</option>
                          <option value={1}>1.0×</option>
                          <option value={1.5}>1.5×</option>
                          <option value={2}>2.0×</option>
                        </select>
                      </label>
                      <button
                        type="button"
                        className="focus-btn-icon"
                        onClick={toggleFullscreen}
                        aria-label="Toàn màn hình"
                        title="Toàn màn hình (f)"
                      >
                        <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor">
                          <path d="M7 14H5v5h5v-2H7v-3zm-2-4h2V7h3V5H5v5zm12 7h-3v2h5v-5h-2v3zM14 5v2h3v3h2V5h-5z" />
                        </svg>
                      </button>
                    </div>
                  </div>

                  {/* Scrub bar timeline track */}
                  <div
                    className="detail-timeline-track"
                    onClick={handleTimelineClick}
                    title="Bấm để tua trong đoạn kết quả"
                  >
                    <div
                      className="detail-timeline-progress"
                      style={{ width: `${(replayElapsedSec / replayTimelineDurationSec) * 100}%` }}
                    />
                    {/* Playhead */}
                    <div
                      className="detail-timeline-playhead"
                      style={{ left: `${(replayElapsedSec / replayTimelineDurationSec) * 100}%` }}
                    />
                  </div>
                  </div>
                  </div>

                  <div style={{ display: 'flex', gap: '8px', marginTop: '8px' }}>
                    <button
                      type="button"
                      className="secondary-button detail-back-btn"
                      style={{ flex: 1 }}
                      onClick={() => setReplayMode(false)}
                    >
                      ← Quay lại chi tiết
                    </button>
                    <button
                      type="button"
                      className="secondary-button replay-request-access-btn"
                      style={{ display: 'inline-flex', alignItems: 'center', gap: '6px', whiteSpace: 'nowrap' }}
                      onClick={handleOpenAccessRequest}
                      title="Gửi yêu cầu phê duyệt xem video không làm mờ"
                    >
                      🛡️ Yêu cầu truy cập
                    </button>
                  </div>
                </div>
              )}
            </div>
          </dialog>
        )}
      </div>

      {accessModalOpen && selectedMatch && (
        <AccessRequestModal
          isOpen={accessModalOpen}
          onClose={() => setAccessModalOpen(false)}
          catalog={catalog}
          initialCameraId={accessScopeForMatch(selectedMatch).cameraId}
          initialAssetId={accessScopeForMatch(selectedMatch).assetId}
          initialStartMs={selectedMatch.record.start_ms}
          initialEndMs={selectedMatch.record.end_ms}
          initialThumbnail={selectedMatch.sample_media[0]?.url}
          cameraName={resolveCameraName(catalog, selectedMatch)}
        />
      )}
    </div>
  );
}
