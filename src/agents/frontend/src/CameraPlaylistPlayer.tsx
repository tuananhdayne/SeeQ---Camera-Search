import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { WorkspaceAsset, WorkspaceCamera } from './api';
import { isTimelineComplete, locateGlobalTime, nextPlayablePosition } from './playlistMath';
import { useI18n } from './locale';
import { formatCameraTime, readCameraPlayback, saveCameraProgress, shouldSyncCameraProgress } from './cameraPlaybackState';
import { saveWorkspaceCameraPlayback } from './api';
import { selectSearchCamera } from './navigation';

type Props = {
  camera: WorkspaceCamera;
  assets: WorkspaceAsset[];
  onClose: () => void;
  onRefresh: () => void;
  onPrevCamera?: () => void;
  onNextCamera?: () => void;
};
type PendingSeek = { assetId: string; timeSeconds: number; generation: number };
const fmt = (ms: number) => `${Math.floor(ms / 60000)}:${String(Math.floor(ms / 1000) % 60).padStart(2, '0')}`;
const playable = (asset: WorkspaceAsset) => asset.media_available && Boolean(asset.media_url);
export default function CameraPlaylistPlayer({ camera, assets, onClose, onRefresh, onPrevCamera, onNextCamera }: Props) {
  const { t } = useI18n();
  const playlist = useMemo(
    () => camera.asset_ids.map(id => assets.find(asset => asset.asset_id === id)).filter((asset): asset is WorkspaceAsset => Boolean(asset)),
    [camera.asset_ids, assets]
  );
  const savedPlayback = readCameraPlayback(camera.camera_id, camera);
  const savedPosition = savedPlayback ? playlist.findIndex(item => item.asset_id === savedPlayback.assetId) : -1;
  const [position, setPosition] = useState(savedPosition >= 0 ? savedPosition : 0);
  const [retry, setRetry] = useState(0);
  const [error, setError] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [isPlaying, setIsPlaying] = useState(true);
  const [muted, setMuted] = useState(true);
  const [isVideoFocused, setIsVideoFocused] = useState(false);

  useEffect(() => {
    selectSearchCamera(camera.camera_id);
  }, [camera.camera_id]);

  const video = useRef<HTMLVideoElement>(null);
  const focusStage = useRef<HTMLDivElement>(null);
  const playerBoxRef = useRef<HTMLDivElement>(null);
  const [playerWidth, setPlayerWidth] = useState<number | null>(null);
  const [videoAspect, setVideoAspect] = useState<number>(16 / 9);
  const videoAspectRef = useRef<number>(16 / 9);
  const updateSizeFn = useRef<() => void>(() => {});

  useEffect(() => {
    const stageEl = focusStage.current;
    if (!stageEl) return;
    const updateSize = () => {
      const rect = stageEl.getBoundingClientRect();
      const availW = rect.width;
      const availH = rect.height;
      if (availW < 60 || availH < 60) return;

      const overheadH = 126;
      const usableH = Math.max(100, availH - overheadH);
      const usableW = Math.max(200, availW - 20);

      const aspect = videoAspectRef.current || (16 / 9);
      const maxWByHeight = Math.floor(usableH * aspect);
      const targetW = Math.min(usableW, maxWByHeight, 1600);

      setPlayerWidth(Math.max(200, targetW));
    };
    updateSizeFn.current = updateSize;
    updateSize();
    const ro = new ResizeObserver(updateSize);
    ro.observe(stageEl);
    window.addEventListener('resize', updateSize);
    return () => {
      ro.disconnect();
      window.removeEventListener('resize', updateSize);
    };
  }, []);
  const userPlayed = useRef(true);
  const autoPlayPending = useRef<{ assetId: string; generation: number } | null>(null);
  const seekPending = useRef<PendingSeek | null>(null);
  const generation = useRef(0);
  const selectedAssetId = useRef<string | null>(savedPlayback?.assetId ?? null);
  const lastSavedSecond = useRef(-1);
  const restoredVideo = useRef<HTMLVideoElement | null>(null);
  const failedAssetIds = useRef(new Set<string>());

  const playlistKey = playlist.map(asset => asset.asset_id).join('|');
  const asset = playlist[position];
  const durations = playlist.map(item => item.duration_ms);
  const timelineComplete = isTimelineComplete(durations);
  const total = timelineComplete ? durations.reduce<number>((sum, value) => sum + (value ?? 0), 0) : 0;
  const offset = timelineComplete ? durations.slice(0, position).reduce<number>((sum, value) => sum + (value ?? 0), 0) : 0;
  const syncPlayback = useCallback((assetId: string, seconds: number, force = false) => {
    saveCameraProgress(camera.camera_id, camera.viewer_id, assetId, seconds);
    if (shouldSyncCameraProgress(camera.camera_id, camera.viewer_id, assetId, force)) {
      void saveWorkspaceCameraPlayback(camera.camera_id, assetId, seconds).catch(() => {});
    }
  }, [camera.camera_id]);

  useEffect(() => {
    failedAssetIds.current.clear();
    const previous = selectedAssetId.current;
    const retained = previous ? playlist.findIndex(item => item.asset_id === previous) : -1;
    const next = retained >= 0 ? retained : Math.min(position, Math.max(0, playlist.length - 1));
    generation.current++;
    seekPending.current = null;
    autoPlayPending.current = null;
    setPosition(next);
    selectedAssetId.current = playlist[next]?.asset_id ?? null;
    if (!playlist.length) {
      setError(false);
      userPlayed.current = false;
      setIsPlaying(false);
      video.current?.pause();
    }
  }, [playlistKey]);

  useEffect(() => {
    selectedAssetId.current = asset?.asset_id ?? null;
    lastSavedSecond.current = -1;
    const saved = readCameraPlayback(camera.camera_id, camera);
    if (asset && saved?.assetId !== asset.asset_id) {
      if (saved) syncPlayback(asset.asset_id, 0, true);
      else saveCameraProgress(camera.camera_id, camera.viewer_id, asset.asset_id, 0);
    }
  }, [asset?.asset_id, camera.camera_id, syncPlayback]);

  useEffect(() => {
    const player = video.current;
    const assetId = asset?.asset_id;
    return () => {
      if (player && assetId && restoredVideo.current === player) syncPlayback(assetId, player.currentTime, true);
      player?.pause();
    };
  }, [asset?.asset_id, camera.camera_id, retry, syncPlayback]);

  useEffect(() => {
    if (video.current) video.current.playbackRate = speed;
  }, [speed, asset?.asset_id]);

  useEffect(() => {
    if (video.current) video.current.muted = muted;
  }, [muted, asset?.asset_id]);

  const move = (next: number, keepPlaying = true, seekTimeMs?: number) => {
    if (!playlist.length) return;
    const target = (next + playlist.length) % playlist.length;
    const targetAsset = playlist[target];
    if (!targetAsset) return;
    const shouldPlay = keepPlaying && userPlayed.current && playable(targetAsset);
    generation.current++;
    const currentGeneration = generation.current;

    if (targetAsset.asset_id === playlist[position]?.asset_id) {
      selectedAssetId.current = targetAsset.asset_id;
      seekPending.current = null;
      autoPlayPending.current = null;
      setPosition(target);
      setCurrentTime(0);
      setError(false);
      setRetry(0);
      if (video.current) {
        video.current.currentTime = seekTimeMs === undefined ? 0 : Math.max(0, seekTimeMs / 1000);
        if (shouldPlay) {
          void video.current.play().catch(() => {
            userPlayed.current = false;
            setIsPlaying(false);
            setError(true);
          });
        } else if (!keepPlaying) {
          userPlayed.current = false;
          video.current.pause();
        }
      }
      return;
    }

    seekPending.current = seekTimeMs === undefined ? null : { assetId: targetAsset.asset_id, timeSeconds: Math.max(0, seekTimeMs / 1000), generation: currentGeneration };
    autoPlayPending.current = shouldPlay ? { assetId: targetAsset.asset_id, generation: currentGeneration } : null;
    setCurrentTime(0);
    setDuration(0);
    setError(false);
    setRetry(0);
    setPosition(target);
    selectedAssetId.current = targetAsset.asset_id;
    if (!shouldPlay) {
      userPlayed.current = false;
      setIsPlaying(false);
      video.current?.pause();
    }
  };

  const requestPlay = () => {
    const player = video.current;
    if (!player || !asset || !playable(asset)) return;
    if (player.paused) {
      userPlayed.current = true;
      void player.play().then(() => {
        setIsPlaying(true);
        setError(false);
      }).catch(() => {
        userPlayed.current = false;
        setIsPlaying(false);
        setError(true);
      });
    } else {
      player.pause();
      setIsPlaying(false);
    }
  };

  const advance = (failedAssetId?: string) => {
    if (failedAssetId) failedAssetIds.current.add(failedAssetId);
    const next = nextPlayablePosition(position, playlist.map(item => playable(item) && !failedAssetIds.current.has(item.asset_id)));
    if (next === null) {
      userPlayed.current = false;
      setIsPlaying(false);
      setError(Boolean(failedAssetId));
      autoPlayPending.current = null;
      seekPending.current = null;
      video.current?.pause();
      return;
    }
    move(next);
  };

  useEffect(() => {
    if (!asset || playable(asset)) return;
    const next = nextPlayablePosition(position, playlist.map(item => playable(item) && !failedAssetIds.current.has(item.asset_id)));
    if (next === null) {
      userPlayed.current = false;
      setIsPlaying(false);
      video.current?.pause();
    } else {
      move(next, userPlayed.current);
    }
  }, [asset?.asset_id, playlistKey, position]);

  const seek = (value: number) => {
    const player = video.current;
    if (!player) return;
    if (timelineComplete) {
      const mapped = locateGlobalTime(durations, value);
      if (!mapped) return;
      if (mapped.position === position) {
        generation.current++;
        seekPending.current = null;
        autoPlayPending.current = null;
        player.currentTime = mapped.localTimeMs / 1000;
      } else {
        move(mapped.position, !player.paused, mapped.localTimeMs);
      }
    } else if (duration > 0) {
      player.currentTime = Math.max(0, Math.min(duration, value / 1000));
    }
  };

  const jump = (seconds: number) => {
    const player = video.current;
    if (!player) return;
    if (timelineComplete) {
      seek(Math.max(0, Math.min(total, offset + player.currentTime * 1000 + seconds * 1000)));
      return;
    }
    const max = Number.isFinite(player.duration) ? player.duration : Infinity;
    player.currentTime = Math.max(0, Math.min(max, player.currentTime + seconds));
  };

  const toggleFullscreen = () => {
    const container = focusStage.current;
    if (!container) return;
    if (document.fullscreenElement === container) void document.exitFullscreen();
    else void container.requestFullscreen?.();
  };

  const handlersRef = useRef({
    isVideoFocused,
    onClose,
    onPrevCamera,
    onNextCamera,
    jump,
    requestPlay,
    toggleFullscreen,
    setMuted,
  });
  handlersRef.current = {
    isVideoFocused,
    onClose,
    onPrevCamera,
    onNextCamera,
    jump,
    requestPlay,
    toggleFullscreen,
    setMuted,
  };

  useEffect(() => {
    const handleGlobalPointerDown = (e: PointerEvent) => {
      const target = e.target as HTMLElement | null;
      if (!target) return;
      if (playerBoxRef.current && playerBoxRef.current.contains(target)) {
        setIsVideoFocused(true);
      } else {
        setIsVideoFocused(false);
      }
    };
    window.addEventListener('pointerdown', handleGlobalPointerDown);
    return () => window.removeEventListener('pointerdown', handleGlobalPointerDown);
  }, []);

  useEffect(() => {
    const handleGlobalKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT' || target.isContentEditable)) {
        if (target.getAttribute('type') !== 'range') return;
      }

      const {
        isVideoFocused: isVid,
        onClose: closeFn,
        onPrevCamera: prevFn,
        onNextCamera: nextFn,
        jump: jumpFn,
        requestPlay: playFn,
        toggleFullscreen: fsFn,
        setMuted: muteFn,
      } = handlersRef.current;

      if (event.key === 'Escape') {
        if (document.fullscreenElement) {
          void document.exitFullscreen();
          return;
        }
        if (isVid) {
          setIsVideoFocused(false);
          return;
        }
        closeFn();
        return;
      }

      if (event.key === ' ') {
        if (target?.tagName !== 'BUTTON') {
          event.preventDefault();
          playFn();
        }
        return;
      }

      if (event.key === 'f' || event.key === 'F') {
        if (target?.tagName !== 'BUTTON') {
          event.preventDefault();
          fsFn();
        }
        return;
      }

      if (event.key === 'm' || event.key === 'M') {
        if (target?.tagName !== 'BUTTON') {
          event.preventDefault();
          muteFn(m => !m);
        }
        return;
      }

      if (event.key === 'ArrowLeft') {
        event.preventDefault();
        if (isVid) {
          jumpFn(-10);
        } else {
          prevFn?.();
        }
      } else if (event.key === 'ArrowRight') {
        event.preventDefault();
        if (isVid) {
          jumpFn(10);
        } else {
          nextFn?.();
        }
      } else if (event.key === 'ArrowUp') {
        event.preventDefault();
        prevFn?.();
      } else if (event.key === 'ArrowDown') {
        event.preventDefault();
        nextFn?.();
      }
    };

    window.addEventListener('keydown', handleGlobalKeyDown);
    return () => window.removeEventListener('keydown', handleGlobalKeyDown);
  }, []);

  if (!asset) {
    return (
      <div className="workspace-focus">
        <header>
          <div>
            <span className="eyebrow">{camera.name}</span>
            <h2>Chưa có video trong danh sách</h2>
          </div>
          <button className="quiet-button" onClick={onClose}>Quay lại lưới</button>
        </header>
        <p>Thêm video trong mục Quản lý camera để bắt đầu.</p>
      </div>
    );
  }

  const localDuration = duration > 0 ? duration : 0;
  const sliderMax = timelineComplete ? total : localDuration * 1000;
  const sliderValue = timelineComplete ? Math.min(total, offset + currentTime * 1000) : Math.min(sliderMax, currentTime * 1000);
  const localLabel = timelineComplete
    ? `Thời gian toàn danh sách · ${fmt(offset + currentTime * 1000)} / ${fmt(total)}`
    : localDuration > 0
    ? `Video hiện tại · ${fmt(currentTime * 1000)} / ${fmt(localDuration * 1000)}`
    : 'Không thể tua video hiện tại: chưa có thời lượng video';

  return (
    <section className="workspace-focus" aria-label={`Camera ${camera.name}`}>
      <header>
        <div>
          <h2>{camera.name}</h2>
        </div>
        <button className="quiet-button" onClick={onClose}>Quay lại lưới</button>
      </header>

      <div className="focus-stage" ref={focusStage}>
        <div
          ref={playerBoxRef}
          className={`focus-player-box ${isVideoFocused ? 'is-video-focused' : ''}`}
          style={playerWidth ? { width: `${playerWidth}px` } : undefined}
          onClick={() => setIsVideoFocused(true)}
        >
          <div className="focus-video" style={videoAspect ? { aspectRatio: `${videoAspect}` } : undefined}>
          {playable(asset) ? (
            <video
              key={`${asset.asset_id}-${retry}`}
              ref={video}
              autoPlay
              muted={muted}
              playsInline
              preload="metadata"
              style={{ objectFit: 'contain', objectPosition: 'center center' }}
              src={`${asset.media_url}${retry ? '?retry=' + retry : ''}`}
              onLoadedMetadata={event => {
                const player = event.currentTarget;
                if (player.videoWidth && player.videoHeight) {
                  const aspect = player.videoWidth / player.videoHeight;
                  videoAspectRef.current = aspect;
                  setVideoAspect(aspect);
                  updateSizeFn.current();
                }
                setDuration(Number.isFinite(player.duration) ? player.duration : 0);
                player.playbackRate = speed;
                player.muted = muted;
                const pending = seekPending.current;
                if (pending && pending.assetId === asset.asset_id && pending.generation === generation.current) {
                  player.currentTime = pending.timeSeconds;
                  seekPending.current = null;
                } else {
                  const saved = readCameraPlayback(camera.camera_id, camera);
                  if (saved?.assetId === asset.asset_id && saved.seconds < player.duration) player.currentTime = saved.seconds;
                }
                restoredVideo.current = player;
                setCurrentTime(player.currentTime);
                const autoplay = autoPlayPending.current;
                if (autoplay && autoplay.assetId === asset.asset_id && autoplay.generation === generation.current) {
                  autoPlayPending.current = null;
                }
                // Tự động phát khi tải xong để không bị dừng khi ấn vào xem chi tiết
                if (userPlayed.current) {
                  void player.play().then(() => {
                    setIsPlaying(true);
                  }).catch(() => {
                    // Trình duyệt có thể chặn âm thanh, video vẫn muted phát được
                  });
                }
              }}
              onDurationChange={event => setDuration(Number.isFinite(event.currentTarget.duration) ? event.currentTarget.duration : 0)}
              onTimeUpdate={event => {
                if (restoredVideo.current !== event.currentTarget) return;
                const seconds = event.currentTarget.currentTime;
                setCurrentTime(seconds);
                const wholeSecond = Math.floor(seconds);
                if (wholeSecond !== lastSavedSecond.current) {
                  lastSavedSecond.current = wholeSecond;
                  syncPlayback(asset.asset_id, seconds);
                } else if (shouldSyncCameraProgress(camera.camera_id, camera.viewer_id, asset.asset_id)) {
                  void saveWorkspaceCameraPlayback(camera.camera_id, asset.asset_id, seconds).catch(() => {});
                }
              }}
              onPlay={() => { userPlayed.current = true; setIsPlaying(true); }}
              onPause={event => {
                if (restoredVideo.current !== event.currentTarget) return;
                setIsPlaying(false);
                syncPlayback(asset.asset_id, event.currentTarget.currentTime, true);
                if (!event.currentTarget.ended && !autoPlayPending.current) userPlayed.current = false;
              }}
              onEnded={() => advance()}
              onError={event => { if (video.current === event.currentTarget) advance(asset.asset_id); }}
              aria-label={`${camera.name}: ${asset.title}`}
            />
          ) : (
            <div className="camera-preview-unavailable focus-unavailable" role="status">
              <span>Media hiện không sẵn sàng.</span>
              <button type="button" onClick={() => { onRefresh(); setError(false); }}>Tải lại danh mục</button>
            </div>
          )}

          <span className="camera-tile-name">{camera.name}</span>
          <span className="focus-timecode" aria-label={`${t('cameraRecordedTime')}: ${formatCameraTime(camera.recorded_start_time, currentTime)}`}>
            {formatCameraTime(camera.recorded_start_time, currentTime)}
          </span>

          {error && (
            <div className="focus-error" role="alert">
              Video không phát được hoặc định dạng không được hỗ trợ.{' '}
              <button onClick={() => { generation.current++; autoPlayPending.current = null; seekPending.current = null; setError(false); setRetry(value => value + 1); }}>
                Thử lại video
              </button>
              <button onClick={onRefresh}>Tải lại danh mục</button>
            </div>
          )}
        </div>

        <div className="global-scrub">
          <label className="sr-only" htmlFor={`timeline-${camera.camera_id}`}>{localLabel}</label>
          <input
            id={`timeline-${camera.camera_id}`}
            aria-label={localLabel}
            type="range"
            min={0}
            max={sliderMax || 1}
            value={sliderValue}
            disabled={timelineComplete ? total <= 0 : localDuration <= 0}
            onChange={event => seek(Number(event.target.value))}
          />
        </div>

        <div className="focus-controls" aria-label="Điều khiển phát video">
          <div className="focus-controls-left">
            <button
              type="button"
              className="focus-btn-icon"
              aria-label={muted ? 'Bật âm thanh' : 'Tắt tiếng'}
              title={muted ? 'Bật âm thanh (m)' : 'Tắt tiếng (m)'}
              aria-pressed={!muted}
              onClick={() => setMuted(value => !value)}
            >
              {muted ? (
                <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor">
                  <path d="M16.5 12c0-1.77-1.02-3.29-2.5-4.03v2.21l2.45 2.45c.03-.2.05-.41.05-.63zm2.5 0c0 .94-.2 1.82-.54 2.64l1.51 1.51C20.63 14.91 21 13.5 21 12c0-4.28-2.99-7.86-7-8.77v2.06c2.89.86 5 3.54 5 6.71zM4.27 3L3 4.27 7.73 9H3v6h4l5 5v-6.73l4.25 4.25c-.67.52-1.42.93-2.25 1.18v2.06c1.38-.31 2.63-.95 3.69-1.81L19.73 21 21 19.73l-9-9L4.27 3zM12 4L9.91 6.09 12 8.18V4z" />
                </svg>
              ) : (
                <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor">
                  <path d="M3 9v6h4l5 5V4L7 9H3zm13.5 3c0-1.77-1.02-3.29-2.5-4.03v8.05c1.48-.73 2.5-2.25 2.5-4.02zM14 3.23v2.06c2.89.86 5 3.54 5 6.71s-2.11 5.85-5 6.71v2.06c4.01-.91 7-4.49 7-8.77s-2.99-7.86-7-8.77z" />
                </svg>
              )}
            </button>
            <span className="focus-time-display">
              {timelineComplete
                ? `${fmt(offset + currentTime * 1000)} / ${fmt(total)}`
                : localDuration > 0
                ? `${fmt(currentTime * 1000)} / ${fmt(localDuration * 1000)}`
                : '0:00 / 0:00'}
            </span>
          </div>

          <div className="focus-controls-center">
            <button
              type="button"
              className="focus-btn-icon"
              disabled={!playable(asset)}
              onClick={() => jump(-10)}
              aria-label="Lùi 10 giây"
              title="Lùi 10 giây (-10s)"
            >
              <svg width="22" height="22" viewBox="0 0 24 24" fill="currentColor">
                <path d="M12 5V1L7 6l5 5V7c3.31 0 6 2.69 6 6s-2.69 6-6 6-6-2.69-6-6H4c0 4.42 3.58 8 8 8s8-3.58 8-8-3.58-8-8-8z" />
                <text x="12" y="15" textAnchor="middle" fontSize="6.5" fontWeight="bold" fill="currentColor" fontFamily="sans-serif">10</text>
              </svg>
            </button>

            <button
              type="button"
              className="focus-btn-icon focus-btn-play"
              disabled={!playable(asset)}
              aria-label={isPlaying ? 'Tạm dừng' : 'Phát'}
              title={isPlaying ? 'Tạm dừng (Space)' : 'Phát (Space)'}
              onClick={requestPlay}
            >
              {isPlaying ? (
                <svg width="22" height="22" viewBox="0 0 24 24" fill="currentColor">
                  <path d="M6 19h4V5H6v14zm8-14v14h4V5h-4z" />
                </svg>
              ) : (
                <svg width="22" height="22" viewBox="0 0 24 24" fill="currentColor" style={{ marginLeft: '2px' }}>
                  <path d="M8 5v14l11-7z" />
                </svg>
              )}
            </button>

            <button
              type="button"
              className="focus-btn-icon"
              disabled={!playable(asset)}
              onClick={() => jump(10)}
              aria-label="Tiến 10 giây"
              title="Tiến 10 giây (+10s)"
            >
              <svg width="22" height="22" viewBox="0 0 24 24" fill="currentColor">
                <path d="M12 5V1l5 5-5 5V7c-3.31 0-6 2.69-6 6s2.69 6 6 6 6-2.69 6-6h2c0 4.42-3.58 8-8 8s-8-3.58-8-8 3.58-8 8-8z" />
                <text x="12" y="15" textAnchor="middle" fontSize="6.5" fontWeight="bold" fill="currentColor" fontFamily="sans-serif">10</text>
              </svg>
            </button>
          </div>

          <div className="focus-controls-right">
            <label className="focus-speed-label" title="Tốc độ phát">
              <span className="sr-only">Tốc độ</span>
              <select className="focus-speed-select" value={speed} onChange={event => setSpeed(Number(event.target.value))}>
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
              <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor">
                <path d="M7 14H5v5h5v-2H7v-3zm-2-4h2V7h3V5H5v5zm12 7h-3v2h5v-5h-2v3zM14 5v2h3v3h2V5h-5z" />
              </svg>
            </button>
          </div>
        </div>
      </div>
    </div>
  </section>
  );
}
