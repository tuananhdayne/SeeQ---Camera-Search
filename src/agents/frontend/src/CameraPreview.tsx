import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { WorkspaceAsset, WorkspaceCamera } from './api';
import { saveWorkspaceCameraPlayback } from './api';
import { formatCameraTime, readCameraPlayback, saveCameraProgress, shouldSyncCameraProgress } from './cameraPlaybackState';
import { useI18n } from './locale';

type Props = { camera: WorkspaceCamera; assets: WorkspaceAsset[]; onRefresh: () => void; onPlayingChange: (playing: boolean) => void; onOpen: () => void; openLabel: string };
type PlaybackIssue = 'blocked' | 'media' | null;

export default function CameraPreview({ camera, assets, onRefresh, onPlayingChange, onOpen, openLabel }: Props) {
  const { t } = useI18n();
  const playlist = useMemo(() => camera.asset_ids.map(id => assets.find(asset => asset.asset_id === id)).filter((asset): asset is WorkspaceAsset => Boolean(asset)), [camera.asset_ids, assets]);
  const [position, setPosition] = useState(() => {
    const saved = readCameraPlayback(camera.camera_id, camera);
    const index = saved ? playlist.findIndex(item => item.asset_id === saved.assetId) : -1;
    return index >= 0 ? index : 0;
  });
  const [issue, setIssue] = useState<PlaybackIssue>(null);
  const [clockSeconds, setClockSeconds] = useState(0);
  const video = useRef<HTMLVideoElement>(null);
  const attemptedAsset = useRef<string | null>(null);
  const selectedAsset = useRef<string | null>(readCameraPlayback(camera.camera_id, camera)?.assetId ?? null);
  const lastSavedSecond = useRef(-1);
  const restoredVideo = useRef<HTMLVideoElement | null>(null);
  const playlistKey = playlist.map(asset => asset.asset_id).join('|');
  const asset = playlist[position] ?? null;
  const syncPlayback = useCallback((assetId: string, seconds: number, force = false) => {
    saveCameraProgress(camera.camera_id, camera.viewer_id, assetId, seconds);
    if (shouldSyncCameraProgress(camera.camera_id, camera.viewer_id, assetId, force)) {
      void saveWorkspaceCameraPlayback(camera.camera_id, assetId, seconds).catch(() => {});
    }
  }, [camera.camera_id]);

  useEffect(() => {
    const priorId = selectedAsset.current;
    const retained = priorId ? playlist.findIndex(item => item.asset_id === priorId) : -1;
    const next = retained >= 0 ? retained : Math.min(position, Math.max(0, playlist.length - 1));
    setPosition(next);
    setIssue(null);
    selectedAsset.current = playlist[next]?.asset_id ?? null;
    attemptedAsset.current = null;
    onPlayingChange(retained >= 0 && Boolean(video.current && !video.current.paused && !video.current.ended));
  }, [playlistKey]);

  useEffect(() => {
    selectedAsset.current = asset?.asset_id ?? null;
    attemptedAsset.current = null;
    lastSavedSecond.current = -1;
    setIssue(null);
    setClockSeconds(0);
    onPlayingChange(false);
    const saved = readCameraPlayback(camera.camera_id, camera);
    if (asset && saved?.assetId !== asset.asset_id) {
      if (saved) syncPlayback(asset.asset_id, 0, true);
      else saveCameraProgress(camera.camera_id, camera.viewer_id, asset.asset_id, 0);
    }
    const player = video.current;
    return () => {
      if (player && asset && restoredVideo.current === player) syncPlayback(asset.asset_id, player.currentTime, true);
      player?.pause();
    };
  }, [asset?.asset_id, camera.camera_id, syncPlayback]);

  const markPlayFailure = useCallback((problem: unknown, player: HTMLVideoElement, assetId: string) => {
    const name = problem instanceof DOMException ? problem.name : '';
    if (name === 'AbortError' || video.current !== player || selectedAsset.current !== assetId) return;
    if (name === 'NotAllowedError' || name === 'SecurityError') {
      setIssue('blocked');
      return;
    }
    setIssue('media');
    onPlayingChange(false);
  }, [onPlayingChange]);

  const attemptAutoplay = useCallback(() => {
    const player = video.current;
    if (!player || !asset || attemptedAsset.current === asset.asset_id || issue) return;
    attemptedAsset.current = asset.asset_id;
    player.muted = true;
    player.defaultMuted = true;
    player.playsInline = true;
    const result = player.play();
    if (result) void result.catch(problem => markPlayFailure(problem, player, asset.asset_id));
  }, [asset, issue, markPlayFailure]);

  const playAfterGesture = () => {
    const player = video.current;
    if (!player) return;
    setIssue(null);
    attemptedAsset.current = asset?.asset_id ?? null;
    if (asset) void player.play().catch(problem => markPlayFailure(problem, player, asset.asset_id));
  };

  const retryMedia = (event: React.MouseEvent<HTMLButtonElement>) => {
    event.stopPropagation();
    setIssue(null);
    attemptedAsset.current = null;
    video.current?.load();
    onRefresh();
  };

  const openCamera = () => {
    if (asset && video.current && restoredVideo.current === video.current) syncPlayback(asset.asset_id, video.current.currentTime, true);
    onOpen();
  };

  if (!asset || !asset.media_available || !asset.media_url) {
    return <><div className="camera-preview-unavailable" role="status"><span>{t('mediaUnavailable')}</span><button type="button" aria-label={t('refreshStatus')} title={t('refreshStatus')} onClick={event => { event.stopPropagation(); onRefresh(); }}>{t('retry')}</button></div><button type="button" className="camera-tile-full-open" onClick={openCamera} aria-label={openLabel} /></>;
  }

  return <>
    <video key={asset.asset_id} ref={video} muted autoPlay loop playsInline preload="metadata" src={asset.media_url} aria-label={`Xem trước ${camera.name}`}
      onLoadedMetadata={event => {
        const player = event.currentTarget;
        const saved = readCameraPlayback(camera.camera_id, camera);
        if (saved?.assetId === asset.asset_id && saved.seconds < player.duration) player.currentTime = saved.seconds;
        restoredVideo.current = player;
        setClockSeconds(Math.floor(player.currentTime));
      }}
      onTimeUpdate={event => {
        if (restoredVideo.current !== event.currentTarget) return;
        const seconds = event.currentTarget.currentTime;
        const wholeSecond = Math.floor(seconds);
        if (wholeSecond !== lastSavedSecond.current) {
          lastSavedSecond.current = wholeSecond;
          setClockSeconds(wholeSecond);
          syncPlayback(asset.asset_id, seconds);
        } else if (shouldSyncCameraProgress(camera.camera_id, camera.viewer_id, asset.asset_id)) {
          void saveWorkspaceCameraPlayback(camera.camera_id, asset.asset_id, seconds).catch(() => {});
        }
      }}
      onCanPlay={attemptAutoplay}
      onPlaying={() => { setIssue(null); onPlayingChange(true); }}
      onPause={event => {
        if (restoredVideo.current === event.currentTarget) syncPlayback(asset.asset_id, event.currentTarget.currentTime, true);
        onPlayingChange(false);
      }}
      onError={() => { setIssue('media'); onPlayingChange(false); }} />
    <span className="camera-preview-timecode" aria-label={`${t('cameraRecordedTime')}: ${formatCameraTime(camera.recorded_start_time, clockSeconds)}`}>
      {formatCameraTime(camera.recorded_start_time, clockSeconds)}
    </span>
    <button type="button" className="camera-tile-full-open" onClick={openCamera} aria-label={openLabel} />
    {issue && <div className="camera-preview-unavailable" role={issue === 'media' ? 'alert' : 'status'}>
      <span>{issue === 'blocked' ? 'Tự phát bị chặn' : 'Video không phát được'}</span>
      {issue === 'blocked'
        ? <button type="button" onClick={event => { event.stopPropagation(); playAfterGesture(); }}>Phát</button>
        : <button type="button" onClick={retryMedia}>Tải lại</button>}
    </div>}
  </>;
}
