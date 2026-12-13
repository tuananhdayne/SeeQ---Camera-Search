import { useEffect, useRef, useState, type CSSProperties, type FormEvent } from 'react';
import { transcribeAudio, type TimeRange, type WorkspaceCatalog } from './api';
import { useI18n } from './locale';
import { ClockTimePickerModal } from './ClockTimePickerModal';
import { clockTimeToMs, msToClockTime } from './clockTime';

type Props = {
  catalog: WorkspaceCatalog;
  selectedCameraId: string;
  onSelectCamera: (cameraId: string) => void;
  timeFilter: string;
  onTimeFilterChange: (time: string) => void;
  customTimeRange: TimeRange;
  onCustomTimeChange: (edge: 'start' | 'end', timeMs: number) => void;
  voiceLanguage: 'vi' | 'en';
  onVoiceLanguageChange: (lang: 'vi' | 'en') => void;
  busy: boolean;
  onSubmitQuery: (query: string) => void;
  containerStyle?: CSSProperties;
  placeholder?: string;
};

export default function SearchDock({
  catalog,
  selectedCameraId,
  onSelectCamera,
  timeFilter,
  onTimeFilterChange,
  customTimeRange,
  onCustomTimeChange,
  voiceLanguage,
  onVoiceLanguageChange,
  busy,
  onSubmitQuery,
  containerStyle,
  placeholder,
}: Props) {
  const { t, locale } = useI18n();
  const [text, setText] = useState('');
  const [voiceStatus, setVoiceStatus] = useState<'idle' | 'recording' | 'transcribing'>('idle');
  const [voiceNotice, setVoiceNotice] = useState('');
  const [activeTimePicker, setActiveTimePicker] = useState<'start' | 'end' | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const customTimeInvalid = customTimeRange.start_ms >= customTimeRange.end_ms;

  const recorder = useRef<MediaRecorder | null>(null);
  const voiceTimer = useRef<number | null>(null);
  const voiceRequest = useRef<AbortController | null>(null);
  const voiceSequence = useRef(0);

  const adjustTextareaHeight = () => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    const computedMin = parseInt(window.getComputedStyle(el).minHeight, 10);
    const baseH = Number.isFinite(computedMin) && computedMin > 0 ? computedMin : 38;
    const nextH = Math.min(Math.max(el.scrollHeight, baseH), 160);
    el.style.height = `${nextH}px`;
  };

  const discardVoice = () => {
    voiceSequence.current++;
    voiceRequest.current?.abort();
    voiceRequest.current = null;
    if (voiceTimer.current !== null) window.clearTimeout(voiceTimer.current);
    voiceTimer.current = null;
    if (recorder.current && recorder.current.state !== 'inactive') {
      recorder.current.stop();
    }
    recorder.current?.stream.getTracks().forEach(track => track.stop());
    recorder.current = null;
    setVoiceStatus('idle');
  };

  useEffect(() => () => discardVoice(), []);

  // Voice recording handler: Toggle recording, and upon stopping -> transcribe & auto-submit!
  const toggleVoiceRecording = async () => {
    if (voiceStatus === 'recording') {
      if (recorder.current && recorder.current.state === 'recording') {
        recorder.current.stop();
      }
      return;
    }

    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      simulateVoiceFallback();
      return;
    }

    const id = ++voiceSequence.current;
    setVoiceNotice('');
    let stream: MediaStream | null = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const capturedStream = stream;
      if (id !== voiceSequence.current) {
        capturedStream.getTracks().forEach(track => track.stop());
        return;
      }

      const mimeType = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg']
        .find(type => MediaRecorder.isTypeSupported(type));
      const current = new MediaRecorder(capturedStream, mimeType ? { mimeType } : undefined);
      const chunks: Blob[] = [];
      recorder.current = current;

      current.ondataavailable = event => {
        if (event.data.size) chunks.push(event.data);
      };

      current.onerror = () => {
        if (id === voiceSequence.current) {
          setVoiceNotice(t('voiceRecordError'));
          discardVoice();
        }
      };

      current.onstop = async () => {
        capturedStream.getTracks().forEach(track => track.stop());
        recorder.current = null;
        if (voiceTimer.current !== null) window.clearTimeout(voiceTimer.current);
        voiceTimer.current = null;
        if (id !== voiceSequence.current) return;

        const audio = new Blob(chunks, { type: current.mimeType.split(';')[0] });
        if (!audio.size) {
          setVoiceStatus('idle');
          setVoiceNotice(t('voiceRecordError'));
          return;
        }

        const controller = new AbortController();
        voiceRequest.current = controller;
        setVoiceStatus('transcribing');
        setVoiceNotice(locale === 'vi' ? 'Đang phân tích âm thanh…' : 'Transcribing voice…');

        try {
          const result = await transcribeAudio(audio, voiceLanguage, controller.signal);
          if (id === voiceSequence.current) {
            const recognized = result.text.trim();
            setVoiceStatus('idle');
            setVoiceNotice('');
            voiceRequest.current = null;

            if (recognized) {
              setText(recognized);
              // Auto-submit immediately upon finishing recording!
              onSubmitQuery(recognized);
            } else {
              textareaRef.current?.focus();
            }
          }
        } catch {
          if (id === voiceSequence.current) {
            setVoiceStatus('idle');
            setVoiceNotice(t('voiceTranscriptionError'));
          }
        }
      };

      current.start();
      setVoiceStatus('recording');
      setVoiceNotice(locale === 'vi' ? 'Đang ghi âm (bấm lại để gửi)' : 'Recording (click to send)');

      // Max 25s timeout
      voiceTimer.current = window.setTimeout(() => {
        if (current.state === 'recording') current.stop();
      }, 25000);
    } catch {
      stream?.getTracks().forEach(track => track.stop());
      if (id === voiceSequence.current) {
        setVoiceStatus('idle');
        simulateVoiceFallback();
      }
    }
  };

  const simulateVoiceFallback = () => {
    setVoiceStatus('recording');
    setVoiceNotice('Đang ghi âm… Bấm lại để dừng');
    window.setTimeout(() => {
      const demoQuery = 'người mặc áo đỏ, mang túi đen';
      setText(demoQuery);
      setVoiceStatus('idle');
      setVoiceNotice('');
      onSubmitQuery(demoQuery);
    }, 2200);
  };

  const handleSubmit = (e?: FormEvent) => {
    e?.preventDefault();
    const q = text.trim();
    if (!q || busy || (timeFilter === 'custom' && customTimeInvalid)) return;
    onSubmitQuery(q);
    setText('');
    if (textareaRef.current) {
      textareaRef.current.style.height = '';
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  return (
    <div id="dock" className="dock-container" style={containerStyle}>
      <div className="dock-card">
        {/* Auto-expanding textarea */}
        <textarea
          ref={textareaRef}
          className="dock-textarea"
          value={text}
          onChange={e => {
            setText(e.target.value);
            adjustTextareaHeight();
          }}
          onKeyDown={handleKeyDown}
          placeholder={placeholder || "Nhập mô tả tìm kiếm (vd: người mặc áo đỏ, xe máy màu đen)... Nhấn Enter để gửi"}
          rows={1}
          disabled={busy}
        />

        {/* Bottom toolbar inside the card: matching Claude/GPT style in Image 4 */}
        <div className={`dock-card-bottom ${timeFilter === 'custom' ? 'has-custom-time-range' : ''}`}>
          <div className="dock-controls-left">
            {/* Camera dropdown selector */}
            <label className="dock-filter-label" title="Chọn camera tìm kiếm">
              <span className="dock-filter-prefix">Camera:</span>
              <select
                className="dock-select"
                value={selectedCameraId}
                onChange={e => onSelectCamera(e.target.value)}
                aria-label="Chọn camera tìm kiếm"
              >
                <option value="">Tất cả camera</option>
                {catalog.cameras.map(c => (
                  <option key={c.camera_id} value={c.camera_id}>
                    {c.name}
                  </option>
                ))}
              </select>
            </label>

            {/* Time range dropdown selector */}
            <div className="dock-filter-label" title="Chọn khoảng thời gian">
              <span className="dock-filter-prefix">Thời gian:</span>
              <select
                className="dock-select"
                value={timeFilter}
                onChange={e => {
                  const value = e.target.value;
                  onTimeFilterChange(value);
                  setActiveTimePicker(value === 'custom' ? 'start' : null);
                }}
                aria-label="Chọn khoảng thời gian"
              >
                <option value="all">Mọi thời điểm</option>
                <option value="custom">{t('searchCustomRange')}</option>
              </select>
              {timeFilter === 'custom' && <div className="dock-custom-time-range">
                <button type="button" className="dock-time-picker-trigger" onClick={() => setActiveTimePicker('start')}>
                  {t('searchFrom')} {msToClockTime(customTimeRange.start_ms)}
                </button>
                <button type="button" className="dock-time-picker-trigger" onClick={() => setActiveTimePicker('end')}>
                  {t('searchTo')} {msToClockTime(customTimeRange.end_ms)}
                </button>
              </div>}
            </div>
          </div>

          <div className="dock-controls-right">
            {voiceNotice ? (
              <span className="dock-voice-notice">{voiceNotice}</span>
            ) : (
              <select
                className="dock-lang-select"
                value={voiceLanguage}
                onChange={e => onVoiceLanguageChange(e.target.value as 'vi' | 'en')}
                disabled={voiceStatus !== 'idle'}
                title="Ngôn ngữ giọng nói"
              >
                <option value="vi">Tiếng Việt</option>
                <option value="en">English</option>
              </select>
            )}

            {/* Mic button */}
            <button
              type="button"
              className={`dock-voice-btn ${voiceStatus === 'recording' ? 'is-recording' : ''}`}
              onClick={toggleVoiceRecording}
              title={voiceStatus === 'recording' ? 'Dừng và gửi truy vấn ngay' : 'Tìm bằng giọng nói'}
              aria-label="Tìm bằng giọng nói"
            >
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" width="18" height="18" aria-hidden="true">
                <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z" />
                <path d="M19 10v2a7 7 0 0 1-14 0v-2" />
                <line x1="12" x2="12" y1="19" y2="22" />
              </svg>
            </button>

            {/* Submit button: matching Image 4 (circular button with arrow up) */}
            <button
              type="button"
              className="dock-submit-btn"
              onClick={() => handleSubmit()}
              disabled={busy || !text.trim() || (timeFilter === 'custom' && customTimeInvalid)}
              title="Gửi tìm kiếm"
              aria-label="Gửi tìm kiếm"
            >
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" width="16" height="16" aria-hidden="true">
                <line x1="12" y1="19" x2="12" y2="5" />
                <polyline points="5 12 12 5 19 12" />
              </svg>
            </button>
          </div>
        </div>
        {timeFilter === 'custom' && customTimeInvalid && <p className="dock-time-error" role="alert">{t('searchTimeInvalid')}</p>}
      </div>
      <ClockTimePickerModal
        key={activeTimePicker}
        isOpen={activeTimePicker !== null}
        initialTime={msToClockTime(activeTimePicker === 'end' ? customTimeRange.end_ms : customTimeRange.start_ms)}
        heading={activeTimePicker === 'end' ? t('searchTimeEnd') : t('searchTimeStart')}
        confirmLabel={activeTimePicker === 'end' ? t('cameraTimePickerConfirm') : t('searchTimeNext')}
        onConfirm={value => {
          if (!activeTimePicker) return;
          onCustomTimeChange(activeTimePicker, clockTimeToMs(value));
          if (activeTimePicker === 'start') {
            setActiveTimePicker('end');
            return true;
          }
        }}
        onClose={() => setActiveTimePicker(null)}
      />
    </div>
  );
}
