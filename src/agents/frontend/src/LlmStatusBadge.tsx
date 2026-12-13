import { useEffect, useState } from 'react';
import { getLlmStatus, type LlmStatus } from './api';

interface LlmStatusBadgeProps {
  compact?: boolean;
  className?: string;
}

export default function LlmStatusBadge({ compact = false, className = '' }: LlmStatusBadgeProps) {
  const [status, setStatus] = useState<LlmStatus | null>(null);
  const [loading, setLoading] = useState(true);

  const fetchStatus = async () => {
    try {
      const res = await getLlmStatus(false);
      setStatus(res);
    } catch (err) {
      setStatus({
        online: false,
        model: 'Không xác định',
        error: err instanceof Error ? err.message : 'Lỗi kết nối máy chủ',
      });
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchStatus();
    // Tự động kiểm tra kết nối định kỳ mỗi 25 giây
    const interval = setInterval(fetchStatus, 25_000);
    return () => clearInterval(interval);
  }, []);

  const isOnline = status?.online ?? false;
  const statusColor = loading && !status ? 'yellow' : isOnline ? 'green' : 'red';

  return (
    <div
      className={`llm-status-badge status-${statusColor} ${compact ? 'is-compact' : ''} ${className}`}
      title={
        isOnline
          ? `LLM Đang kết nối (${status?.latency_ms ?? 0}ms)`
          : `LLM Mất kết nối: ${status?.error || 'Không phản hồi'}`
      }
      aria-label="Trạng thái kết nối LLM"
    >
      <span className={`llm-led-dot led-${statusColor}`} />
      <span className="llm-status-text">
        <span className="llm-status-state">{isOnline ? 'LLM Kết nối' : 'LLM Mất kết nối'}</span>
      </span>
      {isOnline && status?.latency_ms !== undefined && status.latency_ms !== null && !compact && (
        <span className="llm-latency-pill">{status.latency_ms}ms</span>
      )}
    </div>
  );
}
