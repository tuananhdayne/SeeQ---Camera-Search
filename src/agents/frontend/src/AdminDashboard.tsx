import { useCallback, useEffect, useState } from 'react';
import { getAdminDashboard, signOut, type AdminDashboardData, type WorkspaceCatalog } from './api';
import { useI18n } from './locale';
import { navigateTo } from './navigation';

export default function AdminDashboard({ catalog }: { catalog: WorkspaceCatalog | null }) {
  const { locale } = useI18n();
  const vi = locale === 'vi';
  const [data, setData] = useState<AdminDashboardData | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState('');

  const loadData = useCallback((force = false) => {
    if (force) setRefreshing(true);
    else setLoading(true);
    setError('');

    getAdminDashboard(force)
      .then(setData)
      .catch(problem => setError(problem instanceof Error ? problem.message : String(problem)))
      .finally(() => {
        setLoading(false);
        setRefreshing(false);
      });
  }, []);

  useEffect(() => {
    loadData();
    const interval = window.setInterval(() => loadData(false), 15_000);
    return () => window.clearInterval(interval);
  }, [loadData]);

  // Aggregate video stats from catalog
  const totalVideos = catalog?.assets.length ?? 0;
  const readyVideos = catalog?.assets.filter(a => a.processing_status === 'indexed_mock' || a.processing_status === 'partial' || a.media_available).length ?? 0;
  const processingVideos = catalog?.assets.filter(a => a.processing_status === 'processing' || a.processing_status === 'pending').length ?? 0;
  const failedVideos = catalog?.assets.filter(a => a.processing_status === 'failed').length ?? 0;
  const totalCameras = catalog?.cameras.length ?? 0;

  // Total duration in hours / minutes
  const totalDurationMs = catalog?.assets.reduce((acc, a) => acc + (a.duration_ms ?? 0), 0) ?? 0;
  const totalDurationMin = Math.round(totalDurationMs / 60000);

  return (
    <section className="workspace-view admin-dashboard">
      <div className="workspace-heading">
        <div>
          <h1>{vi ? 'Tổng quan hệ thống' : 'System Dashboard'}</h1>
        </div>
        <button
          type="button"
          className="secondary-button"
          onClick={() => loadData(true)}
          disabled={loading || refreshing}
        >
          {refreshing ? (vi ? 'Đang kiểm tra…' : 'Checking…') : (vi ? 'Kiểm tra lại' : 'Refresh status')}
        </button>
      </div>

      {error && (
        <div className="admin-forbidden-banner" role="alert">
          <div className="admin-forbidden-content">
            <strong>⚠️ {error}</strong>
            <p>
              {vi
                ? 'Dữ liệu Bảng điều khiển Quản trị chỉ khả dụng cho tài khoản Quản trị viên (Admin). Nếu bạn đang dùng tài khoản Nhân viên, hãy chuyển sang tài khoản Quản trị.'
                : 'Dashboard data is only accessible to administrator accounts. Please sign in with an Admin account.'}
            </p>
          </div>
          <div className="admin-forbidden-actions">
            <button type="button" className="primary-button" onClick={() => navigateTo('/app/live')}>
              {vi ? 'Về màn hình Tìm kiếm' : 'Go to Search (Live)'}
            </button>
            <button
              type="button"
              className="secondary-button"
              onClick={() => {
                void signOut().then(() => window.location.replace('/login/admin'));
              }}
            >
              {vi ? 'Đăng nhập Quản trị viên' : 'Sign in as Admin'}
            </button>
          </div>
        </div>
      )}

      {/* KPI Cards */}
      <div className="account-stats dashboard-stats" role="group" aria-label={vi ? 'Thống kê tổng quan' : 'Platform overview'}>
        <article className="account-stat-card dashboard-stat-card stat-video is-total" onClick={() => navigateTo('/app/videos')} style={{ cursor: 'pointer' }}>
          <span className="account-stat-icon" aria-hidden="true">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
              <rect x="3" y="7" width="18" height="13" rx="2" />
              <path d="m3 7 3-4h12l3 4" />
            </svg>
          </span>
          <div>
            <span>{vi ? 'Tổng số Video' : 'Total Videos'}</span>
            <strong>{totalVideos}</strong>
            <small className="stat-subtext">
              {readyVideos} {vi ? 'sẵn sàng' : 'ready'}{processingVideos > 0 ? ` · ${processingVideos} ${vi ? 'đang xử lý' : 'processing'}` : ''}
            </small>
          </div>
        </article>

        <article className="account-stat-card dashboard-stat-card stat-camera" onClick={() => navigateTo('/app/cameras')} style={{ cursor: 'pointer' }}>
          <span className="account-stat-icon" aria-hidden="true">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
              <rect x="3" y="4" width="18" height="16" rx="2" />
              <path d="M3 9h18M8 4v5" />
            </svg>
          </span>
          <div>
            <span>{vi ? 'Camera giám sát' : 'Active Cameras'}</span>
            <strong>{totalCameras}</strong>
            <small className="stat-subtext">
              ~{totalDurationMin} {vi ? 'phút video đã nạp' : 'min footage'}
            </small>
          </div>
        </article>

        <article className="account-stat-card dashboard-stat-card stat-user" onClick={() => navigateTo('/app/accounts')} style={{ cursor: 'pointer' }}>
          <span className="account-stat-icon" aria-hidden="true">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
              <circle cx="9" cy="8" r="3.2" />
              <path d="M2.8 20a6.2 6.2 0 0 1 12.4 0M16 5.5a3 3 0 0 1 0 5.7M17 14a5.3 5.3 0 0 1 4.2 5.2" />
            </svg>
          </span>
          <div>
            <span>{vi ? 'Người dùng & Nhân viên' : 'Users & Staff'}</span>
            <strong>{data ? data.users.total : '—'}</strong>
            <small className="stat-subtext">
              {data ? `${data.users.staff_active} ${vi ? 'nhân viên' : 'staff'} · ${data.users.admins} admin` : '—'}
            </small>
          </div>
        </article>

        <article
          className="account-stat-card dashboard-stat-card stat-request"
          onClick={() => navigateTo('/app/requests')}
          style={{
            cursor: 'pointer',
            borderColor: data && data.requests.pending > 0 ? 'var(--warn)' : undefined,
          }}
        >
          <span
            className="account-stat-icon"
            style={{
              color: data && data.requests.pending > 0 ? 'var(--warn)' : undefined,
              borderColor: data && data.requests.pending > 0 ? 'var(--warn)' : undefined,
            }}
            aria-hidden="true"
          >
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
              <rect x="5" y="3" width="14" height="18" rx="2" />
              <path d="M8 9h8M8 13h8M8 17h5" />
            </svg>
          </span>
          <div>
            <span>{vi ? 'Yêu cầu mở video' : 'Access Requests'}</span>
            <strong style={{ color: data && data.requests.pending > 0 ? 'var(--warn)' : undefined }}>
              {data ? data.requests.total : '—'}
            </strong>
            <small style={{ color: 'var(--text-dim)', fontSize: '11px', marginTop: '2px' }}>
              {data && data.requests.pending > 0 ? (
                <span style={{ color: 'var(--warn)', fontWeight: 600 }}>
                  ⚠️ {data.requests.pending} {vi ? 'chờ phê duyệt' : 'pending'}
                </span>
              ) : (
                `${data ? data.requests.approved : 0} ${vi ? 'đã duyệt' : 'approved'}`
              )}
            </small>
          </div>
        </article>
      </div>

      {/* AI Models & Infra Grid */}
      <div className="dashboard-grid">
        {/* LLM Card */}
        <article className="dashboard-card card-llm">
          <div className="dashboard-card-header">
            <div className="dashboard-card-title">
              <span className="dashboard-card-icon" style={{ background: 'rgba(99, 102, 241, 0.16)', color: '#818cf8' }}>
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
                  <path d="M12 2a10 10 0 0 1 10 10c0 5.5-4.5 10-10 10S2 17.5 2 12A10 10 0 0 1 12 2Z" />
                  <path d="m9 12 2 2 4-4" />
                </svg>
              </span>
              <div>
                <h2>{vi ? 'Mô hình Ngôn ngữ (LLM)' : 'Language Model (LLM)'}</h2>
                <small>{vi ? 'Phân tích câu hỏi, trích xuất thuộc tính & giao tiếp AI Agent' : 'Query parsing & agent reasoning'}</small>
              </div>
            </div>
            <span className={`dashboard-status-pill ${data?.llm.online ? 'is-online' : 'is-offline'}`}>
              <span className="status-dot" />
              {data ? (data.llm.online ? (vi ? 'Đang kết nối' : 'Connected') : (vi ? 'Mất kết nối' : 'Offline')) : '—'}
            </span>
          </div>

          <dl className="dashboard-details-list">
            <div>
              <dt>{vi ? 'Mô hình hoạt động' : 'Active Model'}</dt>
              <dd><code>{data?.llm.model || 'gpt-4o-mini / gemini-2.5-flash'}</code></dd>
            </div>
            <div>
              <dt>{vi ? 'Độ trễ phản hồi' : 'Latency'}</dt>
              <dd>{data?.llm.latency_ms ? `${data.llm.latency_ms} ms` : (vi ? 'Chưa đo' : 'N/A')}</dd>
            </div>
            <div>
              <dt>{vi ? 'Cổng kết nối (Endpoint)' : 'Endpoint'}</dt>
              <dd><code>{data?.llm.endpoint || 'OpenAI / Gemini Cloud API'}</code></dd>
            </div>
            {data?.llm.error && (
              <div>
                <dt style={{ color: 'var(--danger)' }}>{vi ? 'Thông báo lỗi' : 'Error detail'}</dt>
                <dd style={{ color: 'var(--danger)' }}>{data.llm.error}</dd>
              </div>
            )}
          </dl>
        </article>

        {/* VLM & Vision Model Card */}
        <article className="dashboard-card card-vlm">
          <div className="dashboard-card-header">
            <div className="dashboard-card-title">
              <span className="dashboard-card-icon" style={{ background: 'rgba(16, 185, 129, 0.16)', color: '#10b981' }}>
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
                  <path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z" />
                  <circle cx="12" cy="12" r="3" />
                </svg>
              </span>
              <div>
                <h2>{vi ? 'Mô hình Thị giác (VLM & Pipeline)' : 'Vision Models (VLM & Pipeline)'}</h2>
                <small>{vi ? 'Trích xuất đặc trưng người, phương tiện và theo vết video' : 'Visual attributes & tracking engine'}</small>
              </div>
            </div>
            <span className={`dashboard-status-pill ${data?.vlm.online ? 'is-online' : 'is-ready'}`}>
              <span className="status-dot" />
              {data?.vlm.online ? (vi ? 'Đang kết nối VLM' : 'VLM Online') : (vi ? 'Pipeline sẵn sàng' : 'Pipeline Ready')}
            </span>
          </div>

          <dl className="dashboard-details-list">
            <div>
              <dt>{vi ? 'Mô hình VLM Người' : 'Person VLM'}</dt>
              <dd><code>{data?.vlm.model || 'qwen/qwen3-vl-4b'}</code></dd>
            </div>
            <div>
              <dt>{vi ? 'Cổng kết nối VLM' : 'VLM Endpoint'}</dt>
              <dd><code>{data?.vlm.endpoint || 'http://localhost:1234/v1'}</code></dd>
            </div>
            <div>
              <dt>{vi ? 'Nhận diện phương tiện' : 'Vehicle Color'}</dt>
              <dd><code>{data?.vlm.vehicle_color_model || 'Intel OMZ 0042 (OpenVINO)'}</code></dd>
            </div>
            <div>
              <dt>{vi ? 'Phát hiện & Theo vết' : 'Tracking & ReID'}</dt>
              <dd><code>{data?.vlm.tracking_model || 'YOLOv8 + OSNet ReID'}</code></dd>
            </div>
            <div>
              <dt>{vi ? 'Thiết bị tăng tốc' : 'Compute Device'}</dt>
              <dd><code>{data?.vlm.device?.toUpperCase() || 'AUTO'}</code></dd>
            </div>
          </dl>
        </article>

        {/* Vector DB (Qdrant) Card */}
        <article className="dashboard-card card-qdrant">
          <div className="dashboard-card-header">
            <div className="dashboard-card-title">
              <span className="dashboard-card-icon" style={{ background: 'rgba(245, 158, 11, 0.16)', color: '#f59e0b' }}>
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
                  <path d="M4 6c0-1.7 3.6-3 8-3s8 1.3 8 3v12c0 1.7-3.6 3-8 3s-8-1.3-8-3V6Z" />
                  <path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3" />
                </svg>
              </span>
              <div>
                <h2>{vi ? 'Cơ sở dữ liệu Vector (Qdrant)' : 'Vector Database (Qdrant)'}</h2>
                <small>{vi ? 'Lưu trữ & tra cứu đặc trưng tìm kiếm ngữ nghĩa' : 'Vector similarity search & indexing'}</small>
              </div>
            </div>
            <span className={`dashboard-status-pill ${data?.qdrant.status === 'connected' ? 'is-online' : 'is-offline'}`}>
              <span className="status-dot" />
              {data?.qdrant.status !== 'connected'
                ? (vi ? 'Chưa kết nối' : 'Offline')
                : data.qdrant.collection_status === 'not_initialized'
                  ? (vi ? 'Đã kết nối · Chưa lập chỉ mục' : 'Connected · Not indexed')
                  : (vi ? 'Hoạt động' : 'Operational')}
            </span>
          </div>

          <dl className="dashboard-details-list">
            <div>
              <dt>{vi ? 'Bộ sưu tập (Collection)' : 'Collection'}</dt>
              <dd><code>{data?.qdrant.collection || 'person_tracks'}</code></dd>
            </div>
            <div>
              <dt>{vi ? 'Số vector đã lập chỉ mục' : 'Indexed Points'}</dt>
              <dd><strong>{data?.qdrant.points_count?.toLocaleString() ?? 0} {vi ? 'điểm vector' : 'vectors'}</strong></dd>
            </div>
            <div>
              <dt>{vi ? 'Mô hình Embedding' : 'Embedding Model'}</dt>
              <dd><code>paraphrase-multilingual-MiniLM-L12-v2</code></dd>
            </div>
            <div>
              <dt>{vi ? 'Trạng thái lập chỉ mục' : 'Index Status'}</dt>
              <dd>
                {data?.qdrant.collection_status === 'not_initialized'
                  ? (vi ? 'Collection sẽ được tạo khi lập chỉ mục video đầu tiên' : 'Collection will be created when the first video is indexed')
                  : data?.qdrant.collection_status === 'ready'
                    ? (vi ? 'Sẵn sàng' : 'Ready')
                    : data?.qdrant.status === 'connected'
                      ? (vi ? 'Đang chờ' : 'Waiting')
                      : (vi ? 'Không khả dụng' : 'Unavailable')}
              </dd>
            </div>
          </dl>
        </article>

        {/* Worker & Task Queue Card */}
        <article className="dashboard-card card-worker">
          <div className="dashboard-card-header">
            <div className="dashboard-card-title">
              <span className="dashboard-card-icon" style={{ background: 'rgba(239, 68, 68, 0.16)', color: '#ef4444' }}>
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
                  <rect x="2" y="3" width="20" height="14" rx="2" />
                  <path d="M8 21h8M12 17v4" />
                </svg>
              </span>
              <div>
                <h2>{vi ? 'Hàng đợi & Worker nền' : 'Task Queue & Workers'}</h2>
                <small>{vi ? 'Điều phối xử lý video, làm mờ mặt và lập chỉ mục' : 'Background processing pipeline'}</small>
              </div>
            </div>
            <span className={`dashboard-status-pill ${data?.redis.status === 'connected' || data?.redis.status === 'local' ? 'is-online' : 'is-offline'}`}>
              <span className="status-dot" />
              {data?.redis.status === 'connected' ? 'Redis (RQ)' : (vi ? 'Hàng đợi In-Process' : 'In-Process')}
            </span>
          </div>

          <dl className="dashboard-details-list">
            <div>
              <dt>{vi ? 'Cơ chế xử lý tác vụ' : 'Backend Queue'}</dt>
              <dd><code>{data?.redis.backend?.toUpperCase() || 'LOCAL'}</code></dd>
            </div>
            <div>
              <dt>{vi ? 'Trạng thái Redis' : 'Redis Status'}</dt>
              <dd>{data?.redis.status === 'connected' ? (vi ? 'Đã kết nối' : 'Connected') : (vi ? 'Không kích hoạt' : 'Disabled')}</dd>
            </div>
            <div>
              <dt>{vi ? 'Video gặp sự cố' : 'Failed Tasks'}</dt>
              <dd>
                {failedVideos > 0 ? (
                  <span style={{ color: 'var(--danger)', fontWeight: 600 }}>{failedVideos} {vi ? 'video lỗi' : 'failed'}</span>
                ) : (
                  vi ? '0 video lỗi' : 'None'
                )}
              </dd>
            </div>
          </dl>
        </article>
      </div>

      {/* Quick Navigation Panel */}
      <article className="account-list-panel dashboard-shortcuts">
        <h2 style={{ margin: '0 0 14px', fontSize: '16.5px', fontWeight: 700 }}>{vi ? 'Lối tắt tác vụ Quản trị' : 'Quick Admin Actions'}</h2>
        <div className="dashboard-shortcut-buttons">
          <button type="button" className="dashboard-shortcut-btn shortcut-requests" onClick={() => navigateTo('/app/requests')}>
            📋 {vi ? 'Xử lý yêu cầu truy cập' : 'Review Access Requests'} {data && data.requests.pending > 0 && `(${data.requests.pending})`}
          </button>
          <button type="button" className="dashboard-shortcut-btn shortcut-jobs" onClick={() => navigateTo('/app/jobs')}>
            ⚙️ {vi ? 'Xem tiến trình xử lý video' : 'Video Processing Jobs'}
          </button>
          <button type="button" className="dashboard-shortcut-btn shortcut-videos" onClick={() => navigateTo('/app/videos')}>
            📁 {vi ? 'Kho video & Tải lên' : 'Video Library & Upload'}
          </button>
          <button type="button" className="dashboard-shortcut-btn shortcut-accounts" onClick={() => navigateTo('/app/accounts')}>
            👥 {vi ? 'Quản lý tài khoản nhân viên' : 'Staff Accounts'}
          </button>
        </div>
      </article>
    </section>
  );
}
