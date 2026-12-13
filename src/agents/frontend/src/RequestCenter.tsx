import { useCallback, useEffect, useRef, useState } from 'react';
import {
  decideAccessRequest,
  getAccessRequests,
  getRequestHistory,
  revokeAccessRequest,
  type AccessRequest,
  type RequestEvent,
  type WorkspaceCatalog,
} from './api';
import { useI18n } from './locale';
import AccessRequestModal from './AccessRequestModal';

const when = (val: string | number | null, locale: string) => {
  if (!val) return '—';
  const date = typeof val === 'number' ? new Date(val * 1000) : new Date(val);
  return isNaN(date.getTime()) ? String(val) : date.toLocaleString(locale === 'vi' ? 'vi-VN' : 'en-US');
};

const minute = (ms: number) =>
  `${String(Math.floor(ms / 60000)).padStart(2, '0')}:${String(Math.floor(ms / 1000) % 60).padStart(2, '0')}`;

const labels: Record<AccessRequest['status'], { vi: string; en: string }> = {
  pending: { vi: 'Chờ duyệt', en: 'Pending' },
  approved: { vi: 'Đã duyệt', en: 'Approved' },
  rejected: { vi: 'Từ chối', en: 'Rejected' },
  expired: { vi: 'Hết hạn', en: 'Expired' },
  revoked: { vi: 'Đã thu hồi', en: 'Revoked' },
};

export default function RequestCenter({
  role,
  catalog,
}: {
  role: 'staff' | 'admin';
  catalog: WorkspaceCatalog | null;
}) {
  const { locale } = useI18n();
  const [items, setItems] = useState<AccessRequest[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [busyId, setBusyId] = useState<string | null>(null);
  const [filter, setFilter] = useState<'all' | 'pending' | 'resolved'>(role === 'admin' ? 'pending' : 'all');
  const [action, setAction] = useState<{ id: string; decision: 'approved' | 'rejected' | 'revoked' } | null>(null);
  const [decisionReason, setDecisionReason] = useState('');
  const [hours, setHours] = useState(24);
  const [historyId, setHistoryId] = useState<string | null>(null);
  const [histories, setHistories] = useState<Record<string, RequestEvent[]>>({});
  const [historyFailure, setHistoryFailure] = useState('');
  const [previewId, setPreviewId] = useState<string | null>(null);
  const [previewError, setPreviewError] = useState(false);
  const [createModalOpen, setCreateModalOpen] = useState(false);
  const refreshController = useRef<AbortController | null>(null);
  const decidingRef = useRef(false);
  const vi = locale === 'vi';

  const refresh = useCallback((silent = false) => {
    if (silent && (refreshController.current || decidingRef.current)) return;
    refreshController.current?.abort();
    const controller = new AbortController();
    refreshController.current = controller;
    if (!silent) {
      setLoading(true);
      setError('');
    }
    getAccessRequests(controller.signal)
      .then(result => { if (!controller.signal.aborted) setItems(result); })
      .catch(problem => { if (!controller.signal.aborted) setError(problem instanceof Error ? problem.message : String(problem)); })
      .finally(() => {
        if (refreshController.current === controller) {
          refreshController.current = null;
          setLoading(false);
        }
      });
  }, []);

  useEffect(() => {
    refresh();
    const update = () => { if (document.visibilityState === 'visible') refresh(true); };
    const timer = window.setInterval(update, 15_000);
    window.addEventListener('focus', update);
    document.addEventListener('visibilitychange', update);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener('focus', update);
      document.removeEventListener('visibilitychange', update);
      refreshController.current?.abort();
      refreshController.current = null;
    };
  }, [refresh]);

  const decide = async (item: AccessRequest, decision: 'approved' | 'rejected' | 'revoked') => {
    if (decisionReason.trim().length < 3 || decidingRef.current) return;
    decidingRef.current = true;
    refreshController.current?.abort();
    refreshController.current = null;
    setLoading(false);
    setBusyId(item.id);
    setError('');
    setNotice('');
    try {
      const updated =
        decision === 'revoked'
          ? await revokeAccessRequest(item.id, decisionReason.trim())
          : await decideAccessRequest(item.id, decision, decisionReason.trim(), hours);
      setItems(previous => previous.map(current => (current.id === item.id ? updated : current)));
      setHistories(previous => {
        const next = { ...previous };
        delete next[item.id];
        return next;
      });
      setNotice(vi ? 'Đã lưu quyết định thành công.' : 'Decision saved successfully.');
      setAction(null);
      setDecisionReason('');
      setHistoryId(null);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : String(problem));
      decidingRef.current = false;
      refresh(true);
    } finally {
      decidingRef.current = false;
      setBusyId(null);
    }
  };

  const visible = items.filter(item =>
    filter === 'all' ? true : filter === 'pending' ? item.status === 'pending' : item.status !== 'pending',
  );

  const toggleHistory = (id: string) => {
    if (historyId === id) {
      setHistoryId(null);
      return;
    }
    setHistoryId(id);
    setHistoryFailure('');
    if (!histories[id]) {
      void getRequestHistory(id)
        .then(events => setHistories(previous => ({ ...previous, [id]: events })))
        .catch(problem => setHistoryFailure(problem instanceof Error ? problem.message : String(problem)));
    }
  };

  const pendingCount = items.filter(i => i.status === 'pending').length;
  const approvedCount = items.filter(i => i.status === 'approved').length;
  const otherCount = items.filter(i => i.status !== 'pending' && i.status !== 'approved').length;

  return (
    <section className="workspace-view request-center">
      <div className="workspace-heading">
        <div>
          <h1>{role === 'admin' ? (vi ? 'Quản lý yêu cầu' : 'Access Request Management') : (vi ? 'Yêu cầu của tôi' : 'My Access Requests')}</h1>
        </div>
        <div style={{ display: 'flex', gap: '10px', alignItems: 'center' }}>
          {catalog && (
            <button
              type="button"
              className="primary-button create-request-btn"
              onClick={() => setCreateModalOpen(true)}
            >
              ＋ {vi ? 'Tạo yêu cầu mới' : 'Create request'}
            </button>
          )}
          <button type="button" className="secondary-button" onClick={() => refresh()} disabled={loading || busyId !== null}>
            {vi ? 'Làm mới' : 'Refresh'}
          </button>
        </div>
      </div>

      <div className="account-stats request-stats" role="group" aria-label={vi ? 'Thống kê yêu cầu' : 'Request statistics'}>
        <article className="account-stat-card is-total">
          <span className="account-stat-icon" aria-hidden="true">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
              <rect x="5" y="3" width="14" height="18" rx="2" />
              <path d="M8 9h8M8 13h8M8 17h5" />
            </svg>
          </span>
          <div>
            <span>{vi ? 'Tổng yêu cầu' : 'Total requests'}</span>
            <strong>{loading ? '—' : items.length}</strong>
          </div>
        </article>
        <article className="account-stat-card" style={{ borderColor: pendingCount > 0 ? 'var(--warn)' : undefined }}>
          <span className="account-stat-icon" style={{ color: 'var(--warn)', borderColor: pendingCount > 0 ? 'var(--warn)' : undefined }} aria-hidden="true">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
              <circle cx="12" cy="12" r="9" />
              <path d="M12 7v5l3 2" />
            </svg>
          </span>
          <div>
            <span>{vi ? 'Chờ duyệt' : 'Pending review'}</span>
            <strong style={{ color: pendingCount > 0 ? 'var(--warn)' : undefined }}>{loading ? '—' : pendingCount}</strong>
          </div>
        </article>
        <article className="account-stat-card is-active">
          <span className="account-stat-icon" aria-hidden="true">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
              <circle cx="12" cy="12" r="9" />
              <path d="m8 12 2.6 2.6L16.5 9" />
            </svg>
          </span>
          <div>
            <span>{vi ? 'Đã duyệt' : 'Approved'}</span>
            <strong>{loading ? '—' : approvedCount}</strong>
          </div>
        </article>
        <article className="account-stat-card is-disabled">
          <span className="account-stat-icon" aria-hidden="true">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
              <circle cx="12" cy="12" r="9" />
              <path d="M9 9l6 6m0-6-6 6" />
            </svg>
          </span>
          <div>
            <span>{vi ? 'Đã xử lý khác' : 'Other status'}</span>
            <strong>{loading ? '—' : otherCount}</strong>
          </div>
        </article>
      </div>

      {error && <p className="account-feedback is-error" role="alert">{error}</p>}
      {notice && <p className="account-feedback" role="status">{notice}</p>}

      <section className="account-list-panel request-list-panel">
        <div className="request-toolbar">
          <div className="request-filter-tabs" role="tablist" aria-label={vi ? 'Bộ lọc trạng thái' : 'Status filter'}>
            <button
              type="button"
              className={`request-filter-btn ${filter === 'pending' ? 'active' : ''}`}
              onClick={() => setFilter('pending')}
            >
              {vi ? 'Chờ duyệt' : 'Pending'} {pendingCount > 0 && <span className="filter-badge">{pendingCount}</span>}
            </button>
            <button
              type="button"
              className={`request-filter-btn ${filter === 'all' ? 'active' : ''}`}
              onClick={() => setFilter('all')}
            >
              {vi ? 'Tất cả' : 'All'} ({items.length})
            </button>
            <button
              type="button"
              className={`request-filter-btn ${filter === 'resolved' ? 'active' : ''}`}
              onClick={() => setFilter('resolved')}
            >
              {vi ? 'Đã xử lý' : 'Resolved'} ({items.length - pendingCount})
            </button>
          </div>
        </div>

        {loading ? (
          <div className="request-empty-state">
            <span className="pending-dot" />
            <p>{vi ? 'Đang tải danh sách yêu cầu…' : 'Loading requests…'}</p>
          </div>
        ) : visible.length === 0 ? (
          <div className="request-empty-state">
            <div className="request-empty-icon" aria-hidden="true">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                <rect x="5" y="3" width="14" height="18" rx="2" />
                <path d="M9 7h6M9 11h6M9 15h4" />
              </svg>
            </div>
            <h2>{vi ? 'Chưa có yêu cầu nào trong mục này' : 'No requests in this group'}</h2>
            <p>
              {role === 'admin'
                ? (vi ? 'Yêu cầu truy cập mới từ nhân viên sẽ hiển thị tại đây để quản trị viên phê duyệt.' : 'New access requests from staff members will appear here.')
                : (vi ? 'Bạn có thể gửi yêu cầu xem video không làm mờ từ chi tiết bằng chứng trong bảng Tìm kiếm.' : 'You can submit requests from evidence details in the Search panel.')}
            </p>
            {catalog && role === 'staff' && (
              <button
                type="button"
                className="primary-button"
                style={{ marginTop: '14px' }}
                onClick={() => setCreateModalOpen(true)}
              >
                ＋ {vi ? 'Tạo yêu cầu mới' : 'Create new request'}
              </button>
            )}
          </div>
        ) : (
          <div className="request-list">
            {visible.map(item => {
              const camera = catalog?.cameras.find(c => c.camera_id === item.camera_id)
                ?? catalog?.cameras.find(c => c.asset_ids.includes(item.asset_id));
              const asset = catalog?.assets.find(a => a.asset_id === item.asset_id);
              const cameraTitle = camera?.name ?? asset?.title ?? item.camera_id;

              return (
                <article className="request-card" key={item.id}>
                  <div className="request-card-header">
                    <div>
                      <span className="request-kicker">{cameraTitle}</span>
                      <h2 className="request-time-span">
                        {minute(item.start_ms)} – {minute(item.end_ms)}
                      </h2>
                    </div>
                    <span className={`request-badge status-${item.status}`}>
                      {labels[item.status][locale]}
                    </span>
                  </div>

                  <div className="request-reason-box">
                    <strong>{vi ? 'Lý do yêu cầu:' : 'Reason:'}</strong>
                    <p>{item.reason}</p>
                  </div>

                  <dl className="request-meta-grid">
                    <div>
                      <dt>{vi ? 'Gửi lúc' : 'Submitted'}</dt>
                      <dd>{when(item.created_at, locale)}</dd>
                    </div>
                    {role === 'admin' && (
                      <div>
                        <dt>{vi ? 'Người gửi' : 'Requester'}</dt>
                        <dd>
                          <strong>{item.requester_name || item.requester_id}</strong>
                          {item.requester_email ? ` (${item.requester_email})` : ''}
                        </dd>
                      </div>
                    )}
                    {item.case_reference && (
                      <div>
                        <dt>{vi ? 'Mã vụ việc' : 'Case ref'}</dt>
                        <dd><code>{item.case_reference}</code></dd>
                      </div>
                    )}
                    {item.expires_at && (
                      <div>
                        <dt>{vi ? 'Hạn quyền' : 'Expires at'}</dt>
                        <dd>{when(item.expires_at, locale)}</dd>
                      </div>
                    )}
                  </dl>

                  {item.decision_reason && (
                    <div className="request-decision-banner">
                      <strong>{vi ? 'Ý kiến phê duyệt:' : 'Decision note:'}</strong> {item.decision_reason}
                      {item.decider_name && <small> · {item.decider_name}</small>}
                    </div>
                  )}

                  {role === 'admin' && item.status === 'pending' && (
                    <div className="request-preview">
                      <button
                        type="button"
                        className="quiet-button"
                        aria-expanded={previewId === item.id}
                        onClick={() => {
                          setPreviewId(previewId === item.id ? null : item.id);
                          setPreviewError(false);
                        }}
                      >
                        {previewId === item.id ? (vi ? '▲ Đóng xem trước video' : '▲ Close video preview') : (vi ? '▶ Xem trước video làm mờ' : '▶ Preview blurred video')}
                      </button>
                      {previewId === item.id && (
                        <div className="request-preview-media">
                          <video
                            controls
                            preload="metadata"
                            src={`${asset?.media_url ?? `/api/v1/workspace/assets/${encodeURIComponent(item.asset_id)}/media`}#t=${item.start_ms / 1000},${item.end_ms / 1000}`}
                            aria-label={vi ? 'Video bằng chứng đã làm mờ' : 'Blurred evidence video'}
                            onError={() => setPreviewError(true)}
                          />
                          {previewError && (
                            <p role="alert" className="inline-error">
                              {vi ? 'Video làm mờ chưa sẵn sàng hoặc không tìm thấy file.' : 'Blurred video is not available.'}
                            </p>
                          )}
                        </div>
                      )}
                    </div>
                  )}

                  {role === 'admin' && item.status !== 'pending' && (
                    <div className="request-history">
                      <button
                        type="button"
                        className="quiet-button"
                        aria-expanded={historyId === item.id}
                        onClick={() => toggleHistory(item.id)}
                      >
                        {historyId === item.id ? (vi ? '▲ Đóng lịch sử' : '▲ Close history') : (vi ? '⏱ Lịch sử xử lý' : '⏱ Decision history')}
                      </button>
                      {historyId === item.id && (
                        <div className="request-history-list">
                          {historyFailure ? (
                            <p role="alert" className="inline-error">{historyFailure}</p>
                          ) : histories[item.id] ? (
                            <ol>
                              {histories[item.id].map((event, index) => (
                                <li key={`${event.created_at}-${index}`}>
                                  <strong>{event.actor_name}</strong> ·{' '}
                                  <span className={`request-badge status-${event.action}`}>{labels[event.action][locale]}</span> ·{' '}
                                  <small>{when(event.created_at, locale)}</small>
                                  <p>{event.reason}</p>
                                </li>
                              ))}
                            </ol>
                          ) : (
                            <p role="status">{vi ? 'Đang tải lịch sử…' : 'Loading history…'}</p>
                          )}
                        </div>
                      )}
                    </div>
                  )}

                  {item.status === 'approved' && (
                    <div className="request-card-actions">
                      <a
                        className="primary-button"
                        href={`/api/v1/access-requests/${encodeURIComponent(item.id)}/media`}
                        target="_blank"
                        rel="noopener noreferrer"
                      >
                        {vi ? 'Mở video gốc (Đã được duyệt)' : 'Open unblurred clip'}
                      </a>
                    </div>
                  )}

                  {role === 'admin' && item.status === 'pending' && (
                    <div className="request-card-actions">
                      <button
                        type="button"
                        className="secondary-button"
                        disabled={busyId === item.id}
                        onClick={() => {
                          setAction({ id: item.id, decision: 'rejected' });
                          setDecisionReason('');
                        }}
                      >
                        {vi ? 'Từ chối' : 'Reject'}
                      </button>
                      <button
                        type="button"
                        className="primary-button"
                        disabled={busyId === item.id}
                        onClick={() => {
                          setAction({ id: item.id, decision: 'approved' });
                          setDecisionReason('');
                        }}
                      >
                        {vi ? 'Duyệt yêu cầu' : 'Approve'}
                      </button>
                    </div>
                  )}

                  {role === 'admin' && item.status === 'approved' && (
                    <div className="request-card-actions">
                      <button
                        type="button"
                        className="quiet-button is-danger"
                        disabled={busyId === item.id}
                        onClick={() => {
                          setAction({ id: item.id, decision: 'revoked' });
                          setDecisionReason('');
                        }}
                      >
                        {vi ? 'Thu hồi quyền truy cập' : 'Revoke access'}
                      </button>
                    </div>
                  )}

                  {action?.id === item.id && (
                    <form
                      className="request-decision-form"
                      onSubmit={event => {
                        event.preventDefault();
                        void decide(item, action.decision);
                      }}
                    >
                      <h3>
                        {action.decision === 'approved'
                          ? (vi ? 'Phê duyệt quyền truy cập video' : 'Approve video access')
                          : action.decision === 'rejected'
                          ? (vi ? 'Từ chối yêu cầu truy cập' : 'Reject access request')
                          : (vi ? 'Thu hồi quyền truy cập video' : 'Revoke access')}
                      </h3>
                      <p>
                        {vi
                          ? `Phạm vi: ${cameraTitle}, ${minute(item.start_ms)} – ${minute(item.end_ms)}`
                          : `Scope: ${cameraTitle}, ${minute(item.start_ms)} – ${minute(item.end_ms)}`}
                      </p>
                      <label>
                        {vi ? 'Lý do / Căn cứ quyết định' : 'Decision reason / note'}
                        <textarea
                          autoFocus
                          required
                          minLength={3}
                          maxLength={1000}
                          placeholder={vi ? 'Nhập ghi chú hoặc lý do phê duyệt / từ chối…' : 'Enter decision rationale…'}
                          value={decisionReason}
                          onChange={event => setDecisionReason(event.target.value)}
                        />
                      </label>
                      {action.decision === 'approved' && (
                        <label>
                          {vi ? 'Thời hạn cấp quyền' : 'Duration of access'}
                          <select value={hours} onChange={event => setHours(Number(event.target.value))}>
                            <option value={1}>1 {vi ? 'giờ' : 'hour'}</option>
                            <option value={8}>8 {vi ? 'giờ' : 'hours'}</option>
                            <option value={24}>24 {vi ? 'giờ (1 ngày)' : 'hours (1 day)'}</option>
                            <option value={72}>72 {vi ? 'giờ (3 ngày)' : 'hours (3 days)'}</option>
                            <option value={168}>168 {vi ? 'giờ (7 ngày)' : 'hours (7 days)'}</option>
                          </select>
                        </label>
                      )}
                      <div className="request-decision-actions">
                        <button type="button" className="secondary-button" onClick={() => setAction(null)}>
                          {vi ? 'Hủy bỏ' : 'Cancel'}
                        </button>
                        <button type="submit" className="primary-button" disabled={busyId === item.id}>
                          {busyId === item.id ? (vi ? 'Đang lưu…' : 'Saving…') : (vi ? 'Xác nhận' : 'Confirm')}
                        </button>
                      </div>
                    </form>
                  )}
                </article>
              );
            })}
          </div>
        )}
      </section>

      {createModalOpen && catalog && (
        <AccessRequestModal
          isOpen={createModalOpen}
          onClose={() => setCreateModalOpen(false)}
          catalog={catalog}
          onSuccess={() => {
            refresh();
          }}
        />
      )}
    </section>
  );
}
