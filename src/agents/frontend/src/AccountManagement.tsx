import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent, type MouseEvent } from 'react';
import {
  ApiError,
  createStaffAccount,
  deactivateStaffAccount,
  getStaffAccounts,
  updateStaffAccount,
  type StaffAccount,
} from './api';
import ConfirmDialog from './ConfirmDialog';
import { useI18n } from './locale';

type Editor = {
  id: string | null;
  name: string;
  email: string;
  password: string;
  phone: string;
  hometown: string;
  birth_date: string;
};

const emptyEditor = (): Editor => ({
  id: null, name: '', email: '', password: '', phone: '', hometown: '', birth_date: '',
});

const formatBirthDate = (value: string, locale: string) => {
  if (!value) return '';
  const [year, month, day] = value.split('-');
  return locale === 'vi' ? `${day}/${month}/${year}` : `${month}/${day}/${year}`;
};

export default function AccountManagement() {
  const { locale, t } = useI18n();
  const [accounts, setAccounts] = useState<StaffAccount[]>([]);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [error, setError] = useState('');
  const [formError, setFormError] = useState('');
  const [notice, setNotice] = useState('');
  const [search, setSearch] = useState('');
  const [editor, setEditor] = useState<Editor | null>(null);
  const [deactivateTarget, setDeactivateTarget] = useState<StaffAccount | null>(null);
  const dialogRef = useRef<HTMLDialogElement>(null);
  const returnFocusRef = useRef<HTMLElement | null>(null);
  const editorOpen = editor !== null;

  const loadAccounts = useCallback(() => {
    setLoading(true);
    setError('');
    getStaffAccounts()
      .then(setAccounts)
      .catch(problem => setError(problem instanceof Error ? problem.message : String(problem)))
      .finally(() => setLoading(false));
  }, []);
  useEffect(() => { loadAccounts(); }, [loadAccounts]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!editorOpen || !dialog) return;
    if (!dialog.open) dialog.showModal();
    return () => {
      if (dialog.open) dialog.close();
      requestAnimationFrame(() => {
        if (returnFocusRef.current?.isConnected) returnFocusRef.current.focus();
      });
    };
  }, [editorOpen]);

  const visibleAccounts = useMemo(() => {
    const query = search.trim().toLocaleLowerCase();
    return accounts.filter(account => !query || [
      account.name, account.email, account.phone, account.hometown, account.birth_date,
    ].join(' ').toLocaleLowerCase().includes(query));
  }, [accounts, search]);
  const activeCount = accounts.filter(account => account.is_active).length;
  const today = new Date();
  const maxBirthDate = new Date(today.getTime() - today.getTimezoneOffset() * 60_000).toISOString().slice(0, 10);

  const openCreate = (trigger: HTMLElement) => {
    returnFocusRef.current = trigger;
    setError('');
    setFormError('');
    setNotice('');
    setEditor(emptyEditor());
  };

  const openEdit = (account: StaffAccount, trigger: HTMLElement) => {
    returnFocusRef.current = trigger;
    setError('');
    setFormError('');
    setNotice('');
    setEditor({
      id: account.id,
      name: account.name,
      email: account.email,
      password: '',
      phone: account.phone,
      hometown: account.hometown,
      birth_date: account.birth_date,
    });
  };

  const closeEditor = () => {
    if (busy) return;
    setFormError('');
    setEditor(null);
  };

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!editor || busy) return;
    setBusy(true);
    setFormError('');
    setError('');
    setNotice('');
    try {
      const saved = editor.id
        ? await updateStaffAccount(editor.id, {
            name: editor.name,
            email: editor.email,
            phone: editor.phone,
            hometown: editor.hometown,
            birth_date: editor.birth_date,
            ...(editor.password ? { password: editor.password } : {}),
          })
        : await createStaffAccount({
            name: editor.name,
            email: editor.email,
            password: editor.password,
            phone: editor.phone,
            hometown: editor.hometown,
            birth_date: editor.birth_date,
          });
      setAccounts(previous => {
        const next = editor.id
          ? previous.map(account => account.id === saved.id ? saved : account)
          : [...previous, saved];
        return next.sort((a, b) => Number(b.is_active) - Number(a.is_active) || a.name.localeCompare(b.name, locale));
      });
      setNotice(editor.id ? t('accountsSaved') : t('accountsCreated'));
      setEditor(null);
    } catch (problem) {
      setFormError(problem instanceof ApiError && problem.code === 'email_unavailable'
        ? t('accountsDuplicateEmail')
        : problem instanceof Error ? problem.message : String(problem));
    } finally {
      setBusy(false);
    }
  };

  const activate = async (account: StaffAccount) => {
    setBusyId(account.id);
    setError('');
    setNotice('');
    try {
      const updated = await updateStaffAccount(account.id, { is_active: true });
      setAccounts(previous => previous.map(item => item.id === updated.id ? updated : item));
      setNotice(t('accountsEnabled'));
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : String(problem));
    } finally {
      setBusyId(null);
    }
  };

  const deactivate = async () => {
    if (!deactivateTarget) return;
    setBusyId(deactivateTarget.id);
    setError('');
    setNotice('');
    try {
      const updated = await deactivateStaffAccount(deactivateTarget.id);
      setAccounts(previous => previous.map(item => item.id === updated.id ? updated : item));
      setNotice(t('accountsDisabled'));
      setDeactivateTarget(null);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : String(problem));
      setDeactivateTarget(null);
    } finally {
      setBusyId(null);
    }
  };

  const handleDialogBackdrop = (event: MouseEvent<HTMLDialogElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect();
    if (event.target === event.currentTarget && (
      event.clientX < bounds.left || event.clientX > bounds.right
      || event.clientY < bounds.top || event.clientY > bounds.bottom
    )) closeEditor();
  };

  const renderAccountPerson = (account: StaffAccount) => <div className="account-person">
    <span className="account-avatar" aria-hidden="true">{account.name.trim().slice(0, 2).toLocaleUpperCase(locale)}</span>
    <div><h3>{account.name}</h3></div>
  </div>;
  const renderProfileField = (label: string, value: string) => <div className="account-profile-field">
    <span>{label}</span><strong>{value || t('accountsNotProvided')}</strong>
  </div>;
  const renderAccountActions = (account: StaffAccount) => <div className="account-staff-actions">
    <button type="button" className="quiet-button" disabled={busy || busyId !== null} onClick={event => openEdit(account, event.currentTarget)}>{t('accountsEdit')}</button>
    {account.is_active
      ? <button type="button" className="quiet-button is-danger" disabled={busy || busyId !== null} onClick={() => setDeactivateTarget(account)}>{t('accountsDisableAction')}</button>
      : <button type="button" className="quiet-button" disabled={busy || busyId !== null} onClick={() => { void activate(account); }}>{busyId === account.id ? t('accountsSaving') : t('accountsEnableAction')}</button>}
  </div>;

  return <section className="workspace-view account-management">
    <div className="workspace-heading account-heading">
      <div>
        <h1>{t('accountsTitle')}</h1>
      </div>
      <button
        type="button"
        className="primary-button"
        disabled={busy || busyId !== null}
        onClick={event => openCreate(event.currentTarget)}
      >{t('accountsAdd')}</button>
    </div>

    <div className="account-stats" role="group" aria-label={t('accountsSummary')}>
      <article className="account-stat-card is-total">
        <span className="account-stat-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none"><circle cx="9" cy="8" r="3.2"/><path d="M2.8 20a6.2 6.2 0 0 1 12.4 0M16 5.5a3 3 0 0 1 0 5.7M17 14a5.3 5.3 0 0 1 4.2 5.2"/></svg></span>
        <div><span>{t('accountsTotal')}</span><strong>{loading ? '—' : accounts.length}</strong></div>
      </article>
      <article className="account-stat-card is-active">
        <span className="account-stat-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none"><circle cx="12" cy="12" r="9"/><path d="m8 12 2.6 2.6L16.5 9"/></svg></span>
        <div><span>{t('accountsActiveCount')}</span><strong>{loading ? '—' : activeCount}</strong></div>
      </article>
      <article className="account-stat-card is-disabled">
        <span className="account-stat-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none"><circle cx="12" cy="12" r="9"/><path d="M9 9l6 6m0-6-6 6"/></svg></span>
        <div><span>{t('accountsDisabledCount')}</span><strong>{loading ? '—' : accounts.length - activeCount}</strong></div>
      </article>
    </div>

    {error && <p className="account-feedback is-error" role="alert">{error}</p>}
    {notice && <p className="account-feedback" role="status">{notice}</p>}

    <section className="account-list-panel" aria-labelledby="account-list-title">
      <div className="account-list-heading">
        <div><h2 id="account-list-title">{t('accountsListTitle')}</h2>{search.trim() && <span>{t('accountsListCount', { count: visibleAccounts.length })}</span>}</div>
        {accounts.length > 0 && <label className="account-search"><span className="sr-only">{t('accountsSearch')}</span>
          <svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><circle cx="10.5" cy="10.5" r="6.5"/><path d="m15.4 15.4 4.4 4.4"/></svg>
          <input type="search" value={search} onChange={event => setSearch(event.target.value)} placeholder={t('accountsSearch')} />
        </label>}
      </div>
      {loading ? <p className="account-empty" role="status">{t('accountsLoading')}</p>
        : accounts.length === 0 ? error ? null : <div className="account-empty"><h3>{t('accountsEmptyTitle')}</h3><p>{t('accountsEmptyDescription')}</p></div>
          : visibleAccounts.length === 0 ? <p className="account-empty" role="status">{t('accountsNoMatches')}</p>
            : <>
              <div className="account-table-wrap">
                <table className="account-table" aria-label={t('accountsListTitle')}>
                  <thead><tr>
                    <th scope="col">{t('accountsName')}</th>
                    <th scope="col">{t('accountsEmail')}</th>
                    <th scope="col">{t('accountsPhone')}</th>
                    <th scope="col">{t('accountsHometown')}</th>
                    <th scope="col">{t('accountsBirthDate')}</th>
                    <th scope="col">{t('accountsStatus')}</th>
                    <th scope="col">{t('accountsActions')}</th>
                  </tr></thead>
                  <tbody>{visibleAccounts.map(account => <tr key={account.id}>
                    <td>{renderAccountPerson(account)}</td>
                    <td>{renderProfileField(t('accountsEmail'), account.email)}</td>
                    <td>{renderProfileField(t('accountsPhone'), account.phone)}</td>
                    <td>{renderProfileField(t('accountsHometown'), account.hometown)}</td>
                    <td>{renderProfileField(t('accountsBirthDate'), formatBirthDate(account.birth_date, locale))}</td>
                    <td><span className={`account-state ${account.is_active ? 'is-active' : 'is-disabled'}`}>{account.is_active ? t('accountsActive') : t('accountsDisabledStatus')}</span></td>
                    <td>{renderAccountActions(account)}</td>
                  </tr>)}</tbody>
                </table>
              </div>
              <div className="account-staff-cards">
                {visibleAccounts.map(account => <article className="account-staff-card" key={account.id}>
                  {renderAccountPerson(account)}
                  {renderProfileField(t('accountsEmail'), account.email)}
                  {renderProfileField(t('accountsPhone'), account.phone)}
                  {renderProfileField(t('accountsHometown'), account.hometown)}
                  {renderProfileField(t('accountsBirthDate'), formatBirthDate(account.birth_date, locale))}
                  <span className={`account-state ${account.is_active ? 'is-active' : 'is-disabled'}`}>{account.is_active ? t('accountsActive') : t('accountsDisabledStatus')}</span>
                  {renderAccountActions(account)}
                </article>)}
              </div>
            </>}
    </section>

    {editor && <dialog
      ref={dialogRef}
      className="account-dialog"
      aria-labelledby="account-dialog-title"
      onCancel={event => { event.preventDefault(); closeEditor(); }}
      onMouseDown={handleDialogBackdrop}
    >
      <form className="account-editor" onSubmit={event => { void submit(event); }}>
        <div className="account-editor-heading">
          <div><span className="account-kicker">{editor.id ? t('accountsEditKicker') : t('accountsAddKicker')}</span>
            <h2 id="account-dialog-title">{editor.id ? t('accountsEditTitle') : t('accountsCreateTitle')}</h2></div>
          <button type="button" className="account-dialog-close" aria-label={t('accountsClose')} onClick={closeEditor} disabled={busy}>
            <svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="m6 6 12 12M18 6 6 18"/></svg>
          </button>
        </div>
        {formError && <p className="account-feedback is-error account-form-error" role="alert">{formError}</p>}
        <div className="account-fields">
          <label><span>{t('accountsName')}</span><input autoFocus autoComplete="name" minLength={2} maxLength={60} value={editor.name} onChange={event => setEditor({ ...editor, name: event.target.value })} required /></label>
          <label><span>{t('accountsEmail')}</span><input type="email" autoComplete="email" maxLength={254} value={editor.email} onChange={event => setEditor({ ...editor, email: event.target.value })} required /></label>
          <label><span>{t('accountsPhone')} <em>{t('accountsOptional')}</em></span><input type="tel" autoComplete="tel" maxLength={32} pattern="\+?[0-9()\s.-]{7,32}" value={editor.phone} onChange={event => setEditor({ ...editor, phone: event.target.value })} /></label>
          <label><span>{t('accountsBirthDate')} <em>{t('accountsOptional')}</em></span><input type="date" autoComplete="bday" max={maxBirthDate} value={editor.birth_date} onChange={event => setEditor({ ...editor, birth_date: event.target.value })} /></label>
          <label className="account-hometown-field"><span>{t('accountsHometown')} <em>{t('accountsOptional')}</em></span><input autoComplete="address-level2" maxLength={120} value={editor.hometown} onChange={event => setEditor({ ...editor, hometown: event.target.value })} /></label>
          <label className="account-password-field"><span>{editor.id ? t('accountsNewPassword') : t('accountsInitialPassword')}</span>
            <input type="password" autoComplete="new-password" minLength={6} maxLength={128} value={editor.password} onChange={event => setEditor({ ...editor, password: event.target.value })} required={!editor.id} />
            <small>{editor.id ? t('accountsPasswordResetHint') : t('accountsInitialPasswordHint')}</small>
          </label>
        </div>
        <div className="account-editor-actions">
          <button type="button" className="secondary-button" onClick={closeEditor} disabled={busy}>{t('accountsCancel')}</button>
          <button type="submit" className="primary-button" disabled={busy}>{busy ? t('accountsSaving') : editor.id ? t('accountsSave') : t('accountsCreate')}</button>
        </div>
      </form>
    </dialog>}

    {deactivateTarget && <ConfirmDialog
      title={t('accountsDisableConfirmTitle')}
      description={t('accountsDisableConfirmDescription', { name: deactivateTarget.name })}
      confirmLabel={t('accountsDisableConfirmAction')}
      cancelLabel={t('accountsCancel')}
      busy={busyId === deactivateTarget.id}
      onConfirm={deactivate}
      onCancel={() => setDeactivateTarget(null)}
    />}
  </section>;
}
