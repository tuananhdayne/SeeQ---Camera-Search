import { useEffect, useState } from 'react';
import { useI18n } from './locale';

export type ThemeMode = 'system' | 'light' | 'dark';
export type ThemePreset = 'light' | 'dark' | 'seeq-navy' | 'cyber-emerald' | 'warm-sunset';

export interface ThemePresetOption {
  id: ThemePreset;
  nameVi: string;
  nameEn: string;
  taglineVi: string;
  taglineEn: string;
  isDark: boolean;
  palette: {
    bg: string;
    surface: string;
    accent: string;
    action: string;
    textColor: string;
  };
}

export const THEME_PRESETS: ThemePresetOption[] = [
  {
    id: 'light',
    nameVi: 'SEEQ Sáng Thanh Lịch',
    nameEn: 'SEEQ Clean Light',
    taglineVi: 'Tông sứ sáng trang nhã, tương phản cao, rõ ràng sắc nét',
    taglineEn: 'Porcelain white canvas with high contrast typography',
    isDark: false,
    palette: {
      bg: '#f8f7f2',
      surface: '#fffefa',
      accent: '#102d48',
      action: '#d87554',
      textColor: '#1a1f2c',
    },
  },
  {
    id: 'dark',
    nameVi: 'Studio Tối Điện Ảnh',
    nameEn: 'Studio Cinema Dark',
    taglineVi: 'Tông than chì điện ảnh, chuyên nghiệp cho phòng điều hành',
    taglineEn: 'Deep charcoal tone optimized for low-light rooms',
    isDark: true,
    palette: {
      bg: '#141721',
      surface: '#1c2130',
      accent: '#818cf8',
      action: '#e06d44',
      textColor: '#f1f5f9',
    },
  },
  {
    id: 'seeq-navy',
    nameVi: 'Đêm Hải Quân (SEEQ Navy)',
    nameEn: 'SEEQ Deep Navy',
    taglineVi: 'Sắc xanh biển sâu chủ đạo của logo SEEQ phối cam & cyan công nghệ',
    taglineEn: 'Signature SEEQ oceanic navy with cyan & terracotta punch',
    isDark: true,
    palette: {
      bg: '#0b1329',
      surface: '#111d3d',
      accent: '#38bdf8',
      action: '#e26a45',
      textColor: '#f0f6fc',
    },
  },
  {
    id: 'cyber-emerald',
    nameVi: 'Giám Sát An Ninh (Tactical Emerald)',
    nameEn: 'Tactical Surveillance Emerald',
    taglineVi: 'Xanh ngọc lục bảo trung tâm an ninh mạng (SOC), tập trung cao độ',
    taglineEn: 'Security operations center emerald green with gold alerts',
    isDark: true,
    palette: {
      bg: '#0a1714',
      surface: '#11231f',
      accent: '#10b981',
      action: '#d97706',
      textColor: '#e6f7f2',
    },
  },
  {
    id: 'warm-sunset',
    nameVi: 'Hoàng Hôn Ấm Áp (Warm Sunset)',
    nameEn: 'Warm Terracotta Sunset',
    taglineVi: 'Tông cát vàng và cam sa mạc thư thái, cao cấp',
    taglineEn: 'Warm desert sand with rich terracotta and amber tones',
    isDark: false,
    palette: {
      bg: '#f6efe6',
      surface: '#fdfbf7',
      accent: '#c25e38',
      action: '#c25e38',
      textColor: '#2c251f',
    },
  },
];

function prefersDarkMode() {
  return typeof window !== 'undefined'
    && typeof window.matchMedia === 'function'
    && window.matchMedia('(prefers-color-scheme: dark)').matches;
}

export default function ThemeSelector({
  value,
  onChange,
}: {
  value: ThemeMode;
  onChange: (mode: ThemeMode) => void;
}) {
  const { t } = useI18n();
  const [systemDark, setSystemDark] = useState(prefersDarkMode);

  useEffect(() => {
    if (value !== 'system' || typeof window.matchMedia !== 'function') return;
    const preference = window.matchMedia('(prefers-color-scheme: dark)');
    const updatePreference = (event: MediaQueryListEvent) => setSystemDark(event.matches);
    setSystemDark(preference.matches);
    preference.addEventListener('change', updatePreference);
    return () => preference.removeEventListener('change', updatePreference);
  }, [value]);

  const isDark = value === 'dark' || (value === 'system' && systemDark);
  const isLight = !isDark;

  return (
    <div className="theme-selector">
      <span>{t('themeLabel')}</span>
      <div className="theme-selector-controls">
        <button
          type="button"
          role="switch"
          aria-checked={isLight}
          aria-label={t(isLight ? 'themeLight' : 'themeDark')}
          title={t(isLight ? 'themeDark' : 'themeLight')}
          className={`theme-mode-switch${isLight ? ' is-light' : ''}`}
          onClick={() => onChange(isLight ? 'dark' : 'light')}
        >
          <svg className="theme-bulb-icon" viewBox="0 0 24 24" fill="none" aria-hidden="true">
            <path d="M9 18h6m-5 3h4m-2-20a7 7 0 0 0-4.2 12.6c.7.5 1.2 1.3 1.2 2.4h4c0-1.1.5-1.9 1.2-2.4A7 7 0 0 0 12 1Z" />
            <path d="M12 1v2M4.9 3.9l1.4 1.4M2 11h2m14 0h4M17.7 5.3l1.4-1.4" />
          </svg>
          <span className="theme-switch-track" aria-hidden="true"><span /></span>
        </button>
        <button
          type="button"
          className={`theme-system-button${value === 'system' ? ' is-active' : ''}`}
          aria-label={t('themeSystem')}
          aria-pressed={value === 'system'}
          title={t('themeSystem')}
          onClick={() => onChange('system')}
        >
          <svg viewBox="0 0 20 20" fill="none" aria-hidden="true"><rect x="2.5" y="3" width="15" height="10.5" rx="1.5" /><path d="M7 17h6m-3-3.5V17" /></svg>
          <span>{t('themeSystem')}</span>
        </button>
      </div>
    </div>
  );
}

export function ThemeToggle({
  value,
  onChange,
  className = '',
  icon = 'default',
}: {
  value: ThemeMode | ThemePreset;
  onChange: (mode: ThemeMode) => void;
  className?: string;
  icon?: 'default' | 'bulb';
}) {
  const { locale } = useI18n();
  const [systemDark, setSystemDark] = useState(prefersDarkMode);

  useEffect(() => {
    if (value !== 'system' || typeof window.matchMedia !== 'function') return;
    const preference = window.matchMedia('(prefers-color-scheme: dark)');
    const updatePreference = (event: MediaQueryListEvent) => setSystemDark(event.matches);
    setSystemDark(preference.matches);
    preference.addEventListener('change', updatePreference);
    return () => preference.removeEventListener('change', updatePreference);
  }, [value]);

  const isDark = value === 'dark'
    || value === 'seeq-navy'
    || value === 'cyber-emerald'
    || (value === 'system' && systemDark);

  const toggle = () => {
    onChange(isDark ? 'light' : 'dark');
  };

  const label = locale === 'vi'
    ? (isDark ? 'Chuyển sang giao diện sáng' : 'Chuyển sang giao diện tối')
    : (isDark ? 'Switch to light mode' : 'Switch to dark mode');

  return (
    <button
      type="button"
      className={`header-theme-toggle ${className}${isDark ? '' : ' is-light'}`}
      onClick={toggle}
      aria-label={label}
      aria-pressed={!isDark}
      title={label}
    >
      {icon === 'bulb' ? (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M9 18h6m-5 3h4M9 15.5c0-1.1-.5-1.9-1.3-2.6A6.5 6.5 0 1 1 16.3 13c-.8.7-1.3 1.5-1.3 2.5H9Z" />
          {!isDark && <path d="M12 1v1M3 11H2m20 0h-1M4.6 4.6l-.7-.7m15.5.7.7-.7" />}
        </svg>
      ) : isDark ? (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <circle cx="12" cy="12" r="4.5" />
          <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" />
        </svg>
      ) : (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
        </svg>
      )}
    </button>
  );
}

export function ThemePresetSelector({
  activePreset,
  onSelectPreset,
}: {
  activePreset: ThemePreset;
  onSelectPreset: (preset: ThemePreset) => void;
}) {
  const { locale } = useI18n();
  const vi = locale === 'vi';

  return (
    <div className="theme-preset-gallery">
      <div className="theme-preset-header">
        <div>
          <h3 className="theme-preset-title">{vi ? 'Đổi phong cách giao diện (Theme)' : 'Theme Preset Styles'}</h3>
          <p className="theme-preset-desc">
            {vi
              ? 'Tùy biến bảng màu và phong cách thị giác theo môi trường làm việc thực tế.'
              : 'Customize the aesthetic color palette tailored to your operating environment.'}
          </p>
        </div>
      </div>

      <div className="theme-preset-grid" role="radiogroup" aria-label={vi ? 'Chọn phong cách giao diện' : 'Select theme style'}>
        {THEME_PRESETS.map(preset => {
          const isSelected = activePreset === preset.id;
          return (
            <button
              type="button"
              key={preset.id}
              role="radio"
              aria-checked={isSelected}
              className={`theme-preset-card ${isSelected ? 'is-selected' : ''}`}
              onClick={() => onSelectPreset(preset.id)}
            >
              <div
                className="theme-preset-preview"
                style={{
                  background: preset.palette.bg,
                  borderColor: isSelected ? 'var(--action-bg)' : preset.palette.surface,
                }}
              >
                {/* Visual miniature mock of topbar, sidebar and stage */}
                <div className="theme-mini-topbar" style={{ background: preset.palette.surface }}>
                  <span className="theme-mini-logo" style={{ background: preset.palette.action }} />
                  <span className="theme-mini-bar" style={{ background: preset.palette.accent }} />
                </div>
                <div className="theme-mini-body">
                  <div className="theme-mini-sidebar" style={{ background: preset.palette.surface }}>
                    <span className="theme-mini-dot" style={{ background: preset.palette.action }} />
                    <span className="theme-mini-dot" style={{ background: preset.palette.accent }} />
                    <span className="theme-mini-dot" style={{ background: preset.palette.textColor, opacity: 0.3 }} />
                  </div>
                  <div className="theme-mini-stage">
                    <div className="theme-mini-card" style={{ background: preset.palette.surface }}>
                      <span className="theme-mini-line" style={{ background: preset.palette.action, width: '40%' }} />
                      <span className="theme-mini-line" style={{ background: preset.palette.textColor, width: '80%', opacity: 0.5 }} />
                    </div>
                  </div>
                </div>
                {/* Palette color dots */}
                <div className="theme-preset-swatches">
                  <span title="Nền" style={{ background: preset.palette.bg }} />
                  <span title="Khung" style={{ background: preset.palette.surface }} />
                  <span title="Điểm nhấn" style={{ background: preset.palette.accent }} />
                  <span title="Nút hành động" style={{ background: preset.palette.action }} />
                </div>
              </div>

              <div className="theme-preset-info">
                <div className="theme-preset-name-row">
                  <strong>{vi ? preset.nameVi : preset.nameEn}</strong>
                  {isSelected && (
                    <span className="theme-preset-badge">
                      <svg viewBox="0 0 20 20" fill="currentColor" width="14" height="14">
                        <path fillRule="evenodd" d="M16.707 5.293a1 1 0 0 1 0 1.414l-8 8a1 1 0 0 1-1.414 0l-4-4a1 1 0 0 1 1.414-1.414L8 12.586l7.293-7.293a1 1 0 0 1 1.414 0z" clipRule="evenodd" />
                      </svg>
                      {vi ? 'Đang dùng' : 'Active'}
                    </span>
                  )}
                </div>
                <p>{vi ? preset.taglineVi : preset.taglineEn}</p>
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
}
