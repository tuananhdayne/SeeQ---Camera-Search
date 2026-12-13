import React, { useState, useEffect } from 'react';
import { useI18n } from './locale';

interface ClockTimePickerModalProps {
  isOpen: boolean;
  initialTime?: string;
  heading?: string;
  confirmLabel?: string;
  onConfirm: (timeStr: string) => boolean | void;
  onClose: () => void;
}

type TimeField = 'hour' | 'minute' | 'second';

export const ClockTimePickerModal: React.FC<ClockTimePickerModalProps> = ({
  isOpen,
  initialTime = '00:00:00',
  heading,
  confirmLabel,
  onConfirm,
  onClose,
}) => {
  const { t } = useI18n();
  const [selectedHour, setSelectedHour] = useState<number>(0);
  const [selectedMinute, setSelectedMinute] = useState<number>(0);
  const [selectedSecond, setSelectedSecond] = useState<number>(0);
  const [activeUnit, setActiveUnit] = useState<TimeField>('hour');

  useEffect(() => {
    if (!isOpen) return;
    const parts = initialTime.split(':').map(v => parseInt(v, 10));
    setSelectedHour(!isNaN(parts[0]) && parts[0] >= 0 && parts[0] <= 23 ? parts[0] : 0);
    setSelectedMinute(!isNaN(parts[1]) && parts[1] >= 0 && parts[1] <= 59 ? parts[1] : 0);
    setSelectedSecond(!isNaN(parts[2]) && parts[2] >= 0 && parts[2] <= 59 ? parts[2] : 0);
    setActiveUnit('hour');
  }, [isOpen, initialTime]);

  if (!isOpen) return null;

  const pad = (n: number) => String(n).padStart(2, '0');

  // Handle clicking a number on the clock dial
  const handleSelectNumber = (num: number) => {
    if (activeUnit === 'hour') {
      setSelectedHour(num);
      // Auto next to minute
      setActiveUnit('minute');
    } else if (activeUnit === 'minute') {
      setSelectedMinute(num);
      // Auto next to second
      setActiveUnit('second');
    } else {
      setSelectedSecond(num);
    }
  };

  const handleConfirm = () => {
    const formatted = `${pad(selectedHour)}:${pad(selectedMinute)}:${pad(selectedSecond)}`;
    if (onConfirm(formatted) !== true) onClose();
  };

  // Dial layout geometry
  const dialSize = 260;
  const center = dialSize / 2; // 130
  const outerR = 96;
  const innerR = 60;

  // Render dial numbers
  const renderDial = () => {
    if (activeUnit === 'hour') {
      // 24-hour clock face
      // Outer ring: 01..12 (indices 0..11 -> 12, 1, 2, ..., 11)
      const outerHours = [12, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
      // Inner ring: 00, 13..23 (indices 0..11 -> 0, 13, 14, ..., 23)
      const innerHours = [0, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23];

      const isInner = selectedHour === 0 || selectedHour >= 13;
      const targetR = isInner ? innerR : outerR;
      const targetList = isInner ? innerHours : outerHours;
      const hourIndex = targetList.indexOf(selectedHour);
      const selAngle = hourIndex !== -1 ? (hourIndex * 30 - 90) * (Math.PI / 180) : -Math.PI / 2;
      const handX = center + targetR * Math.cos(selAngle);
      const handY = center + targetR * Math.sin(selAngle);

      return (
        <div className="clock-dial-face" style={{ width: dialSize, height: dialSize }}>
          {/* Hand line and indicator */}
          <svg className="clock-dial-svg" width={dialSize} height={dialSize}>
            <line x1={center} y1={center} x2={handX} y2={handY} stroke="var(--accent)" strokeWidth="2.5" />
            <circle cx={center} cy={center} r="4" fill="var(--accent)" />
            <circle cx={handX} cy={handY} r="18" fill="var(--accent)" />
          </svg>

          {/* Outer Ring */}
          {outerHours.map((val, idx) => {
            const angle = (idx * 30 - 90) * (Math.PI / 180);
            const x = center + outerR * Math.cos(angle);
            const y = center + outerR * Math.sin(angle);
            const isSelected = selectedHour === val;
            return (
              <button
                type="button"
                key={`outer-${val}`}
                className={`clock-dial-num ${isSelected ? 'selected' : ''}`}
                style={{ left: `${x}px`, top: `${y}px` }}
                onClick={() => handleSelectNumber(val)}
              >
                {val}
              </button>
            );
          })}

          {/* Inner Ring */}
          {innerHours.map((val, idx) => {
            const angle = (idx * 30 - 90) * (Math.PI / 180);
            const x = center + innerR * Math.cos(angle);
            const y = center + innerR * Math.sin(angle);
            const isSelected = selectedHour === val;
            return (
              <button
                type="button"
                key={`inner-${val}`}
                className={`clock-dial-num inner ${isSelected ? 'selected' : ''}`}
                style={{ left: `${x}px`, top: `${y}px` }}
                onClick={() => handleSelectNumber(val)}
              >
                {val === 0 ? '00' : val}
              </button>
            );
          })}
        </div>
      );
    } else {
      // Minutes or Seconds: 0, 5, 10, 15, ..., 55
      const steps = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55];
      const currentVal = activeUnit === 'minute' ? selectedMinute : selectedSecond;
      // Calculate closest 5-minute tick or exact angle
      const angleDeg = (currentVal * 6 - 90);
      const angleRad = angleDeg * (Math.PI / 180);
      const handX = center + outerR * Math.cos(angleRad);
      const handY = center + outerR * Math.sin(angleRad);

      return (
        <div className="clock-dial-face" style={{ width: dialSize, height: dialSize }}>
          {/* Hand line and indicator */}
          <svg className="clock-dial-svg" width={dialSize} height={dialSize}>
            <line x1={center} y1={center} x2={handX} y2={handY} stroke="var(--accent)" strokeWidth="2.5" />
            <circle cx={center} cy={center} r="4" fill="var(--accent)" />
            <circle cx={handX} cy={handY} r="18" fill="var(--accent)" />
          </svg>

          {/* Dial numbers */}
          {steps.map((val, idx) => {
            const angle = (idx * 30 - 90) * (Math.PI / 180);
            const x = center + outerR * Math.cos(angle);
            const y = center + outerR * Math.sin(angle);
            const isSelected = Math.round(currentVal / 5) * 5 === val || currentVal === val;
            return (
              <button
                type="button"
                key={`step-${val}`}
                className={`clock-dial-num ${isSelected ? 'selected' : ''}`}
                style={{ left: `${x}px`, top: `${y}px` }}
                onClick={() => handleSelectNumber(val)}
              >
                {val}
              </button>
            );
          })}
        </div>
      );
    }
  };

  return (
    <div className="clock-picker-backdrop" onClick={onClose} role="dialog" aria-modal="true">
      <div className="clock-picker-card" onClick={e => e.stopPropagation()}>
        {heading && <h3 className="clock-picker-step">{heading}</h3>}
        {/* Top Time Displays */}
        <div className="clock-picker-header">
          <button
            type="button"
            className={`clock-picker-digit ${activeUnit === 'hour' ? 'active' : ''}`}
            onClick={() => setActiveUnit('hour')}
            aria-label="Chọn giờ"
          >
            {pad(selectedHour)}
          </button>
          <span className="clock-picker-colon">:</span>
          <button
            type="button"
            className={`clock-picker-digit ${activeUnit === 'minute' ? 'active' : ''}`}
            onClick={() => setActiveUnit('minute')}
            aria-label="Chọn phút"
          >
            {pad(selectedMinute)}
          </button>
          <span className="clock-picker-colon">:</span>
          <button
            type="button"
            className={`clock-picker-digit ${activeUnit === 'second' ? 'active' : ''}`}
            onClick={() => setActiveUnit('second')}
            aria-label="Chọn giây"
          >
            {pad(selectedSecond)}
          </button>
        </div>

        {/* Dial Face */}
        <div className="clock-dial-wrapper">
          {renderDial()}
        </div>

        {/* Actions */}
        <div className="clock-picker-actions">
          <button type="button" className="clock-btn-action dismiss" onClick={onClose}>
            {t('cameraTimePickerCancel')}
          </button>
          <button type="button" className="clock-btn-action confirm" onClick={handleConfirm}>
            {confirmLabel ?? t('cameraTimePickerConfirm')}
          </button>
        </div>
      </div>
    </div>
  );
};
