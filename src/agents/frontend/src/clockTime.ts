export const clockTimeToMs = (value: string) => {
  const [hours, minutes, seconds] = value.split(':').map(Number);
  return ((hours * 60 + minutes) * 60 + seconds) * 1000;
};

export const msToClockTime = (value: number) => {
  const seconds = Math.floor(value / 1000);
  const pad = (part: number) => String(part).padStart(2, '0');
  return `${pad(Math.floor(seconds / 3600))}:${pad(Math.floor(seconds / 60) % 60)}:${pad(seconds % 60)}`;
};
