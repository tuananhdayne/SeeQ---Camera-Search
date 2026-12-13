export type GridLayout = 1 | 2 | 3 | 4;

export type CameraPage<T> = {
  slots: Array<T | null>;
  pageIndex: number;
  pageCount: number;
};

export function paginateCameras<T>(cameras: T[], layout: GridLayout, requestedPage: number): CameraPage<T> {
  const capacity = layout * layout;
  const pageCount = Math.max(1, Math.ceil(cameras.length / capacity));
  const pageIndex = Math.max(0, Math.min(pageCount - 1, Math.trunc(requestedPage) || 0));
  const start = pageIndex * capacity;
  const page = cameras.slice(start, start + capacity);
  return {
    slots: [...page, ...Array<T | null>(capacity - page.length).fill(null)],
    pageIndex,
    pageCount,
  };
}
