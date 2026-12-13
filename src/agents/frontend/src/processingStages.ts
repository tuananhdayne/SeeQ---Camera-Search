import type { ProcessingStage, ProcessingStageId } from './api';
import { formatDuration, formatFileSize } from './VideoImport';

export const PROCESSING_STAGES: ProcessingStageId[] = [
  'upload', 'prepare', 'tracking', 'selection',
  'person_attributes', 'person_evidence', 'person_index',
  'vehicle_attributes', 'vehicle_evidence', 'vehicle_index', 'privacy',
];
export const PROCESSING_LABELS: Record<ProcessingStageId, [string, string]> = {
  upload: ['Nhận video', 'Upload'], prepare: ['Chuẩn hóa video', 'Prepare video'],
  tracking: ['Phát hiện & tracking', 'Detection & tracking'], selection: ['Chọn ảnh', 'Select evidence'],
  person_attributes: ['Mô tả người · VLM', 'Person description · VLM'],
  vehicle_attributes: ['Màu xe · Intel 0042', 'Vehicle color · Intel 0042'],
  person_evidence: ['Lưu ảnh người an toàn', 'Store safe person evidence'],
  vehicle_evidence: ['Lưu ảnh xe an toàn', 'Store safe vehicle evidence'],
  person_index: ['Lập chỉ mục người', 'Person search index'], vehicle_index: ['Lập chỉ mục xe', 'Vehicle search index'],
  privacy: ['Làm mờ video', 'Blur video'],
};

export const STAGE_DEPENDENCIES: Record<ProcessingStageId, ProcessingStageId[]> = {
  upload: [], prepare: ['upload'], tracking: ['prepare'], selection: ['tracking'], privacy: ['prepare'],
  person_attributes: ['selection'], person_evidence: ['person_attributes'], person_index: ['person_evidence'],
  vehicle_attributes: ['selection'], vehicle_evidence: ['vehicle_attributes'], vehicle_index: ['vehicle_evidence'],
};

export function stageStateLabel(status: ProcessingStage['status'], vi: boolean, compact = false): string {
  const labels = {
    pending: [vi ? 'Chờ xử lý' : 'Queued', vi ? 'Đang chờ' : 'Queued'],
    running: [vi ? 'Đang xử lý' : 'Running', vi ? 'Đang chạy' : 'Running'],
    completed: [vi ? 'Hoàn thành' : 'Completed', vi ? 'Hoàn tất' : 'Done'],
    failed: [vi ? 'Lỗi — đã dừng' : 'Failed — stopped', vi ? 'Có lỗi' : 'Failed'],
    blocked: [vi ? 'Chờ khắc phục bước lỗi' : 'Waiting for a failed dependency', vi ? 'Bị chặn' : 'Blocked'],
    unknown: [vi ? 'Chưa có dữ liệu đo' : 'No measurements available', vi ? 'Chưa đo' : 'Unknown'],
  };
  return labels[status][compact ? 1 : 0];
}

export function stagePercent(stage: ProcessingStage, vi: boolean): string {
  return stage.percent === null ? '—' : `${stage.percent.toLocaleString(vi ? 'vi' : 'en', { maximumFractionDigits: 1 })}%`;
}

export const STAGE_DESCRIPTIONS: Record<ProcessingStageId, [string, string]> = {
  upload: ['Nhận file video từ thiết bị và lưu nguồn để xử lý.', 'Receive the video file and save its source for processing.'],
  prepare: ['Chuẩn hóa video và đọc độ phân giải, thời lượng, tốc độ khung hình.', 'Prepare the video and read its resolution, duration and frame rate.'],
  tracking: ['Phát hiện đối tượng bằng YOLO và theo dõi người, phương tiện qua các khung hình.', 'Detect objects with YOLO and track people and vehicles across frames.'],
  selection: ['Chọn những ảnh rõ nhất cho từng đối tượng để trích xuất thuộc tính.', 'Select clear evidence images for each object before extracting attributes.'],
  person_attributes: ['VLM phân tích trang phục và mô tả người. Lỗi ở nhánh này không chặn phương tiện hoặc làm mờ video.', 'The VLM analyzes clothing and describes people. Failures here do not block vehicles or video privacy.'],
  vehicle_attributes: ['Intel 0042 phân loại màu xe từ ảnh đã chọn, chạy độc lập với VLM của nhánh người.', 'Intel 0042 classifies vehicle colors from selected images, independently of the person VLM.'],
  person_evidence: ['Làm mờ vùng nhạy cảm và lưu ảnh dẫn chứng của người trước khi đưa vào tìm kiếm.', 'Blur sensitive regions and store person evidence before publishing search records.'],
  vehicle_evidence: ['Làm mờ vùng nhạy cảm và lưu ảnh dẫn chứng phương tiện trước khi đưa vào tìm kiếm.', 'Blur sensitive regions and store vehicle evidence before publishing search records.'],
  person_index: ['Đưa mô tả và thuộc tính người vào chỉ mục tìm kiếm, giữ kết quả phương tiện đã hoàn thành.', 'Publish person descriptions and attributes to search, preserving completed vehicle results.'],
  vehicle_index: ['Đưa thuộc tính phương tiện vào chỉ mục tìm kiếm, giữ kết quả người đã hoàn thành.', 'Publish vehicle attributes to search, preserving completed person results.'],
  privacy: ['Làm mờ đầu, mặt và biển số trên toàn bộ video. Nhánh này chạy độc lập ngay sau chuẩn hóa.', 'Blur heads, faces and license plates throughout the video. This independent branch starts after preparation.'],
};

export function stageResults(stage: ProcessingStage, vi: boolean): string[] {
  const m = stage.metrics;
  const result: string[] = [];
  const number = (key: string) => typeof m[key] === 'number' ? m[key] as number : null;
  const add = (key: string, label: string) => { const value = number(key); if (value !== null) result.push(`${value.toLocaleString(vi ? 'vi' : 'en')} ${label}`); };
  if (stage.id === 'upload' && number('bytes') !== null) result.push(`${formatFileSize(number('bytes')!)}${number('total_bytes') ? ` / ${formatFileSize(number('total_bytes')!)}` : ''}`);
  if (stage.id === 'prepare') {
    if (number('width') && number('height')) result.push(`${m.width} × ${m.height} px`);
    if (number('duration_ms')) result.push(formatDuration(number('duration_ms')!));
    add('source_frames', vi ? 'frame' : 'frames');
    if (number('fps')) result.push(`${number('fps')!.toFixed(2)} FPS`);
    if (number('encoded_ms') !== null && number('duration_ms')) result.push(`${formatDuration(number('encoded_ms')!)} / ${formatDuration(number('duration_ms')!)}`);
  }
  if (stage.id === 'tracking') {
    if (number('read_frames') !== null) result.push(`${m.read_frames} / ${m.source_frames ?? '—'} ${vi ? 'frame đọc' : 'frames read'}`);
    add('analyzed_frames', vi ? 'frame phân tích' : 'frames analyzed');
    if (number('analysis_fps') !== null) result.push(`${m.analysis_fps} FPS`);
  }
  if (stage.id === 'selection') {
    if (number('scanned_frames') !== null) result.push(`${m.scanned_frames} / ${m.total_frames ?? '—'} ${vi ? 'frame đánh giá' : 'frames scored'}`);
    add('selected_crops', vi ? 'ảnh được chọn' : 'selected images');
    add('saved_crops', vi ? 'ảnh đã ghi' : 'images written');
  }
  if (stage.id.endsWith('_attributes')) {
    if (number('processed_objects') !== null) result.push(`${m.processed_objects} / ${m.total_objects ?? '—'} ${vi ? 'đối tượng' : 'objects'}`);
    if (stage.id === 'vehicle_attributes') add('known_vehicle_colors', vi ? 'xe có màu xác định' : 'vehicles with known color');
  }
  if (stage.id.endsWith('_evidence')) add('evidence_images', vi ? 'ảnh đã làm mờ và lưu' : 'blurred evidence images');
  if (stage.id.endsWith('_index')) {
    add('embedded_objects', vi ? 'bản ghi đã tạo embedding' : 'embedded records');
    add('indexed_objects', vi ? 'bản ghi trong chỉ mục' : 'indexed records');
    add('rejected_objects', vi ? 'bản ghi không đủ điều kiện index' : 'records excluded from indexing');
  }
  if (stage.id === 'privacy') {
    if (m.cached === true) result.push(vi ? 'Dùng lại video đã làm mờ' : 'Reusing existing blurred video');
    if (number('processed_frames') !== null) result.push(`${m.processed_frames} / ${m.source_frames ?? '—'} ${vi ? 'frame' : 'frames'}`);
    add('head_regions', vi ? 'lượt làm mờ đầu/mặt' : 'head/face regions blurred');
    add('plate_regions', vi ? 'lượt làm mờ biển số' : 'plate regions blurred');
  }
  if (stage.id.startsWith('person_')) add('persons', vi ? 'người' : 'people');
  else if (stage.id.startsWith('vehicle_')) add('vehicles', vi ? 'xe' : 'vehicles');
  else if (number('persons') !== null || number('vehicles') !== null) result.push(
    `${number('persons') ?? 0} ${vi ? stage.id === 'tracking' ? 'track người' : 'người' : 'people'} · ${number('vehicles') ?? 0} ${vi ? stage.id === 'tracking' ? 'track xe' : 'xe' : 'vehicles'}`,
  );
  return result;
}
