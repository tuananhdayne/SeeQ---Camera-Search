import type { ObjectClass, VehicleValue } from './api';

const labels: Record<ObjectClass, string> = { person: 'Người', bicycle: 'Xe đạp', car: 'Ô tô', motorcycle: 'Xe máy', bus: 'Xe buýt', truck: 'Xe tải' };
const fields: Record<string, string> = {
  object_visible: 'Đối tượng thấy rõ', color: 'Màu thân xe', visible_text: 'Chữ trên xe',
  bicycle_type: 'Loại xe đạp', has_basket: 'Giỏ xe', has_rear_rack: 'Giá chở đồ sau', rider_present: 'Có người điều khiển',
  motorcycle_type: 'Loại xe máy', plate_text: 'Biển số đọc được', has_top_box: 'Thùng đồ phía sau',
  body_style: 'Kiểu thân xe', has_roof_rack: 'Giá trên nóc', has_roof_cargo: 'Hàng trên nóc',
  bus_type: 'Loại xe buýt', route_text: 'Tuyến hiển thị', cargo_body: 'Kiểu thùng xe', trailer_present: 'Rơ moóc', cargo_visible: 'Hàng hóa nhìn thấy',
};
const values: Record<string, string> = {
  black: 'đen', white: 'trắng', blue: 'xanh dương', green: 'xanh lá', gray: 'xám', red: 'đỏ', yellow: 'vàng', orange: 'cam', brown: 'nâu', beige: 'be', purple: 'tím', pink: 'hồng',
  road: 'đường trường', mountain: 'địa hình', city: 'thành phố', folding: 'gấp', electric: 'điện', other: 'khác',
  scooter: 'tay ga', underbone: 'xe số', sport: 'thể thao', cruiser: 'cruiser', sedan: 'sedan', hatchback: 'hatchback', suv: 'SUV', pickup: 'bán tải', van: 'van', coupe: 'coupe', convertible: 'mui trần',
  city_bus: 'xe buýt đô thị', coach: 'xe khách', minibus: 'xe buýt nhỏ', school_bus: 'xe đưa đón học sinh',
  open_bed: 'thùng hở', box: 'thùng kín', tanker: 'bồn', dump: 'ben', flatbed: 'sàn', tractor: 'đầu kéo',
};
export const objectLabel = (objectClass: ObjectClass | undefined, locale: string) => locale === 'vi' ? labels[objectClass ?? 'person'] : objectClass ?? 'person';
export const vehicleFieldLabel = (field: string, locale: string) => locale === 'vi' ? fields[field] ?? field : field.replaceAll('_', ' ');
export function vehicleValueLabel(value: VehicleValue['value'], locale: string, field: string): string {
  if (value === null) return locale === 'vi' ? 'Chưa xác định' : 'Unknown';
  if (typeof value === 'boolean') return value ? locale === 'vi' ? 'Có' : 'Yes' : locale === 'vi' ? 'Không' : 'No';
  const translate = (text: string) => locale === 'vi' && !['plate_text', 'visible_text', 'route_text'].includes(field) ? values[text] ?? text : text;
  return Array.isArray(value) ? value.map(translate).join(', ') : translate(value);
}
