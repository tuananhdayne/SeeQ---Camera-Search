# CamSearch · Slide, thumbnail và logo

Bộ thiết kế đồng bộ với giao diện CamSearch: giấy kem/terracotta cho phần giới thiệu, xanh đêm/periwinkle cho phần kỹ thuật.

- [PowerPoint chỉnh sửa được, 12 slide](camsearch/CamSearch-pitch-deck.pptx)
- [Bản PDF](camsearch/CamSearch-slides.pdf)
- [Trình chiếu HTML offline](camsearch/CamSearch-slides.html)
- [Thumbnail 1920×1080](camsearch/CamSearch-thumbnail.png)
- [Thumbnail 1280×720](camsearch/Thumbnail-1280x720.png)
- [Tổng quan 12 slide](camsearch/CamSearch-contact-sheet.jpg)
- [Logo và icon SVG/PNG](camsearch/brand/)
- [Ghi chú thuyết trình và nguồn nội dung](camsearch/speaker-notes.md)
- [Hướng dẫn bộ nhận diện](camsearch/README.md)

HTML hỗ trợ phím mũi tên, Space, Home/End, thao tác vuốt và toàn màn hình. Phím `N` mở ghi chú. PowerPoint cũng có speaker notes cho từng slide.

Nội dung: giới thiệu, vấn đề, giải pháp, demo minh họa, kiến trúc, công nghệ, benchmark có nguồn/phạm vi, độ tin cậy, ứng dụng pilot, đội ngũ, lộ trình và Q&A. Minh họa giao diện không phải ảnh chụp kết quả thực tế. Benchmark lấy từ báo cáo đã lưu trong repository.

Logo mới đã được tích hợp vào trang chủ, đăng nhập, workspace và favicon qua component `BrandMark.tsx`; màu icon tự nhận theo theme.

Tạo lại bằng `create-camsearch-brand.cjs`; kiểm tra viewport và xuất PDF bằng `validate-camsearch.cjs`. Các script dùng Node và thư viện bundled runtime trên máy thiết kế.
