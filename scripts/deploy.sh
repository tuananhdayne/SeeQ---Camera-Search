#!/usr/bin/env bash
# ==============================================================================
# CamSearch (P-002) - VPS Deployment & Update Script
# Chạy script này trên VPS để build và chạy hệ thống bằng Docker Compose
# ==============================================================================

set -e

BRANCH="${1:-$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo "dev")}"
echo "🚀 [Deploy] Bắt đầu triển khai CamSearch trên branch: $BRANCH"

# 1. Kiểm tra Docker & Docker Compose
echo "🔍 [Kiểm tra] Kiểm tra công cụ Docker..."
DOCKER_CMD=""
if docker compose version &> /dev/null; then
    DOCKER_CMD="docker compose"
elif sudo docker compose version &> /dev/null; then
    DOCKER_CMD="sudo docker compose"
elif command -v docker-compose &> /dev/null; then
    DOCKER_CMD="docker-compose"
elif sudo command -v docker-compose &> /dev/null; then
    DOCKER_CMD="sudo docker-compose"
fi

if [ -z "$DOCKER_CMD" ]; then
    echo "❌ [Lỗi] Máy chủ chưa cài đặt Docker hoặc Docker Compose!"
    echo "------------------------------------------------------------------"
    echo "💡 Hãy chạy lệnh sau trên VPS để cài đặt nhanh:"
    echo "   sudo apt-get update && sudo apt-get install -y docker.io docker-compose-plugin"
    echo "   sudo usermod -aG docker \$USER"
    echo "   sudo systemctl enable --now docker"
    echo "------------------------------------------------------------------"
    echo "Sau khi cài đặt xong, hãy chạy lại: ./scripts/deploy.sh $BRANCH"
    exit 1
fi
echo "   -> Sử dụng lệnh: $DOCKER_CMD"

# 2. Kiểm tra file .env
if [ ! -f ".env" ]; then
    echo "⚠️  [Cảnh báo] Chưa tìm thấy file .env. Đang tạo từ .env.example..."
    cp .env.example .env
    echo "❗ Vui lòng chỉnh sửa .env để điền OPENAI_API_KEY hoặc GEMINI_API_KEY nếu cần."
fi

# 3. Tạo các thư mục lưu trữ dữ liệu nếu chưa có
echo "📁 [Storage] Chuẩn bị thư mục dữ liệu..."
mkdir -p data/index/qdrant
mkdir -p data/cache/huggingface
mkdir -p data/videos
mkdir -p data/tracking

# 4. Tắt PM2 nếu đang chạy để giải phóng port 8000 và 5173
if command -v pm2 &> /dev/null; then
    echo "🛑 [PM2] Dừng các tiến trình PM2 cũ để giải phóng cổng..."
    pm2 stop all 2>/dev/null || true
fi

# 5. Cập nhật mã nguồn mới nhất từ git
echo "📥 [Git] Cập nhật mã nguồn mới nhất..."
git fetch origin "$BRANCH" || true
git checkout "$BRANCH" || true
git pull origin "$BRANCH" || true

# 6. Build và khởi chạy Docker Compose trong chế độ background
echo "🐳 [Docker] Đang build và khởi động các container..."
$DOCKER_CMD down --remove-orphans || true
$DOCKER_CMD up -d --build
echo "🔍 [Docker] Trạng thái container:"
$DOCKER_CMD ps

echo "=================================================================="
echo "✅ Triển khai thành công!"
echo "🌐 Frontend URL:  http://c4-app-002.site (hoặc http://localhost:5173)"
echo "📡 Backend API:   http://localhost:8000/docs"
echo "📜 Xem logs:      $DOCKER_CMD logs -f"
echo "⏹️  Dừng hệ thống: $DOCKER_CMD down"
echo "=================================================================="
