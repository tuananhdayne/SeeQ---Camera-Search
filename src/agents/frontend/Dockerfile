# ============================================
# CamSearch Frontend Dockerfile
# Multi-stage build with Node 20 & Nginx Alpine
# ============================================

# ---- Stage 1: Build Production Bundle ----
FROM node:20-alpine AS builder

WORKDIR /app

# Sao chép file khai báo dependency
COPY package*.json ./

# Cài đúng dependency đã khóa trong package-lock.json
RUN npm ci

# Sao chép toàn bộ mã nguồn frontend
COPY . .

# Build production bundle ra thư mục dist/
RUN npm run build

# ---- Stage 2: Nginx Web Server & Reverse Proxy ----
FROM nginx:alpine

# Sao chép file cấu hình Nginx riêng cho frontend
COPY nginx.conf /etc/nginx/conf.d/default.conf

# Sao chép các file tĩnh đã build từ builder stage
COPY --from=builder /app/dist /usr/share/nginx/html

EXPOSE 5173

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD wget -q --spider http://127.0.0.1:5173/healthz || exit 1

CMD ["nginx", "-g", "daemon off;"]
