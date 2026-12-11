# Results website, built with Vite and served by nginx.
# Stage 1 builds the page; stage 2 only keeps the built files (small image).

# ---- stage 1: build -------------------------------------------------------
FROM node:22-alpine AS build
WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci

COPY . .
# Address of the Flask API as seen from the user's browser (not the
# container name "backend": the browser runs on the host computer).
ARG VITE_API_URL=http://localhost:5000
ENV VITE_API_URL=$VITE_API_URL
RUN npm run build

# ---- stage 2: serve -------------------------------------------------------
FROM nginx:1.27-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
