import type { NextConfig } from "next";

// Static export: `next build` writes plain HTML/JS to out/, served by nginx in Docker.
// The PHP API address is baked in at build time from NEXT_PUBLIC_API_URL.
const nextConfig: NextConfig = {
  output: "export",
  trailingSlash: true,
  images: { unoptimized: true },
  reactStrictMode: true,
};

export default nextConfig;
