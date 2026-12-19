import type { Metadata } from "next";
import type { ReactNode } from "react";
import Nav from "@/components/Nav";
import { AuthProvider } from "@/lib/auth";
import "./globals.css";

export const metadata: Metadata = {
  title: "FL-XAI IIoT Intrusion Detection",
  description: "Detect cyberattacks in IIoT network traffic: Next.js frontend, PHP API and a Python ML inference service.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>
        <AuthProvider>
          <Nav />
          <main className="wrap main">{children}</main>
          <footer className="wrap footer">
            Walijah Tariq (232003, BSSE-VII-A) · Next.js → PHP API → Python ML service ·{" "}
            <a href="https://github.com/WalijahTariq/FL-XAI-Intrusion-Detection-IIoT">GitHub</a>
          </footer>
        </AuthProvider>
      </body>
    </html>
  );
}
