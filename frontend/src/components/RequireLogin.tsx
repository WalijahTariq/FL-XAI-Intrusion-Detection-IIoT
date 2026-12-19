"use client";

import Link from "next/link";
import type { ReactNode } from "react";
import { useAuth } from "@/lib/auth";

/** Shows its children only to a logged-in user. */
export default function RequireLogin({ children }: { children: ReactNode }) {
  const { user, ready } = useAuth();
  if (!ready) return <p className="muted">Loading…</p>;
  if (!user) {
    return (
      <section className="card">
        <h2>Please log in</h2>
        <p>Detection requests and results are saved to your account.</p>
        <p>
          <Link className="btn" href="/login/">Log in</Link>{" "}
          <Link className="btn ghost" href="/register/">Create an account</Link>
        </p>
      </section>
    );
  }
  return <>{children}</>;
}
