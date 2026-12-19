"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useAuth } from "@/lib/auth";

const LINKS = [
  { href: "/", label: "Dashboard" },
  { href: "/catalog/", label: "Attack catalog" },
  { href: "/detect/", label: "Detect" },
  { href: "/history/", label: "My results" },
];

export default function Nav() {
  const path = usePathname();
  const router = useRouter();
  const { user, ready, logout } = useAuth();

  return (
    <header className="site-header">
      <div className="wrap header-row">
        <Link href="/" className="brand">
          <span className="brand-mark" aria-hidden="true">◆</span> FL-XAI IIoT Intrusion Detection
        </Link>
        <nav className="nav" aria-label="Main">
          {LINKS.map((l) => (
            <Link key={l.href} href={l.href} aria-current={path === l.href || (l.href !== "/" && path.startsWith(l.href)) ? "page" : undefined}>
              {l.label}
            </Link>
          ))}
        </nav>
        <div className="user-box">
          {!ready ? null : user ? (
            <>
              <span className="muted">Hi, {user.name}</span>
              <button
                type="button"
                className="btn ghost small"
                onClick={async () => {
                  await logout();
                  router.push("/login/");
                }}
              >
                Log out
              </button>
            </>
          ) : (
            <>
              <Link className="btn ghost small" href="/login/">Log in</Link>
              <Link className="btn small" href="/register/">Register</Link>
            </>
          )}
        </div>
      </div>
    </header>
  );
}
