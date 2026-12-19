"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState, type FormEvent } from "react";
import { useAuth } from "@/lib/auth";

export default function AuthForm({ mode }: { mode: "login" | "register" }) {
  const { login, register } = useAuth();
  const router = useRouter();
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setError("");
    setBusy(true);
    try {
      if (mode === "register") await register(name, email, password);
      else await login(email, password);
      router.push("/detect/");
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="card">
      <h1>{mode === "register" ? "Create an account" : "Log in"}</h1>
      <form className="stack" onSubmit={submit}>
        {mode === "register" && (
          <label>Name<input name="name" value={name} onChange={(e) => setName(e.target.value)} required autoComplete="name" /></label>
        )}
        <label>Email<input name="email" type="email" value={email} onChange={(e) => setEmail(e.target.value)} required autoComplete="email" /></label>
        <label>
          Password
          <input name="password" type="password" value={password} onChange={(e) => setPassword(e.target.value)} required minLength={8}
            autoComplete={mode === "register" ? "new-password" : "current-password"} />
        </label>
        {error && <p className="error-box" role="alert">{error}</p>}
        <button className="btn" type="submit" disabled={busy}>{busy ? "Please wait…" : mode === "register" ? "Register" : "Log in"}</button>
        <p className="muted">
          {mode === "register" ? <>Already have an account? <Link href="/login/">Log in</Link></> : <>New here? <Link href="/register/">Create an account</Link></>}
        </p>
      </form>
    </section>
  );
}
