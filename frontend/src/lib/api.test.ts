import { describe, expect, it, vi } from "vitest";
import { api, ApiError, API_URL } from "./api";

function fakeFetch(status: number, body: unknown) {
  return vi.fn(async () => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } }));
}

describe("api client", () => {
  it("calls the PHP API and returns JSON", async () => {
    const f = fakeFetch(200, { status: "ok" });
    const data = await api<{ status: string }>("/api/health", {}, f as unknown as typeof fetch);
    expect(data.status).toBe("ok");
    expect(f).toHaveBeenCalledWith(`${API_URL}/api/health`, expect.objectContaining({ method: "GET" }));
  });

  it("sends JSON bodies as POST", async () => {
    const f = fakeFetch(201, { token: "t" });
    await api("/api/auth/register", { body: { name: "A" } }, f as unknown as typeof fetch);
    const init = (f.mock.calls[0] as unknown as [string, RequestInit])[1];
    expect(init.method).toBe("POST");
    expect(init.body).toBe(JSON.stringify({ name: "A" }));
  });

  it("turns API errors into ApiError with the server message", async () => {
    const f = fakeFetch(422, { status: "error", error: "Password must be at least 8 characters." });
    await expect(api("/api/auth/register", { body: {} }, f as unknown as typeof fetch)).rejects.toMatchObject({
      status: 422,
      message: "Password must be at least 8 characters.",
    });
  });

  it("reports an unreachable API clearly", async () => {
    const f = vi.fn(async () => { throw new TypeError("fetch failed"); });
    const err = await api("/api/health", {}, f as unknown as typeof fetch).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).status).toBe(0);
  });
});
