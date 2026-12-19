// Client for the PHP REST API (backend-php/). The base URL comes from
// NEXT_PUBLIC_API_URL at build time; the login token is kept in localStorage.

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/+$/, "");
const TOKEN_KEY = "flxai.token";

export interface User {
  id: number;
  name: string;
  email: string;
  created_at: string;
}

export interface TrafficClass {
  id: string;
  name: string;
  category: string;
  protocol: string;
  description: string;
  examples: number | { id: number; name: string; label: string }[];
}

export interface Sample {
  id: number;
  label: string;
  name: string;
  values: Record<string, string | number>;
}

export type VerdictKind = "normal" | "attack" | "unknown";

export interface Detection {
  id: number;
  model: string;
  sample_id: number | null;
  true_label: string | null;
  kind: VerdictKind;
  label: string;
  predicted_class: string;
  confidence: number;
  threshold: number;
  correct: boolean | null;
  created_at: string;
  ranking?: { cls: string; p: number }[];
  record?: Record<string, string | number>;
}

export interface ModelInfo {
  description?: string;
  features: { name: string; kind: "number" | "text" }[];
  models: Record<string, {
    title: string;
    held_out: string | null;
    classes: string[];
    threshold: number;
    n_trees: number;
    evaluation: Record<string, number>;
  }>;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

function storage(): Storage | null {
  try {
    return typeof window === "undefined" ? null : window.localStorage;
  } catch {
    return null;
  }
}

export function getToken(): string | null {
  return storage()?.getItem(TOKEN_KEY) ?? null;
}

export function setToken(token: string | null): void {
  const s = storage();
  if (!s) return;
  if (token) s.setItem(TOKEN_KEY, token);
  else s.removeItem(TOKEN_KEY);
}

export async function api<T>(path: string, options: { method?: string; body?: unknown; auth?: boolean } = {}, fetcher: typeof fetch = fetch): Promise<T> {
  const headers: Record<string, string> = { Accept: "application/json" };
  if (options.body !== undefined) headers["Content-Type"] = "application/json";
  const token = getToken();
  if (options.auth && token) headers.Authorization = `Bearer ${token}`;
  let res: Response;
  try {
    res = await fetcher(`${API_URL}${path}`, {
      method: options.method ?? (options.body === undefined ? "GET" : "POST"),
      headers,
      body: options.body === undefined ? undefined : JSON.stringify(options.body),
    });
  } catch {
    throw new ApiError(0, `Cannot reach the API at ${API_URL}. Is the backend running?`);
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    if (res.status === 401 && options.auth) setToken(null);
    throw new ApiError(res.status, (data as { error?: string }).error ?? `HTTP ${res.status}`);
  }
  return data as T;
}

// ---- endpoints --------------------------------------------------------------
export const Api = {
  health: () => api<{ status: string; database: string; ml_service: string; version: string; php: string }>("/api/health"),
  register: (name: string, email: string, password: string) =>
    api<{ user: User; token: string }>("/api/auth/register", { body: { name, email, password } }),
  login: (email: string, password: string) => api<{ user: User; token: string }>("/api/auth/login", { body: { email, password } }),
  me: () => api<{ user: User }>("/api/auth/me", { auth: true }),
  logout: () => api<{ status: string }>("/api/auth/logout", { method: "POST", auth: true }),
  catalog: () => api<{ classes: TrafficClass[] }>("/api/catalog"),
  catalogItem: (id: string) => api<TrafficClass>(`/api/catalog/${encodeURIComponent(id)}`),
  samples: () => api<{ samples: { id: number; label: string; name: string }[] }>("/api/samples"),
  sample: (id: number) => api<Sample>(`/api/samples/${id}`),
  model: () => api<ModelInfo>("/api/model"),
  metrics: () => api<Record<string, unknown>>("/api/metrics"),
  detect: (input: { sample_id?: number; record?: Record<string, string | number>; model: string }) =>
    api<{ result: Detection }>("/api/detections", { body: input, auth: true }),
  detections: () => api<{ results: Detection[] }>("/api/detections", { auth: true }),
  detection: (id: number) => api<{ result: Detection }>(`/api/detections/${id}`, { auth: true }),
};
