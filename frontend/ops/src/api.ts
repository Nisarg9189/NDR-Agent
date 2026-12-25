export type State = "waiting" | "replied" | "needs_person" | "booked" | "returned" | "stopped" | "closed";
export type Status = "open" | "human" | "closed";

export interface Line {
  seq: number;
  sender: "agent" | "customer" | "ops";
  text: string;
  at: string;
}

export interface Row {
  id: string;
  awb: string;
  brand: string;
  reason_code: string;
  language: string;
  status: Status;
  state: State;
  outcome: "booked" | "returned" | null;
  created_at: string;
  updated_at: string;
  resolved_after_seconds: number | null;
  handoff: string;
  cost_inr: number;
  gpu_inr: number;
  cost_state: "recorded" | "none" | "missing";
  customer_messages: number;
  /** Part of the live demo, which the results leave out. */
  demo: boolean;
  /** A script plays this customer. */
  scripted: boolean;
}

/** The live demo: what it is doing now, and its totals since the last reset. */
export interface Demo {
  available: boolean;
  polling: boolean;
  loading: boolean;
  found: number;
  started: number;
  already: number;
  failed: number;
  next_poll_at: number | null;
  playing: boolean;
  played: number;
  to_play: number;
  resetting: boolean;
  problem: string;
  contacted: number;
  replied: number;
  saved: number;
  cost_inr: number;
}

export interface Inbox {
  demo: Demo;
  metrics: {
    contacted: number;
    resolved: number;
    rescued_percent: number;
    minutes_to_resolve: number | null;
    needs_person: number;
    cost_inr: number;
    gpu_inr: number;
    gpu_awake_inr: number;
    cost_per_rescue_inr: number | null;
  };
  conversations: Row[];
  tms_online: boolean | null;
  tms_checked_at: number | null;
}

export interface Shipment {
  status: string;
  payment_mode: string;
  city: string;
  next_attempt: string;
  message_limit: number;
}

export interface Detail {
  conversation: Row;
  messages: Line[];
  actions: { at: number; action: string; detail: string }[];
}

/** A change a person saves in the TMS. */
export interface Change {
  action: "reschedule" | "address" | "landmark" | "prepaid" | "return";
  date?: string;
  slot?: string;
  line1?: string;
  landmark?: string;
  city?: string;
  pincode?: string;
}

/** What a brand allows and how it sounds; `saved_at` is empty until the team changes it. */
export interface Brand {
  name: string;
  tone: string;
  actions: string[];
  languages: string[];
  saved_at: string | null;
}

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
  ) {
    super(code);
  }
}

async function call<T>(path: string, options: { token?: string; body?: unknown; post?: boolean; method?: string } = {}): Promise<T> {
  const headers: Record<string, string> = {};
  if (options.token) headers.Authorization = `Bearer ${options.token}`;
  if (options.body !== undefined) headers["Content-Type"] = "application/json";
  const response = await fetch(path, {
    method: options.method ?? (options.post || options.body !== undefined ? "POST" : "GET"),
    headers,
    body: options.body === undefined ? undefined : JSON.stringify(options.body),
  });
  if (!response.ok) {
    const detail = await response.json().then((b) => String(b.detail), () => "");
    throw new ApiError(response.status, detail);
  }
  return (await response.json()) as T;
}

/** A pass for the console, which runs out by itself. */
export const signIn = (email: string, password: string) =>
  call<{ token: string }>("/api/ops/sign-in", { body: { email, password } }).then((pass) => pass.token);

const one = (id: string) => `/api/ops/conversations/${encodeURIComponent(id)}`;
const brand = (name: string) => `/api/ops/brands/${encodeURIComponent(name)}`;
export const ops = (token: string) => ({
  /** Lets the server get ready for a chat. The console works without it. */
  opened: () =>
    void fetch("/api/ops/open", { method: "POST", headers: { Authorization: `Bearer ${token}` } }).catch(() => {}),
  signOut: () =>
    void fetch("/api/ops/sign-out", { method: "POST", headers: { Authorization: `Bearer ${token}` } }).catch(() => {}),
  inbox: () => call<Inbox>("/api/ops/conversations", { token }),
  detail: (id: string) => call<Detail>(one(id), { token }),
  takeOver: (id: string) => call<Detail>(`${one(id)}/takeover`, { token, post: true }),
  handBack: (id: string) => call<Detail>(`${one(id)}/hand-back`, { token, post: true }),
  change: (id: string, change: Change) => call<Detail>(`${one(id)}/change`, { token, body: change }),
  close: (id: string) => call<Detail>(`${one(id)}/close`, { token, post: true }),
  shipment: (id: string) => call<Shipment>(`${one(id)}/shipment`, { token }),
  say: (id: string, text: string) => call<Detail>(`${one(id)}/messages`, { token, body: { text } }),
  brands: () => call<Brand[]>("/api/ops/brands", { token }),
  saveBrand: ({ name, tone, actions, languages }: Brand) =>
    call<Brand>(brand(name), { token, method: "PUT", body: { tone, actions, languages } }),
  resetBrand: (name: string) => call<Brand>(brand(name), { token, method: "DELETE" }),
  demo: () => call<Row>("/api/ops/demo", { token, post: true }),
  liveDemo: (action: "poll" | "stop" | "play" | "reset") =>
    call<unknown>(`/api/ops/live-demo/${action}`, { token, post: true }),
});

