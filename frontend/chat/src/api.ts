/** The two routes a customer's page uses. */
export interface Line {
  seq: number;
  sender: "agent" | "customer" | "ops";
  text: string;
  at: string;
}

export interface Chat {
  awb: string;
  brand: string;
  reason_code: string;
  status: "open" | "human" | "closed";
  state: "waiting" | "replied" | "needs_person" | "booked" | "returned" | "stopped" | "closed";
  messages: Line[];
}

async function call(path: string, body?: unknown, key = ""): Promise<Chat> {
  const response = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers: body === undefined ? {} : { "Content-Type": "application/json", "Idempotency-Key": key },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) throw new Error(String(response.status));
  return (await response.json()) as Chat;
}

const own = (id: string) => `/api/chat/${encodeURIComponent(id)}`;

/** Lets the server get ready for a message. The page works without it. */
export const opened = (id: string) => void fetch(`${own(id)}/open`, { method: "POST" }).catch(() => {});
export const load = (id: string) => call(own(id));
/** `key` stays the same when a message is sent again, so the server answers it once. */
export const say = (id: string, text: string, key: string) => call(`${own(id)}/messages`, { text }, key);
