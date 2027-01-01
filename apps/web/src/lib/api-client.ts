import type {
  AssetKind,
  CreatePersonaRequest,
  CreateSessionRequest,
  EngineConfigUpdateResponse,
  HotSwapConfigRequest,
  MediaAssetResponse,
  Modality,
  PersonaResponse,
  SessionConnectionInfo,
  SessionDetailResponse,
  SessionEngineStatusResponse,
  SessionEvent,
  SessionIceServersResponse,
  SessionInitialConfig,
  SessionTokenResponse,
  SessionWebRtcIceRestartRequest,
  SessionWebRtcOfferRequest,
  UpdatePersonaRequest,
  WebRtcAnswerResponse,
  WebRtcIceCandidateRequest,
  WebRtcIceRestartResponse,
  WebRtcOkResponse,
} from "@metamorph/shared";

export const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:3001";

export class ApiError extends Error {
  readonly status: number;
  readonly code?: string | undefined;
  readonly existingSessionId?: string | undefined;

  constructor(
    message: string,
    status: number,
    options?: { code?: string | undefined; existingSessionId?: string | undefined },
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = options?.code;
    this.existingSessionId = options?.existingSessionId;
  }
}

export type MediaAsset = MediaAssetResponse;
export type Persona = PersonaResponse;
export type CreatePersonaInput = CreatePersonaRequest;
export type UpdatePersonaInput = UpdatePersonaRequest;
export type SessionDetail = SessionDetailResponse;
export type CreateSessionInput = CreateSessionRequest;
export type HotSwapConfigInput = HotSwapConfigRequest;
export type WebRtcOfferPayload = SessionWebRtcOfferRequest;
export type WebRtcIceRestartPayload = SessionWebRtcIceRestartRequest;

export type {
  SessionConnectionInfo,
  SessionIceServersResponse,
  SessionInitialConfig,
  SessionTokenResponse,
};

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  const isFormData = typeof FormData !== "undefined" && init?.body instanceof FormData;
  if (!isFormData && init?.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const res = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers,
    credentials: "include",
  });

  if (res.status === 204) {
    return undefined as T;
  }

  const text = await res.text();
  let parsed: Record<string, unknown> | null = null;
  if (text) {
    try {
      parsed = JSON.parse(text) as Record<string, unknown>;
    } catch {
      parsed = null;
    }
  }

  if (!res.ok) {
    const message =
      (typeof parsed?.message === "string" && parsed.message) ||
      (typeof parsed?.error === "string" && parsed.error) ||
      text ||
      `Request failed with status ${res.status}`;
    const rawTag = parsed ? Reflect.get(parsed, "_tag") : undefined;
    const code = typeof rawTag === "string" ? rawTag : undefined;
    const existingSessionId =
      typeof parsed?.existingSessionId === "string" ? parsed.existingSessionId : undefined;
    throw new ApiError(message, res.status, { code, existingSessionId });
  }

  return parsed as T;
}

// --- Assets ---

export async function uploadAsset(input: {
  kind: AssetKind;
  name?: string;
  file: File;
}): Promise<MediaAsset> {
  const form = new FormData();
  form.append("kind", input.kind);
  if (input.name?.trim()) {
    form.append("name", input.name.trim());
  }
  form.append("file", input.file);
  return apiFetch<MediaAsset>("/assets", {
    method: "POST",
    body: form,
  });
}

// --- Personas ---

export async function listPersonas(): Promise<Persona[]> {
  const data = await apiFetch<{ personas: Persona[] }>("/personas");
  return data.personas;
}

export async function createPersona(body: CreatePersonaInput): Promise<Persona> {
  return apiFetch<Persona>("/personas", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export async function updatePersona(id: string, body: UpdatePersonaInput): Promise<Persona> {
  return apiFetch<Persona>(`/personas/${encodeURIComponent(id)}`, {
    method: "PATCH",
    body: JSON.stringify(body),
  });
}

export async function deletePersona(id: string): Promise<void> {
  await apiFetch<void>(`/personas/${encodeURIComponent(id)}`, { method: "DELETE" });
}

// --- Sessions ---

export async function createSession(body: CreateSessionInput): Promise<SessionDetail> {
  return apiFetch<SessionDetail>("/sessions", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export async function getActiveSession(options?: {
  readonly includeCredentials?: boolean;
}): Promise<SessionDetail | null> {
  const qs = options?.includeCredentials === false ? "?includeCredentials=false" : "";
  return apiFetch<SessionDetail | null>(`/sessions/active${qs}`);
}

export async function getSession(id: string): Promise<SessionDetail> {
  return apiFetch<SessionDetail>(`/sessions/${encodeURIComponent(id)}`);
}

export async function mintSessionToken(
  id: string,
  body?: { modalities?: ReadonlyArray<Modality>; ttlSeconds?: number },
): Promise<SessionTokenResponse> {
  return apiFetch<SessionTokenResponse>(`/sessions/${encodeURIComponent(id)}/token`, {
    method: "POST",
    body: body ? JSON.stringify(body) : JSON.stringify({}),
  });
}

export async function getSessionEngineStatus(id: string): Promise<SessionEngineStatusResponse> {
  return apiFetch<SessionEngineStatusResponse>(`/sessions/${encodeURIComponent(id)}/status`);
}

export async function updateSessionConfig(
  id: string,
  body: HotSwapConfigInput,
): Promise<EngineConfigUpdateResponse> {
  return apiFetch<EngineConfigUpdateResponse>(`/sessions/${encodeURIComponent(id)}/config`, {
    method: "PATCH",
    body: JSON.stringify(body),
  });
}

export async function stopSession(id: string): Promise<SessionDetail> {
  return apiFetch<SessionDetail>(`/sessions/${encodeURIComponent(id)}`, {
    method: "DELETE",
  });
}

export async function sendWebRtcOffer(
  id: string,
  body: WebRtcOfferPayload,
): Promise<WebRtcAnswerResponse> {
  return apiFetch<WebRtcAnswerResponse>(`/sessions/${encodeURIComponent(id)}/webrtc/offer`, {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export async function sendWebRtcIceCandidate(
  id: string,
  body: WebRtcIceCandidateRequest,
): Promise<WebRtcOkResponse> {
  return apiFetch<WebRtcOkResponse>(`/sessions/${encodeURIComponent(id)}/webrtc/ice`, {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export async function sendWebRtcIceRestart(
  id: string,
  body: WebRtcIceRestartPayload,
): Promise<WebRtcIceRestartResponse> {
  return apiFetch<WebRtcIceRestartResponse>(
    `/sessions/${encodeURIComponent(id)}/webrtc/ice-restart`,
    {
      method: "POST",
      body: JSON.stringify(body),
    },
  );
}

export async function closeWebRtcPeer(
  id: string,
  peerId: string,
  options?: { readonly keepalive?: boolean },
): Promise<WebRtcOkResponse> {
  return apiFetch<WebRtcOkResponse>(
    `/sessions/${encodeURIComponent(id)}/webrtc/${encodeURIComponent(peerId)}`,
    {
      method: "DELETE",
      ...(options?.keepalive ? { keepalive: true } : {}),
    },
  );
}

export async function refreshWebRtcIceServers(id: string): Promise<SessionIceServersResponse> {
  return apiFetch<SessionIceServersResponse>(
    `/sessions/${encodeURIComponent(id)}/webrtc/ice-servers`,
    {
      method: "POST",
      body: JSON.stringify({}),
    },
  );
}

export function subscribeSessionEvents(
  id: string,
  onEvent: (event: SessionEvent) => void,
  onError?: (err: Event) => void,
): () => void {
  const source = new EventSource(`${API_BASE_URL}/sessions/${encodeURIComponent(id)}/events`, {
    withCredentials: true,
  });

  source.addEventListener("message", (msg) => {
    try {
      const parsed = JSON.parse(msg.data) as SessionEvent;
      onEvent(parsed);
    } catch {
      // ignore malformed keepalive/comments
    }
  });

  source.addEventListener("error", (err) => {
    onError?.(err);
  });

  return () => {
    source.close();
  };
}
