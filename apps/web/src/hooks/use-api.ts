"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  createPersona,
  createSession,
  deletePersona,
  getActiveSession,
  getSessionEngineStatus,
  listPersonas,
  stopSession,
  updatePersona,
  updateSessionConfig,
  uploadAsset,
  type CreatePersonaInput,
  type CreateSessionInput,
  type HotSwapConfigInput,
  type UpdatePersonaInput,
} from "@/lib/api-client";

export const queryKeys = {
  personas: ["personas"] as const,
  activeSession: ["sessions", "active"] as const,
  activeSessionStatus: ["sessions", "active", "status"] as const,
  sessionEngineStatus: (id: string) => ["sessions", "engine-status", id] as const,
};

// --- Assets ---

export function useUploadAsset() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: uploadAsset,
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["assets"] });
    },
  });
}

// --- Personas ---

export function usePersonas() {
  return useQuery({
    queryKey: queryKeys.personas,
    queryFn: listPersonas,
  });
}

export function useCreatePersona() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: CreatePersonaInput) => createPersona(body),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: queryKeys.personas });
    },
  });
}

export function useUpdatePersona() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ id, body }: { id: string; body: UpdatePersonaInput }) => updatePersona(id, body),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: queryKeys.personas });
    },
  });
}

export function useDeletePersona() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: deletePersona,
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: queryKeys.personas });
    },
  });
}

// --- Sessions ---

export function useActiveSession(
  enabled = true,
  options?: { readonly includeCredentials?: boolean },
) {
  const includeCredentials = options?.includeCredentials !== false;
  return useQuery({
    queryKey: includeCredentials ? queryKeys.activeSession : queryKeys.activeSessionStatus,
    queryFn: () => getActiveSession({ includeCredentials }),
    enabled,
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      if (status === "provisioning" || status === "warming") return 3_000;
      return 15_000;
    },
  });
}

export function useSessionEngineStatus(id: string | null, enabled = false) {
  return useQuery({
    queryKey: queryKeys.sessionEngineStatus(id ?? ""),
    queryFn: () => getSessionEngineStatus(id!),
    enabled: Boolean(id) && enabled,
    refetchInterval: 5_000,
  });
}

export function useCreateSession() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: CreateSessionInput) => createSession(body),
    onSuccess: (session) => {
      qc.setQueryData(queryKeys.activeSession, session);
      qc.setQueryData(queryKeys.activeSessionStatus, session);
      void qc.invalidateQueries({ queryKey: ["sessions"] });
    },
  });
}

export function useStopSession() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => stopSession(id),
    onMutate: async () => {
      await qc.cancelQueries({ queryKey: queryKeys.activeSession });
      await qc.cancelQueries({ queryKey: queryKeys.activeSessionStatus });
    },
    onSuccess: () => {
      qc.setQueryData(queryKeys.activeSession, null);
      qc.setQueryData(queryKeys.activeSessionStatus, null);
      void qc.invalidateQueries({ queryKey: ["sessions"] });
    },
  });
}

export function useUpdateSessionConfig() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ id, body }: { id: string; body: HotSwapConfigInput }) =>
      updateSessionConfig(id, body),
    onSuccess: (_res, vars) => {
      void qc.invalidateQueries({ queryKey: queryKeys.sessionEngineStatus(vars.id) });
    },
  });
}
