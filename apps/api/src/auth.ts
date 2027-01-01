import { betterAuth, type BetterAuthOptions } from "better-auth";
import { drizzleAdapter } from "better-auth/adapters/drizzle";
import { drizzle } from "drizzle-orm/node-postgres";
import type { Pool } from "pg";

import { relations, schema } from "./db/schema.ts";

interface AuthConfig {
  readonly database: BetterAuthOptions["database"];
  readonly secret: string;
  readonly baseUrl: string;
  readonly trustedOrigins: ReadonlyArray<string>;
  readonly googleClientId?: string | undefined;
  readonly googleClientSecret?: string | undefined;
}

function isCrossSiteHttps(baseUrl: string, trustedOrigins: ReadonlyArray<string>): boolean {
  let baseParsed: URL;
  try {
    baseParsed = new URL(baseUrl);
  } catch {
    return false;
  }
  if (baseParsed.protocol !== "https:") {
    return false;
  }
  const baseHost = baseParsed.hostname.toLowerCase();
  for (const origin of trustedOrigins) {
    try {
      const originParsed = new URL(origin);
      if (originParsed.hostname.toLowerCase() !== baseHost) {
        return true;
      }
    } catch {
      // ignore malformed origin entries
    }
  }
  return false;
}

export const createAuth = (config: AuthConfig) =>
  betterAuth({
    appName: "Metamorph",
    baseURL: config.baseUrl,
    basePath: "/api/auth",
    secret: config.secret,
    database: config.database,
    trustedOrigins: [...config.trustedOrigins],
    ...(isCrossSiteHttps(config.baseUrl, config.trustedOrigins)
      ? {
          advanced: {
            useSecureCookies: true,
            defaultCookieAttributes: {
              sameSite: "none" as const,
              secure: true,
            },
          },
        }
      : {}),
    socialProviders:
      config.googleClientId && config.googleClientSecret
        ? {
            google: {
              clientId: config.googleClientId,
              clientSecret: config.googleClientSecret,
            },
          }
        : {},
    account: {
      encryptOAuthTokens: true,
    },
    rateLimit: {
      // In-process counters: no database round trip per request. Switch to
      // "database" or secondary storage when running multiple API replicas.
      storage: "memory",
    },
  });

export type AuthInstance = ReturnType<typeof createAuth>;
export type AuthSession = AuthInstance["$Infer"]["Session"];

export const createDrizzleDatabase = (pool: Pool): BetterAuthOptions["database"] =>
  drizzleAdapter(drizzle({ client: pool, relations }), { provider: "pg", schema });
