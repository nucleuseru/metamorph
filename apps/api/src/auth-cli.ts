import { Pool } from "pg";

import { createAuth, createDrizzleDatabase } from "./auth.ts";

/**
 * Entry point for the Better Auth CLI (`pnpm auth:schema`). Reads plain
 * environment variables; the running server builds its instance in
 * `services/auth.ts` instead so importing `auth.ts` has no side effects.
 */
export const auth = createAuth({
  database: createDrizzleDatabase(
    new Pool({ connectionString: process.env["DATABASE_URL"], max: 2 }),
  ),
  secret: process.env["BETTER_AUTH_SECRET"] ?? "",
  baseUrl: process.env["BETTER_AUTH_URL"] ?? "http://localhost:3001",
  trustedOrigins: (process.env["BETTER_AUTH_TRUSTED_ORIGINS"] ?? "http://localhost:3000")
    .split(",")
    .map((origin) => origin.trim())
    .filter((origin) => origin !== ""),
  googleClientId: process.env["GOOGLE_CLIENT_ID"],
  googleClientSecret: process.env["GOOGLE_CLIENT_SECRET"],
});
