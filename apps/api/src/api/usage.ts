import { UsageSummaryResponse } from "@metamorph/shared";
import { HttpApiEndpoint, HttpApiGroup } from "effect/http-api";

import { AuthMiddleware } from "../middleware/auth.ts";

export class UsageGroup extends HttpApiGroup.make("usage")
  .add(
    HttpApiEndpoint.get("summary", "/summary", {
      success: UsageSummaryResponse,
    }),
  )
  .prefix("/usage")
  .middleware(AuthMiddleware) {}
