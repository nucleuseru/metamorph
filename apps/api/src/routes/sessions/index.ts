import { Effect } from "effect";
import { HttpApiBuilder } from "effect/http-api";

import { Api } from "../../api/index.ts";
import { makeSessionControlHandlers } from "./control.ts";
import { makeSessionHelpers } from "./helpers.ts";
import { makeSessionLifecycleHandlers } from "./lifecycle.ts";
import { makeSessionWebRtcHandlers } from "./webrtc.ts";

export const SessionsHandlers = HttpApiBuilder.group(
  Api,
  "sessions",
  Effect.fn(function* (handlers) {
    const helpers = yield* makeSessionHelpers;
    const withLifecycle = yield* makeSessionLifecycleHandlers(handlers, helpers);
    const withControl = yield* makeSessionControlHandlers(withLifecycle, helpers);
    return yield* makeSessionWebRtcHandlers(withControl, helpers);
  }),
);
