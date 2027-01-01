import { SessionEvent } from "@metamorph/shared";
import { Config, Context, Effect, Layer, Option, PubSub, Redacted, Schema, Stream } from "effect";
import { Client } from "pg";

const PG_EVENT_CHANNEL = "metamorph_session_events";
const decodeSessionEvent = Schema.decodeUnknownSync(SessionEvent);

export interface OrchestratorEventBusShape {
  readonly publish: (event: SessionEvent) => Effect.Effect<void>;
  readonly subscribe: (sessionId: string) => Stream.Stream<SessionEvent>;
}

const makeInMemoryEventBus = Effect.gen(function* () {
  const pubsub = yield* PubSub.bounded<SessionEvent>({
    capacity: 256,
    replay: 32,
  });

  yield* Effect.addFinalizer(() => PubSub.shutdown(pubsub));

  const publish = Effect.fn("OrchestratorEventBus.publish")(function* (event: SessionEvent) {
    yield* PubSub.publish(pubsub, event);
  });

  const subscribeAll = Stream.fromPubSub(pubsub);
  const subscribe = (sessionId: string): Stream.Stream<SessionEvent> =>
    subscribeAll.pipe(Stream.filter((event) => event.sessionId === sessionId));

  return OrchestratorEventBus.of({
    publish,
    subscribe,
  });
});

export class OrchestratorEventBus extends Context.Service<
  OrchestratorEventBus,
  OrchestratorEventBusShape
>()("@metamorph/api/orchestrator/OrchestratorEventBus") {
  /** Single-process in-memory event bus (used by unit tests and local fallback). */
  static readonly layer = Layer.effect(OrchestratorEventBus, makeInMemoryEventBus);

  /**
   * Multi-replica Postgres `LISTEN/NOTIFY`-backed event bus. Falls back cleanly
   * to the in-memory `PubSub` when `DATABASE_URL` is unset or while reconnecting.
   */
  static readonly layerPostgres = Layer.effect(
    OrchestratorEventBus,
    Effect.gen(function* () {
      const dbUrlOpt = yield* Config.option(Config.Redacted("DATABASE_URL"));
      if (Option.isNone(dbUrlOpt) || Redacted.value(dbUrlOpt.value).trim() === "") {
        return yield* makeInMemoryEventBus;
      }

      const connectionString = Redacted.value(dbUrlOpt.value);
      const pubsub = yield* PubSub.bounded<SessionEvent>({
        capacity: 256,
        replay: 32,
      });

      let listener: Client | null = null;
      let stopped = false;
      let reconnectTimer: ReturnType<typeof setTimeout> | null = null;

      const closeListener = async () => {
        if (reconnectTimer !== null) {
          clearTimeout(reconnectTimer);
          reconnectTimer = null;
        }
        const current = listener;
        listener = null;
        if (current) {
          current.removeAllListeners();
          await current.end().catch(() => undefined);
        }
      };

      const scheduleReconnect = () => {
        if (stopped || reconnectTimer !== null) return;
        reconnectTimer = setTimeout(() => {
          reconnectTimer = null;
          void connectListener();
        }, 2_000);
      };

      const connectListener = async (): Promise<void> => {
        if (stopped) return;
        const client = new Client({ connectionString });
        client.on("notification", (msg) => {
          if (msg.channel !== PG_EVENT_CHANNEL || !msg.payload) return;
          try {
            const parsed = decodeSessionEvent(JSON.parse(msg.payload));
            PubSub.publishUnsafe(pubsub, parsed);
          } catch {
            // Ignore malformed notifications
          }
        });
        client.on("error", () => {
          void closeListener().then(scheduleReconnect);
        });
        client.on("end", () => {
          if (!stopped && listener === client) {
            listener = null;
            scheduleReconnect();
          }
        });

        try {
          await client.connect();
          await client.query(`LISTEN ${PG_EVENT_CHANNEL}`);
          if (stopped) {
            await client.end().catch(() => undefined);
            return;
          }
          listener = client;
        } catch {
          await client.end().catch(() => undefined);
          scheduleReconnect();
        }
      };

      yield* Effect.promise(() => connectListener());
      yield* Effect.addFinalizer(() =>
        Effect.gen(function* () {
          stopped = true;
          yield* Effect.promise(() => closeListener());
          yield* PubSub.shutdown(pubsub);
        }),
      );

      const publish = Effect.fn("OrchestratorEventBus.publishPg")(function* (event: SessionEvent) {
        const serialized = JSON.stringify(event);
        const activeClient = listener;
        if (activeClient) {
          const notified = yield* Effect.tryPromise(() =>
            activeClient.query("SELECT pg_notify($1, $2)", [PG_EVENT_CHANNEL, serialized]),
          ).pipe(
            Effect.as(true),
            Effect.orElseSucceed(() => false),
          );
          if (notified) return;
        }
        yield* PubSub.publish(pubsub, event);
      });

      const subscribeAll = Stream.fromPubSub(pubsub);
      const subscribe = (sessionId: string): Stream.Stream<SessionEvent> =>
        subscribeAll.pipe(Stream.filter((event) => event.sessionId === sessionId));

      return OrchestratorEventBus.of({
        publish,
        subscribe,
      });
    }),
  );
}
