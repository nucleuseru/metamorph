CREATE TABLE "provider_machine_stats" (
	"provider" text,
	"machine_id" text,
	"image" text,
	"host_id" text,
	"geolocation" text,
	"image_cached" boolean DEFAULT false NOT NULL,
	"avg_image_pull_s" double precision,
	"avg_warmup_s" double precision,
	"success_count" integer DEFAULT 0 NOT NULL,
	"failure_count" integer DEFAULT 0 NOT NULL,
	"consecutive_failures" integer DEFAULT 0 NOT NULL,
	"last_success_at" timestamp,
	"last_failure_at" timestamp,
	"last_failure_reason" text,
	"created_at" timestamp DEFAULT now() NOT NULL,
	"updated_at" timestamp DEFAULT now() NOT NULL,
	CONSTRAINT "provider_machine_stats_pkey" PRIMARY KEY("provider","machine_id","image")
);
--> statement-breakpoint
ALTER TABLE "engine_session" ADD COLUMN "provider_machine_id" text;--> statement-breakpoint
ALTER TABLE "engine_session" ADD COLUMN "provider_host_id" text;--> statement-breakpoint
ALTER TABLE "engine_session" ADD COLUMN "running_at" timestamp;--> statement-breakpoint
CREATE INDEX "provider_machine_stats_cached_idx" ON "provider_machine_stats" ("provider","image","image_cached");--> statement-breakpoint
CREATE INDEX "provider_machine_stats_host_idx" ON "provider_machine_stats" ("provider","host_id");