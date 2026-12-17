CREATE TABLE "warm_pool_instance" (
	"id" text PRIMARY KEY,
	"provider" text NOT NULL,
	"provider_instance_id" text NOT NULL UNIQUE,
	"provider_machine_id" text,
	"provider_host_id" text,
	"gpu_type" text NOT NULL,
	"image" text NOT NULL,
	"profile_key" text NOT NULL,
	"webhook_secret" text NOT NULL,
	"hourly_rate_usd" double precision,
	"status" text DEFAULT 'standby' NOT NULL,
	"stopped_at" timestamp NOT NULL,
	"expires_at" timestamp NOT NULL,
	"created_at" timestamp DEFAULT now() NOT NULL,
	"updated_at" timestamp DEFAULT now() NOT NULL
);
--> statement-breakpoint
ALTER TABLE "engine_session" ADD COLUMN "auth_audience" text;--> statement-breakpoint
ALTER TABLE "engine_session" ADD COLUMN "profile_key" text;--> statement-breakpoint
CREATE INDEX "warm_pool_instance_claim_idx" ON "warm_pool_instance" ("provider","profile_key","status","expires_at");--> statement-breakpoint
CREATE INDEX "warm_pool_instance_expires_idx" ON "warm_pool_instance" ("status","expires_at");