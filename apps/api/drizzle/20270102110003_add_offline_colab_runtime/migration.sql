CREATE TABLE "offline_colab_runtime" (
	"id" text PRIMARY KEY,
	"endpoint" text NOT NULL UNIQUE,
	"notebook_hash" text NOT NULL,
	"proxy_url" text NOT NULL,
	"kernel_id" text,
	"worker_secret" text NOT NULL,
	"accelerator" text DEFAULT 'T4' NOT NULL,
	"status" text NOT NULL,
	"last_error" text,
	"last_activity_at" timestamp NOT NULL,
	"started_at" timestamp DEFAULT now() NOT NULL,
	"stopped_at" timestamp,
	"updated_at" timestamp DEFAULT now() NOT NULL
);
--> statement-breakpoint
CREATE INDEX "offline_colab_runtime_status_idx" ON "offline_colab_runtime" ("status");