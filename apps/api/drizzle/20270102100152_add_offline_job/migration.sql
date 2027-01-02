CREATE TABLE "offline_job" (
	"id" text PRIMARY KEY,
	"user_id" text NOT NULL,
	"persona_id" text,
	"persona_name" text,
	"mode" text NOT NULL,
	"status" text NOT NULL,
	"stage" text NOT NULL,
	"prompt" text,
	"ref_image_asset_id" text,
	"ref_audio_asset_id" text,
	"source_storage_key" text NOT NULL,
	"source_filename" text NOT NULL,
	"source_mime_type" text NOT NULL,
	"source_byte_size" bigint,
	"output_storage_key" text,
	"output_byte_size" bigint,
	"orientation" text,
	"duration_s" double precision,
	"progress_pct" integer DEFAULT 0 NOT NULL,
	"completed_chunks" integer DEFAULT 0 NOT NULL,
	"total_chunks" integer DEFAULT 0 NOT NULL,
	"error_message" text,
	"worker_id" text,
	"heartbeat_at" timestamp,
	"started_at" timestamp,
	"completed_at" timestamp,
	"created_at" timestamp DEFAULT now() NOT NULL,
	"updated_at" timestamp DEFAULT now() NOT NULL
);
--> statement-breakpoint
CREATE INDEX "offline_job_user_created_idx" ON "offline_job" ("user_id","created_at");--> statement-breakpoint
CREATE INDEX "offline_job_status_created_idx" ON "offline_job" ("status","created_at");--> statement-breakpoint
ALTER TABLE "offline_job" ADD CONSTRAINT "offline_job_user_id_user_id_fkey" FOREIGN KEY ("user_id") REFERENCES "user"("id") ON DELETE CASCADE;--> statement-breakpoint
ALTER TABLE "offline_job" ADD CONSTRAINT "offline_job_persona_id_persona_id_fkey" FOREIGN KEY ("persona_id") REFERENCES "persona"("id") ON DELETE SET NULL;--> statement-breakpoint
ALTER TABLE "offline_job" ADD CONSTRAINT "offline_job_ref_image_asset_id_media_asset_id_fkey" FOREIGN KEY ("ref_image_asset_id") REFERENCES "media_asset"("id") ON DELETE SET NULL;--> statement-breakpoint
ALTER TABLE "offline_job" ADD CONSTRAINT "offline_job_ref_audio_asset_id_media_asset_id_fkey" FOREIGN KEY ("ref_audio_asset_id") REFERENCES "media_asset"("id") ON DELETE SET NULL;