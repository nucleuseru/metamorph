ALTER TABLE "provider_machine_stats" ADD COLUMN "avg_voice_warmup_s" double precision;--> statement-breakpoint
ALTER TABLE "provider_machine_stats" ADD COLUMN "avg_video_warmup_s" double precision;--> statement-breakpoint
ALTER TABLE "provider_machine_stats" DROP COLUMN "avg_warmup_s";