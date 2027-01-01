# Graph Report - metamorph  (2027-01-01)

## Corpus Check
- 257 files · ~170,666 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 24 file(s) not represented in the graph (top: (none) 12, .hbs 5, .example 2)

## Summary
- 3197 nodes · 7483 edges · 141 communities (100 shown, 41 thin omitted)
- Extraction: 91% EXTRACTED · 9% INFERRED · 0% AMBIGUOUS · INFERRED: 691 edges (avg confidence: 0.9)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `576c52d5`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- EngineSessionManager
- vastai.ts
- orchestrator/orchestrator.ts
- test_av_sync.py
- session.py
- app-stage.ts
- API Assets & Errors
- Web Personas & Token Client
- AuthError
- protocol.py
- studio-view.tsx
- RealtimeSessionClient
- studio-stage.tsx
- services/auth.ts
- Modality
- test_apply_scheduler_shift_and_startup_settle_gate
- webrtc/manager.py
- _FakeTensor
- character-dialog.tsx
- AudioChunkOut
- video/accel.py
- API Package Dependencies
- field.tsx
- video/test_pipeline.py
- Web Package Dependencies
- _patch_graph_runner
- API Geo Macro Regions
- ready
- studio-view.tsx
- session-client.test.ts
- voice/accel.py
- react
- _testing.py
- EngineSettings
- enhancer.py
- .warmup
- session-client.test.ts
- engine-schemas.ts
- _install_fake_xvideo_modules
- seedvc.py
- engine-py/webrtc: gst peer
- tests/video: test pipeline
- InstanceLifecycleManager
- engine-py/server: log forwarder
- engine-py/webrtc: gst peer
- apps/infra: tsconfig
- Root: package
- .handle_offer
- .load_and_warmup
- .resolved_vendor_dir
- .prepare
- importlib
- apps/web: components
- AdaptiveBitrateController
- .github/workflows: engine docker
- tests/video: test upscaler
- test_cuda_guard.py
- _make_fake_torch
- cuda_graph_capture_guard
- scripts
- _PyrLKTemporalStabilizer
- test_gating.py
- tests/webrtc: test gst loopback
- Root: turbo
- VideoFrameOut
- .start
- test_lavasr_enhancer_denoise_reference_and_upscale_handles_istft_tail_drop
- Root: .oxlintrc
- packages/shared-ts
- TrackLatencyTracker
- test_normalize_xlsr_wave_applies_cold_silence_variance_floor
- TemporalVideoPostProcessor
- turbo/generators: config
- Root: tsconfig.base
- docs: api
- test_bt709_egress_packing_roundtrips_skin_and_foliage_colors
- docs: AGENTS
- docs: engine
- ._configure_ice_servers
- .github/workflows: engine docker
- server.ts
- codecs.py
- EngineAVSyncAligner
- packages/shared-ts: tsconfig.build
- apps/infra: README
- apps/web: tsconfig
- Root: docker compose
- Docs Media & Video Architecture
- Docs Web & Tooling Guide
- .github/workflows: engine docker
- apps/api: tsconfig.build
- seedvc.py
- .github/workflows: engine docker
- .github/workflows: engine docker
- Root: .oxfmtrc
- _decode_audio_sync
- packages/shared-ts: tsconfig
- apps/api: tsconfig
- engine-py/tests: test cuda guard
- engine-py/tests: testing
- tests/video: test upscaler
- test_cuda_graph_capture_replays_once_so_first_call_returns_computed_output
- apps/web: tsconfig
- .github/workflows: engine docker
- Root: pnpm workspace
- GstRuntime
- av_sync.py
- test_seedvc_defaults_use_light_vocal_polish_and_skip_reference_denoising
- Docs WebRTC & A/V Sync
- infra/scripts: deploy server
- Docs Engine Lifecycle State
- Docs Type Checkers
- Root: pyproject
- apps/engine-py: pyproject
- _PyTorch291Sim
- webrtc/__init__.py
- _ensure_librosa_importable
- ._make_cuda_ns
- _patch_joyai_compile_and_warmup
- JoyAIVideoPipeline
- mint_jwt
- _op
- test_dual_track_holds_faster_video_to_match_slower_audio
- test_cas_sharpen_boosts_edges_without_ringing_or_clipping
- test_extract_gst_stats_entries_detaches_glib_enums_and_objects
- _ensure_video_models_downloaded
- codecs.py
- test_compile_cache_tar_zst_roundtrip
- test_rw_lock_writer_waits_for_readers_and_blocks_new_readers
- use-is-mobile.ts

## God Nodes (most connected - your core abstractions)
1. `EngineSettings` - 66 edges
2. `RealtimeSessionClient` - 53 edges
3. `GstWebRtcPeerTransport` - 52 edges
4. `StudioView()` - 50 edges
5. `WebRtcSessionController` - 45 edges
6. `EngineSessionManager` - 41 edges
7. `_FakeTensor` - 40 edges
8. `EngineStreamSession` - 39 edges
9. `InstanceLifecycleManager` - 35 edges
10. `VideoFrameOut` - 35 edges

## Surprising Connections (you probably didn't know these)
- `MediaAsset` --references--> `AssetKind`  [EXTRACTED]
  apps/web/src/lib/api-client.ts → packages/shared-ts/src/domain.ts
- `MintedEngineToken` --references--> `Modality`  [EXTRACTED]
  apps/api/src/services/engine-tokens.ts → packages/shared-ts/src/engine-schemas.ts
- `MintSessionTokenInput` --references--> `Modality`  [EXTRACTED]
  apps/api/src/services/engine-tokens.ts → packages/shared-ts/src/engine-schemas.ts
- `@metamorph/web` --implements--> `Expo Dark System`  [INFERRED]
  docs/web.md → DESIGN.md
- `CreateSessionInput` --references--> `ProviderName`  [EXTRACTED]
  apps/web/src/lib/api-client.ts → packages/shared-ts/src/domain.ts

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **AWS CDK API Infrastructure Stacks** — apps_infra_readme_infra, apps_infra_readme_network_stack, apps_infra_readme_storage_stack, apps_infra_readme_database_stack, apps_infra_readme_compute_stack [EXTRACTED 1.00]
- **Polyglot Monorepo Tooling Stack** — docs_monorepo_turborepo, agents_pnpm, agents_uv, docs_tooling_oxfmt, docs_tooling_oxlint, docs_tooling_tsc, docs_tooling_ruff, docs_tooling_ty [EXTRACTED 1.00]
- **Real-Time WebRTC Signaling, Auth & TURN Flow** — docs_api_sessions_endpoints, docs_api_engine_token_service, docs_api_turn_service, docs_monorepo_coturn, docs_engine_jwt_authenticator, docs_engine_webrtc_module [EXTRACTED 1.00]

## Communities (141 total, 41 thin omitted)

### Community 0 - "EngineSessionManager"
Cohesion: 0.13
Nodes (6): AudioStartConfig, BootstrapStatus, ConfigUpdateResponse, SessionConfigPatch, VideoStartConfig, EngineSessionManager

### Community 1 - "vastai.ts"
Cohesion: 0.05
Nodes (55): NoCapacityError, ProviderUnavailableError, CacheUrlResolution, CacheUrlResolver, decodeProviderJson, GpuProvider, makeProviderRegistry(), ManagedProviderInstance (+47 more)

### Community 2 - "orchestrator/orchestrator.ts"
Cohesion: 0.06
Nodes (60): defaultOrchestratorConfig, OrchestratorConfig, OrchestratorConfigShape, ActiveSessionConflictError, InstanceNotFoundError, InstanceStateError, StoreError, WebhookVerificationError (+52 more)

### Community 3 - "test_av_sync.py"
Cohesion: 0.17
Nodes (5): _FakeClock, test_audio_slice_ms_20_override_preserves_20ms_slices(), test_pausing_audio_drops_aligner_out_of_dual_sync(), test_single_track_video_8_frame_chunk_paces_smoothly_without_tail_burst(), test_single_track_video_has_zero_cross_track_hold()

### Community 4 - "session.py"
Cohesion: 0.10
Nodes (5): SessionStatusResponse, ShutdownResponse, get_session_status(), shutdown_instance(), update_session_config()

### Community 5 - "app-stage.ts"
Cohesion: 0.06
Nodes (53): app, env, AppStage, AppStageProps, ComputeStack, ComputeStackProps, config, StageName (+45 more)

### Community 6 - "API Assets & Errors"
Cohesion: 0.08
Nodes (58): AssetListResponse, AssetsGroup, MediaAssetResponse, UploadAssetMultipart, BadGateway, BadRequest, Conflict, Forbidden (+50 more)

### Community 7 - "Web Personas & Token Client"
Cohesion: 0.05
Nodes (75): CreatePersonaInput, PersonaRecord, UpdatePersonaInput, MintedIceServers, CharacterDialogProps, StudioControlsProps, queryKeys, useActiveSession() (+67 more)

### Community 9 - "protocol.py"
Cohesion: 0.04
Nodes (19): FrameFlags, SyncTelemetry, _default_voice_pipeline(), EngineStreamSession, ModalityForbiddenError, zero_sync_telemetry(), VideoPipeline, AudioChunkIn (+11 more)

### Community 10 - "studio-view.tsx"
Cohesion: 0.08
Nodes (26): handleSubmit(), handleUploadAudio(), handleUploadPhoto(), StudioView(), createCaptureRecord(), handleApplyPrompt(), handleCaptureOutputSnapshot(), handlePickStyleSuggestion() (+18 more)

### Community 11 - "RealtimeSessionClient"
Cohesion: 0.10
Nodes (3): clearMotionDegradationHint(), preferLowLatencyOpusInSdp(), RealtimeSessionClient

### Community 12 - "studio-stage.tsx"
Cohesion: 0.20
Nodes (22): MediaDeviceSplitButton(), StudioStage(), StudioViewLayout, formatTimer(), getSessionReadyMessage(), getStageStatusBadge(), isSessionProvisioningOrWarming(), StageStatusBadge (+14 more)

### Community 13 - "services/auth.ts"
Cohesion: 0.17
Nodes (13): auth, AuthConfig, AuthInstance, AuthSession, createAuth(), createDrizzleDatabase(), isCrossSiteHttps(), schema (+5 more)

### Community 14 - "Modality"
Cohesion: 0.06
Nodes (43): engineSession, engineSigningKey, mediaAsset, persona, providerMachineStats, warmPoolInstance, account, jwks (+35 more)

### Community 15 - "test_apply_scheduler_shift_and_startup_settle_gate"
Cohesion: 0.22
Nodes (3): _apply_scheduler_shift(), _wrapped_warmup_full(), test_apply_scheduler_shift_and_startup_settle_gate()

### Community 16 - "webrtc/manager.py"
Cohesion: 0.04
Nodes (17): configure_engine_logging(), JWTAuthenticator, LifecycleState, _Yuv420Frame, _configure_and_seed_compile_cache(), _configure_compile_cache_env(), _pack_and_upload_compile_cache(), _as_finite_float() (+9 more)

### Community 18 - "character-dialog.tsx"
Cohesion: 0.08
Nodes (43): class-variance-authority@^0.7.1, Home(), HomeAuthView(), ALLOWED_AUDIO_TYPES, ALLOWED_IMAGE_TYPES, CharacterDialog(), CharactersView(), handleToggleVoicePreview() (+35 more)

### Community 19 - "AudioChunkOut"
Cohesion: 0.24
Nodes (5): AudioChunkOut, test_seedvc_push_audio_feeds_vad_incrementally_and_resets_on_pts_jump(), _fake_process(), test_seedvc_push_audio_resyncs_pts_across_dropped_chunks(), _fake_process()

### Community 20 - "video/accel.py"
Cohesion: 0.05
Nodes (33): _block_uses_gelu_tanh(), _embed_time_only(), _find_mlp_up_down_and_act(), install_joyai_runtime_hooks(), load_prequantized_fp8_dit(), _load_pth_dit_low_ram(), _patch_dit_hot_loops(), _fast_block_forward() (+25 more)

### Community 21 - "API Package Dependencies"
Cohesion: 0.06
Nodes (43): dependencies, @aws-sdk/client-s3@^3.1175.0, @aws-sdk/s3-request-presigner@^3.1175.0, better-auth@^1.7.27, drizzle-orm@1.0.0-rc.6, effect@^4.1.5, @effect/platform-node@^4.1.5, @effect/sql-pg@^4.1.5 (+35 more)

### Community 22 - "field.tsx"
Cohesion: 0.07
Nodes (16): LifecycleConflictError, WebRtcAnswerResponse, WebRtcAudioConfig, WebRtcIceCandidateRequest, WebRtcIceRestartRequest, WebRtcIceRestartResponse, WebRtcOfferRequest, WebRtcOkResponse (+8 more)

### Community 24 - "Web Package Dependencies"
Cohesion: 0.06
Nodes (41): dependencies, @base-ui/react@^1.9.0, better-auth@^1.7.27, cn@^0.5.2, effect@^4.1.5, @metamorph/shared@workspace:*, @phosphor-icons/react@^2.1.10, react@19.3.0 (+33 more)

### Community 25 - "_patch_graph_runner"
Cohesion: 0.36
Nodes (6): _capture_hoisted_txt(), run_commit(), run_denoise(), run_denoise_phase(), run_store(), run_store_commit_phase()

### Community 26 - "API Geo Macro Regions"
Cohesion: 0.10
Nodes (26): AF_COUNTRIES, APAC_COUNTRIES, countryToMacroRegion(), EU_COUNTRIES, expandPreferredRegions(), extractClientCountry(), GEO_COUNTRY_HEADERS, INVALID_COUNTRY_CODES (+18 more)

### Community 27 - "ready"
Cohesion: 0.13
Nodes (5): HealthResponse, ReadyResponse, health(), ready(), _graph_runner_for_chunk()

### Community 28 - "studio-view.tsx"
Cohesion: 0.11
Nodes (34): nextConfig, next@16.4.6, MobileStudioView(), handleShareOrSaveCapture(), MobileStudioViewProps, NativeModalSheet(), STUDIO_MODE_DESCRIPTIONS, StudioConfigState (+26 more)

### Community 31 - "voice/accel.py"
Cohesion: 0.05
Nodes (32): cuda_graph_capture_guard(), cuda_rng_guard(), no_inference_mode(), _patch_graph_runner(), _detach_pub_alias(), _seed_from_cache(), _seed_prev1_only(), _patch_vae_rng_guard() (+24 more)

### Community 32 - "react"
Cohesion: 0.11
Nodes (19): CharactersPage(), AppLayout(), StudioPage(), inter, jetbrainsMono, metadata, RootLayout(), viewport (+11 more)

### Community 33 - "_testing.py"
Cohesion: 0.05
Nodes (30): get_settings(), create_app(), _decode_wav_bytes_stdlib(), jwks_signer(), _create_dual_app(), test_dual_engine_rejects_unauthorized_modality_in_token(), test_dual_modality_health_ready_status(), test_dual_modality_webrtc_streaming_and_hotswap() (+22 more)

### Community 34 - "EngineSettings"
Cohesion: 0.04
Nodes (7): EngineSettings, _default_video_pipeline(), JoyAIVideoPipeline, PeerCallbacks, WebRtcPeerTransport, _default_transport_factory(), FakeWebRtcPeerTransport

### Community 35 - "enhancer.py"
Cohesion: 0.08
Nodes (9): _configure_lr_refiner(), ensure_lavasr_importable(), _has_baked_lavasr_weights(), _invoke_enhance(), LavaSREnhancer, _bwe_eager(), _make_shim_module(), _offline_local_snapshot() (+1 more)

### Community 36 - ".warmup"
Cohesion: 0.11
Nodes (16): _cast_state_to_float32(), _file_size_or_none(), _from_pretrained_offline(), _has_local_hf_weights(), _load_seedvc_checkpoint(), _load_seedvc_state_dict(), _load_xlsr_model(), _normalize_xlsr_wave() (+8 more)

### Community 37 - "session-client.test.ts"
Cohesion: 0.07
Nodes (4): FakeDataChannel, FakePeerConnection, FakeSender, FakeTrack

### Community 38 - "engine-schemas.ts"
Cohesion: 0.05
Nodes (54): decodeConfigUpdate, decodeJsonResponse(), decodeReady, decodeShutdown, decodeStatus, decodeWebRtcAnswer, decodeWebRtcIceRestart, decodeWebRtcOk (+46 more)

### Community 39 - "_install_fake_xvideo_modules"
Cohesion: 0.29
Nodes (3): _install_fake_xvideo_modules(), __call__(), sample()

### Community 40 - "seedvc.py"
Cohesion: 0.09
Nodes (7): compute_needed_hift_mel_frames(), LightVocalPolish, resample_audio_hq(), SeedVCVoicePipeline, SeedVCVoiceSession, test_light_vocal_polish_chunk_continuity_hpf_transparency_and_limiter(), _make_pipe()

### Community 41 - "engine-py/webrtc: gst peer"
Cohesion: 0.10
Nodes (12): IceServerConfig, apply_opus_ptime_to_sdp(), apply_video_bitrate_to_sdp(), embed_ice_candidates_in_sdp(), _on_answer_created(), _on_local_set(), _on_remote_set(), _on_answer_created() (+4 more)

### Community 42 - "tests/video: test pipeline"
Cohesion: 0.08
Nodes (3): test_video_accel_frame0_streaming_and_partial_aware_inflight_accounting(), _denoise_chunk_graph(), request_stop()

### Community 44 - "engine-py/server: log forwarder"
Cohesion: 0.12
Nodes (5): run(), EngineLogForwarder, sign_log_batch(), test_log_forwarder_signs_and_ships_raw_lines_without_stripping(), _handler()

### Community 45 - "engine-py/webrtc: gst peer"
Cohesion: 0.13
Nodes (3): extract_i420_from_sample(), GstWebRtcPeerTransport, _update()

### Community 46 - "apps/infra: tsconfig"
Cohesion: 0.08
Nodes (25): compilerOptions, alwaysStrict, declaration, experimentalDecorators, inlineSourceMap, inlineSources, isolatedModules, lib (+17 more)

### Community 47 - "Root: package"
Cohesion: 0.11
Nodes (24): description, devDependencies, @effect/language-service@^0.87.5, @effect/tsgo@0.73.4, oxfmt@^0.79.0, oxlint@1.94.0, oxlint-tsgolint@7.0.2008, turbo@^2.11.13 (+16 more)

### Community 48 - ".handle_offer"
Cohesion: 0.11
Nodes (9): JWTClaims, _ActivePeer, _on_control_message(), _on_control_open(), _on_disconnected(), _supersede(), _poll_stats(), _watchdog() (+1 more)

### Community 51 - ".prepare"
Cohesion: 0.21
Nodes (6): _dir_has_files(), _ensure_video_models_downloaded(), _read_compile_mode_marker(), _resolve_video_compile_mode(), _configure_gpu_joyomni_env(), _PreparedVideoAssets

### Community 52 - "importlib"
Cohesion: 0.10
Nodes (10): _convert_state_dict(), main(), optimize_dit_checkpoint(), prepare_voice_models(), prune_xlsr(), main(), quantize_dit_state_dict(), _strip_known_prefixes() (+2 more)

### Community 53 - "apps/web: components"
Cohesion: 0.09
Nodes (21): aliases, components, hooks, lib, ui, utils, iconLibrary, menuAccent (+13 more)

### Community 55 - "AdaptiveBitrateController"
Cohesion: 0.16
Nodes (4): AbrDecision, AdaptiveBitrateController, compute_opus_fec_loss_pct(), test_adaptive_bitrate_aimd_drops_fast_and_recovers_gradually()

### Community 56 - ".github/workflows: engine docker"
Cohesion: 0.10
Nodes (21): with, build-args, cache-dependency-glob, cache-from, cache-to, context, enable-cache, fetch-depth (+13 more)

### Community 58 - "test_cuda_guard.py"
Cohesion: 0.19
Nodes (4): _make_voice_caches(), test_pytorch_291_concurrent_capture_and_rng_across_modalities(), _capture_voice(), test_pytorch_291_voice_then_video_capture_and_vae_sample()

### Community 59 - "_make_fake_torch"
Cohesion: 0.11
Nodes (14): _bilinear_resize_np(), _conv2d_np(), _grid_sample_np(), _make_fake_torch(), _avg_pool2d(), _conv2d(), _grid_sample(), _interpolate() (+6 more)

### Community 61 - "cuda_graph_capture_guard"
Cohesion: 0.20
Nodes (3): _CudaGraphCaptureRWLock, test_rw_lock_allows_concurrent_readers(), test_rw_lock_reader_reentrancy_does_not_deadlock_with_waiting_writer()

### Community 62 - "scripts"
Cohesion: 0.11
Nodes (19): scripts, build, dev, fallow, fallow:audit, format, format:check, format:py (+11 more)

### Community 64 - "test_gating.py"
Cohesion: 0.08
Nodes (8): SileroStreamingVad, _chunk_for_frames(), test_silero_vad_fifo_slices_exact_512_sample_frames(), test_silero_vad_hysteresis_and_hangover_prevent_chatter(), test_silero_vad_incremental_feed_and_evaluate_matches_batch_is_speech_16k(), test_silero_vad_lookahead_window_keeps_speech_active_across_emission(), test_silero_vad_reset_clears_buffers_and_calls_reset_fn(), test_silero_vad_zero_threshold_bypasses_scorer()

### Community 65 - "tests/webrtc: test gst loopback"
Cohesion: 0.12
Nodes (3): test_gst_webrtc_end_to_end_h264_opus_datachannel_loopback(), _on_offer_pad(), _record_rtp_ssrc()

### Community 66 - "Root: turbo"
Cohesion: 0.12
Nodes (16): dependsOn, outputs, cache, persistent, futureFlags, experimentalPythonWorkspaces, dependsOn, $schema (+8 more)

### Community 67 - "VideoFrameOut"
Cohesion: 0.07
Nodes (11): _CpuI420Chunk, VideoFrameIn, VideoFrameOut, VideoGateEvent, VideoSession, VideoSessionConfig, JoyAIVideoSession, SimulatedVideoPipeline (+3 more)

### Community 70 - "Root: .oxlintrc"
Cohesion: 0.12
Nodes (15): categories, correctness, suspicious, env, builtin, ignorePatterns, rootDir, overrides (+7 more)

### Community 71 - "packages/shared-ts"
Cohesion: 0.14
Nodes (15): dependencies, effect@^4.1.5, devDependencies, @types/node@^26.6.6, exports, effect, @types/node, name (+7 more)

### Community 72 - "TrackLatencyTracker"
Cohesion: 0.19
Nodes (3): Track, TrackLatencyTracker, test_chunk_start_video_egress_eliminates_phantom_jitter_and_origin_drift()

### Community 75 - "turbo/generators: config"
Cohesion: 0.30
Nodes (13): assertValid(), findExistingTsPackageByName(), generator(), getRepoRoot(), getTsPackageShortName(), normalizePyBaseName(), normalizeTsInput(), runWorkspaceSync() (+5 more)

### Community 76 - "Root: tsconfig.base"
Cohesion: 0.15
Nodes (13): compilerOptions, esModuleInterop, forceConsistentCasingInFileNames, isolatedModules, module, moduleResolution, noUncheckedIndexedAccess, plugins (+5 more)

### Community 77 - "docs: api"
Cohesion: 0.20
Nodes (12): apps/api AGENTS.md, Better Auth, Drizzle ORM, Effect v4, EngineTokenService, @metamorph/api, GPU Engine Orchestrator, Real-Time Sessions & WebRTC API (/sessions) (+4 more)

### Community 80 - "docs: AGENTS"
Cohesion: 0.20
Nodes (8): metamorph, pnpm, uv, Expo Dark System, Inter, JetBrains Mono, Turborepo Package Generators, Turborepo

### Community 81 - "docs: engine"
Cohesion: 0.22
Nodes (11): apps/engine-py AGENTS.md, engine-docker.yml CI/CD, EngineSettings, LavaSR v2, metamorph-engine, Mock Engine Backend (ENGINE_BACKEND=mock), Silero VAD, Video Pipeline (video/) (+3 more)

### Community 83 - ".github/workflows: engine docker"
Cohesion: 0.18
Nodes (10): concurrency, cancel-in-progress, group, jobs, test, name, permissions, contents (+2 more)

### Community 84 - "server.ts"
Cohesion: 0.05
Nodes (61): PayloadTooLarge, Api, EngineClient, EngineOrchestrator, ReconcilerLayer, AssetRepository, CreateMediaAssetInput, MediaAssetRecord (+53 more)

### Community 85 - "codecs.py"
Cohesion: 0.14
Nodes (6): create_h264_decoder(), create_video_encoder(), set_enum_property_any(), set_if_property(), update_encoder_bitrate(), test_apply_video_bitrate_to_sdp_and_nvenc_settings()

### Community 87 - "packages/shared-ts: tsconfig.build"
Cohesion: 0.20
Nodes (9): compilerOptions, declaration, declarationMap, noEmit, outDir, rootDir, types, extends (+1 more)

### Community 88 - "apps/infra: README"
Cohesion: 0.22
Nodes (9): apps/infra AGENTS.md, ComputeStack, DatabaseStack, @metamorph/infra, NetworkStack, Pipeline-Development, Pipeline-Production, AWS Secrets Manager (+1 more)

### Community 89 - "apps/web: tsconfig"
Cohesion: 0.22
Nodes (9): compilerOptions, allowImportingTsExtensions, allowJs, incremental, jsx, lib, noEmit, paths (+1 more)

### Community 90 - "Root: docker compose"
Cohesion: 0.22
Nodes (8): command, container_name, image, ports, restart, volumes, services, coturn

### Community 91 - "Docs Media & Video Architecture"
Cohesion: 0.22
Nodes (8): Reference Assets API (/assets), FFmpeg, ObjectStorage (S3), Personas API (/personas), 24 FPS GPU Matrix, JoyAIVideoPipeline, SageAttention 2.2.0, SPAN 2x Upscaler

### Community 93 - "Docs Web & Tooling Guide"
Cohesion: 0.29
Nodes (8): apps/web AGENTS.md, Next.js Web README, oxfmt, oxlint, ruff, @metamorph/web, Next.js 16.4.6, Tailwind CSS 4.3.3

### Community 94 - ".github/workflows: engine docker"
Cohesion: 0.32
Nodes (8): steps, UV_PYTHON_PREFERENCE, env, id, name, run, uses, steps

### Community 95 - "apps/api: tsconfig.build"
Cohesion: 0.29
Nodes (6): compilerOptions, noEmit, outDir, rootDir, extends, include

### Community 96 - "seedvc.py"
Cohesion: 0.06
Nodes (14): prepare_reference_audio(), _rbj_bandpass_zero_peak_sos(), _rbj_highpass_sos(), _rbj_peaking_sos(), resample_audio_linear(), soft_limit_audio(), _sosfilt_stateful(), StudioVocalChain (+6 more)

### Community 98 - ".github/workflows: engine docker"
Cohesion: 0.29
Nodes (7): env, if, name, needs, runs-on, IMAGE_REPO, build-and-deploy

### Community 99 - ".github/workflows: engine docker"
Cohesion: 0.29
Nodes (7): on, pull_request, push, paths, branches, paths, tags

### Community 100 - "Root: .oxfmtrc"
Cohesion: 0.29
Nodes (6): ignorePatterns, overrides, $schema, sortImports, sortTailwindcss, functions

### Community 101 - "_decode_audio_sync"
Cohesion: 0.11
Nodes (9): AssetError, AssetLoader, _decode_audio_sync(), _decode_image_sync(), test_base_asset_loader_blocks_ssrf_redirects_and_bad_content_length(), test_base_asset_loader_caps_streaming_body_without_content_length(), test_base_asset_loader_enforces_allowlist_and_limits(), test_base_asset_loader_fetches_and_decodes_base64() (+1 more)

### Community 102 - "packages/shared-ts: tsconfig"
Cohesion: 0.29
Nodes (6): compilerOptions, noEmit, rewriteRelativeImportExtensions, types, extends, include

### Community 103 - "apps/api: tsconfig"
Cohesion: 0.33
Nodes (5): compilerOptions, noEmit, rewriteRelativeImportExtensions, extends, include

### Community 104 - "engine-py/tests: test cuda guard"
Cohesion: 0.47
Nodes (4): test_no_inference_mode_enters_inference_false_before_no_grad(), _get(), _inference_mode(), _no_grad()

### Community 106 - "tests/video: test upscaler"
Cohesion: 0.22
Nodes (3): _FakeDevice, __init__(), test_pyrlk_stabilizer_seam_vs_inner_occlusion_taa_and_split_chunk_parity()

### Community 108 - "apps/web: tsconfig"
Cohesion: 0.33
Nodes (4): exclude, extends, include, $schema

### Community 109 - ".github/workflows: engine docker"
Cohesion: 0.33
Nodes (6): max_jobs, default, description, type, workflow_dispatch, inputs

### Community 110 - "Root: pnpm workspace"
Cohesion: 0.33
Nodes (5): allowBuilds, esbuild, @parcel/watcher, @swc/core, packages

### Community 111 - "GstRuntime"
Cohesion: 0.11
Nodes (7): lifespan(), _boot_sequence(), _run_async_boot(), _probe_gst_element(), probe_nvdec_h264(), probe_nvenc_h264(), GstRuntime

### Community 114 - "Docs WebRTC & A/V Sync"
Cohesion: 0.50
Nodes (4): EngineAVSyncAligner, WebRTC DataChannel Control Protocol, GStreamer WebRTC & A/V Sync (webrtc/), @metamorph/shared

### Community 133 - "webrtc/__init__.py"
Cohesion: 0.32
Nodes (3): assert_gstreamer_available(), is_gstreamer_available(), test_assert_gstreamer_available_reports_missing_elements_and_version()

### Community 134 - "_ensure_librosa_importable"
Cohesion: 0.06
Nodes (9): _ensure_dac_importable(), _ensure_librosa_importable(), _make_shim_module(), _slaney_mel_filterbank(), test_lavasr_enhancer_direct_48k_bwe_configures_fast_lr_merge_and_handles_tail_drop(), infer(), test_seedvc_librosa_mel_shim_overrides_installed_librosa(), test_seedvc_librosa_mel_shim_produces_slaney_filterbank() (+1 more)

### Community 136 - "._make_cuda_ns"
Cohesion: 0.20
Nodes (4): __init__(), __init__(), __init__(), device()

### Community 137 - "_patch_joyai_compile_and_warmup"
Cohesion: 0.25
Nodes (6): _patch_joyai_compile_and_warmup(), _convert_conv3d_channels_last(), _maybe_setup_decode(), _maybe_setup_encode(), _maybe_setup_encode_dynamic(), _save_orig_encode()

### Community 139 - "mint_jwt"
Cohesion: 0.08
Nodes (24): build_engine_test_settings(), create_mock_engine_app(), _better_auth_token(), _jwks_app(), test_datachannel_auth_refresh_extends_expiry_past_initial_ttl(), test_http_auth_binds_first_user_when_user_id_unset(), test_http_auth_enforces_eddsa_claims_and_modalities(), test_http_auth_via_jwks() (+16 more)

### Community 142 - "_op"
Cohesion: 0.18
Nodes (11): __add__(), __mul__(), __radd__(), __rmul__(), __sub__(), __add__(), __mul__(), _op() (+3 more)

### Community 144 - "test_cas_sharpen_boosts_edges_without_ringing_or_clipping"
Cohesion: 0.22
Nodes (4): _cas_sharpen(), compute_aspect_crop_box(), test_compute_aspect_crop_box(), test_cas_sharpen_boosts_edges_without_ringing_or_clipping()

### Community 148 - "_ensure_video_models_downloaded"
Cohesion: 0.40
Nodes (3): _dl_joy(), _dl_mimo(), _snapshot_download_compat()

### Community 149 - "codecs.py"
Cohesion: 0.12
Nodes (8): format_stun_uri(), format_turn_uri(), make_i420_gst_buffer(), OfferMediaInfo, parse_offer_sdp_codecs(), test_parse_offer_sdp_codecs_handles_bundle_only_port_zero(), test_parse_offer_sdp_codecs_prefers_h264_high_then_main_then_constrained_baseline(), test_turn_and_stun_uri_percent_encoding()

### Community 157 - "test_rw_lock_writer_waits_for_readers_and_blocks_new_readers"
Cohesion: 0.70
Nodes (5): test_rw_lock_writer_waits_for_readers_and_blocks_new_readers(), _reader1(), _reader2(), _record(), _writer()

### Community 158 - "use-is-mobile.ts"
Cohesion: 0.70
Nodes (4): getServerSnapshot(), getSnapshot(), subscribe(), useIsMobileStudio()

## Knowledge Gaps
- **36 isolated node(s):** `metamorph`, `metamorph-engine`, `RFC-8489`, `EngineAVSyncAligner`, `Engine Lifecycle Webhook Endpoint` (+31 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1318 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **41 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `EngineSettings` connect `EngineSettings` to `EngineSessionManager`, `AuthError`, `protocol.py`, `webrtc/manager.py`, `field.tsx`, `_testing.py`, `seedvc.py`, `InstanceLifecycleManager`, `engine-py/webrtc: gst peer`, `.resolved_vendor_dir`, `tests/webrtc: test gst loopback`, `VideoFrameOut`, `._configure_ice_servers`, `seedvc.py`, `_decode_audio_sync`, `test_seedvc_defaults_use_light_vocal_polish_and_skip_reference_denoising`, `mint_jwt`?**
  _High betweenness centrality (0.033) - this node is a cross-community bridge._
- **Are the 32 inferred relationships involving `EngineSettings` (e.g. with `create_app()` and `JWTAuthenticator`) actually correct?**
  _`EngineSettings` has 32 INFERRED edges - model-reasoned connections that need verification._
- **What connects `metamorph`, `metamorph-engine`, `RFC-8489` to the rest of the system?**
  _36 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `EngineSessionManager` be split into smaller, more focused modules?**
  _Cohesion score 0.12807881773399016 - nodes in this community are weakly interconnected._
- **Why does `@turbo/gen` connect `Root: package` to `turbo/generators: config`?**
  _High betweenness centrality (0.012) - this node is a cross-community bridge._
- **Are the 11 inferred relationships involving `GstWebRtcPeerTransport` (e.g. with `EngineSettings` and `FrameFlags`) actually correct?**
  _`GstWebRtcPeerTransport` has 11 INFERRED edges - model-reasoned connections that need verification._
- **Should `vastai.ts` be split into smaller, more focused modules?**
  _Cohesion score 0.05341614906832298 - nodes in this community are weakly interconnected._