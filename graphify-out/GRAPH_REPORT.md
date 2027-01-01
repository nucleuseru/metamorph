# Graph Report - metamorph  (2027-01-01)

## Corpus Check
- 255 files · ~165,758 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 24 file(s) not represented in the graph (top: (none) 12, .hbs 5, .example 2)

## Summary
- 3108 nodes · 7327 edges · 148 communities (111 shown, 37 thin omitted)
- Extraction: 90% EXTRACTED · 10% INFERRED · 0% AMBIGUOUS · INFERRED: 704 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `ed849908`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- ref_effect
- API Assets & Errors
- server.ts
- test_av_sync.py
- app-stage.ts
- RealtimeSessionClient
- VideoSessionConfig
- protocol.py
- video/base.py
- Modality
- voice/accel.py
- vastai.ts
- engine-client.ts
- _patch_joyai_compile_and_warmup
- studio-view.tsx
- post_webrtc_offer
- Web Package Dependencies
- API Package Dependencies
- test_gating.py
- FakePeerConnection
- character-dialog.tsx
- AssetLoader
- .handle_offer
- seedvc.py
- EngineSettings
- _testing.py
- enhancer.py
- webrtc/manager.py
- mint_jwt
- Web Personas & Token Client
- engine-schemas.ts
- API Geo Macro Regions
- seedvc.py
- codecs.py
- studio-stage.tsx
- engine-py/server: log forwarder
- InstanceLifecycleManager
- EngineSettings
- engine-py/webrtc: gst peer
- LifecycleState
- engine-tokens.ts
- apps/infra: tsconfig
- _testing.py
- EngineSettings
- tests/video: test pipeline
- react
- Root: package
- assets.py
- EngineSessionManager
- studio-view.tsx
- SeedVCVoicePipeline
- video/accel.py
- dsp.py
- importlib
- webrtc/__init__.py
- FakeMediaStream
- test_gst_loopback.py
- apps/web: components
- session/manager.py
- engine-py/webrtc: gst peer
- .github/workflows: engine docker
- character-dialog.tsx
- AuthError
- webrtc/manager.py
- .prepare
- scripts
- server.ts
- GstRuntime
- video/accel.py
- telemetry.ts
- test_gst_webrtc_end_to_end_h264_opus_datachannel_loopback
- main.py
- VideoFrameOut
- Root: turbo
- _patch_graph_runner
- AdaptiveBitrateController
- test_lavasr_enhancer_denoise_reference_and_upscale_handles_istft_tail_drop
- _ensure_librosa_importable
- Root: .oxlintrc
- packages/shared-ts
- domain.ts
- _install_fake_xvideo_modules
- test_seedvc_defaults_use_light_vocal_polish_and_skip_reference_denoising
- test_bt709_egress_packing_roundtrips_skin_and_foliage_colors
- test_signaling_and_control.py
- turbo/generators: config
- VideoPipeline
- Root: tsconfig.base
- SimulatedVideoPipeline
- _PyTorch291Sim
- storage.ts
- docs: AGENTS
- JoyAIVideoSession
- AudioChunkOut
- MonkeyPatch
- .github/workflows: engine docker
- docs: engine
- test_cuda_graph_capture_replays_once_so_first_call_returns_computed_output
- packages/shared-ts: tsconfig.build
- docs: api
- engine-py/tests: test cuda guard
- .from_pretrained
- _create_dual_app
- test_normalize_xlsr_wave_applies_cold_silence_variance_floor
- apps/infra: README
- Docs Web & Tooling Guide
- apps/web: tsconfig
- Root: docker compose
- FakeDataChannel
- jwks_signer
- .github/workflows: engine docker
- apps/api: tsconfig.build
- codecs.py
- .github/workflows: engine docker
- .github/workflows: engine docker
- Root: .oxfmtrc
- packages/shared-ts: tsconfig
- apps/api: tsconfig
- FakeSender
- ._make_cuda_ns
- engine-py/tests: testing
- apps/web: tsconfig
- Docs Media & Video Architecture
- docs: api
- .github/workflows: engine docker
- Root: pnpm workspace
- _frames_to_tensor
- ensure_lavasr_importable
- makeTestAuthShape
- Docs WebRTC & A/V Sync
- Docs Media & Video Architecture
- docs: engine
- infra/scripts: deploy server
- engine-docker.yml CI/CD Workflow / Unified CUDA 12.8 Docker Image (apps/engine-py/Dockerfile)
- Docs Type Checkers
- Docs Engine Lifecycle State
- Root: pyproject
- apps/engine-py: pyproject

## God Nodes (most connected - your core abstractions)
1. `EngineSettings` - 66 edges
2. `RealtimeSessionClient` - 57 edges
3. `GstWebRtcPeerTransport` - 52 edges
4. `StudioView()` - 50 edges
5. `WebRtcSessionController` - 45 edges
6. `_FakeTensor` - 44 edges
7. `EngineSessionManager` - 41 edges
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
- `_graph_runner_for_chunk()` --indirect_call--> `ready()`  [INFERRED]
  apps/engine-py/src/metamorph_engine/video/accel.py → apps/engine-py/src/metamorph_engine/server/routes/system.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **AWS CDK API Infrastructure Stacks** — apps_infra_readme_infra, apps_infra_readme_network_stack, apps_infra_readme_storage_stack, apps_infra_readme_database_stack, apps_infra_readme_compute_stack [EXTRACTED 1.00]
- **EdDSA JWKS Authentication Contract** — docs_engine_token_service, docs_engine_jwt_jwks_contract, docs_engine_jwt_authenticator, docs_engine_http_routes, docs_engine_webrtc_signaling [EXTRACTED 1.00]
- **Unified WebRTC A/V Media & Sync Flow** — docs_engine_voice_module, docs_engine_video_module, docs_engine_av_sync_aligner, docs_engine_webrtc_module, docs_engine_webrtc_signaling [EXTRACTED 1.00]
- **Polyglot Monorepo Tooling Stack** — docs_monorepo_turborepo, agents_pnpm, agents_uv, docs_tooling_oxfmt, docs_tooling_oxlint, docs_tooling_tsc, docs_tooling_ruff, docs_tooling_ty [EXTRACTED 1.00]
- **Real-Time WebRTC Signaling, Auth & TURN Flow** — docs_api_sessions_endpoints, docs_api_engine_token_service, docs_api_turn_service, docs_monorepo_coturn, docs_engine_jwt_authenticator, docs_engine_webrtc_module [EXTRACTED 1.00]

## Communities (148 total, 37 thin omitted)

### Community 0 - "ref_effect"
Cohesion: 0.06
Nodes (42): defaultOrchestratorConfig, OrchestratorConfig, OrchestratorConfigShape, EngineClient, InstanceStateError, WebhookVerificationError, OrchestratorEventBus, OrchestratorEventBusShape (+34 more)

### Community 1 - "API Assets & Errors"
Cohesion: 0.07
Nodes (68): AssetListResponse, AssetsGroup, MediaAssetResponse, UploadAssetMultipart, BadGateway, BadRequest, Conflict, Forbidden (+60 more)

### Community 2 - "server.ts"
Cohesion: 0.10
Nodes (20): AuthInstance, AuthSession, createDrizzleDatabase(), ReconcilerLayer, AccountHandlers, BetterAuthRoutes, SystemHandlers, UsageHandlers (+12 more)

### Community 3 - "test_av_sync.py"
Cohesion: 0.08
Nodes (14): Track, TrackLatencyTracker, EngineAVSyncAligner, _HeldAudio, _HeldVideo, make_i420_frame(), _FakeClock, test_audio_slice_ms_20_override_preserves_20ms_slices() (+6 more)

### Community 4 - "app-stage.ts"
Cohesion: 0.06
Nodes (53): app, env, AppStage, AppStageProps, ComputeStack, ComputeStackProps, config, StageName (+45 more)

### Community 5 - "RealtimeSessionClient"
Cohesion: 0.10
Nodes (3): clearMotionDegradationHint(), preferLowLatencyOpusInSdp(), RealtimeSessionClient

### Community 6 - "VideoSessionConfig"
Cohesion: 0.24
Nodes (4): _default_video_pipeline(), VideoSessionConfig, _as_rgb_pil(), JoyAIVideoPipeline

### Community 7 - "protocol.py"
Cohesion: 0.10
Nodes (10): FrameFlags, AudioChunkIn, AudioSessionConfig, VoiceSession, SimulatedVoicePipeline, SimulatedVoiceSession, _sine(), test_simulated_voice_backend_auto_wires_and_reports_mock_health() (+2 more)

### Community 8 - "video/base.py"
Cohesion: 0.15
Nodes (4): VideoFrameIn, VideoGateEvent, VideoSession, test_simulated_video_backend_auto_wires_and_reports_mock_health()

### Community 9 - "Modality"
Cohesion: 0.06
Nodes (56): auth, AuthConfig, createAuth(), isCrossSiteHttps(), engineSession, engineSigningKey, mediaAsset, persona (+48 more)

### Community 10 - "voice/accel.py"
Cohesion: 0.08
Nodes (16): cuda_rng_guard(), no_inference_mode(), _patch_vae_rng_guard(), _guarded_sample(), _run_step_graph(), _is_real_hift_generator(), _is_real_seedvc_model(), patch_hift_generator() (+8 more)

### Community 11 - "vastai.ts"
Cohesion: 0.07
Nodes (53): InstanceNotFoundError, NoCapacityError, ProviderUnavailableError, EngineOrchestratorShape, CacheUrlResolution, CacheUrlResolver, decodeProviderJson, GpuProvider (+45 more)

### Community 12 - "engine-client.ts"
Cohesion: 0.14
Nodes (20): decodeConfigUpdate, decodeJsonResponse(), decodeReady, decodeShutdown, decodeStatus, decodeWebRtcAnswer, decodeWebRtcIceRestart, decodeWebRtcOk (+12 more)

### Community 13 - "_patch_joyai_compile_and_warmup"
Cohesion: 0.11
Nodes (10): _apply_scheduler_shift(), _JoyAIModules, _patch_joyai_compile_and_warmup(), _convert_conv3d_channels_last(), _maybe_setup_decode(), _maybe_setup_encode(), _maybe_setup_encode_dynamic(), _save_orig_encode() (+2 more)

### Community 14 - "studio-view.tsx"
Cohesion: 0.12
Nodes (33): MobileStudioView(), handleShareOrSaveCapture(), MobileStudioViewProps, NativeModalSheet(), STUDIO_MODE_DESCRIPTIONS, StudioConfigState, StudioControls(), StudioStageProps (+25 more)

### Community 15 - "post_webrtc_offer"
Cohesion: 0.13
Nodes (6): delete_webrtc_session(), post_webrtc_ice(), post_webrtc_ice_restart(), post_webrtc_offer(), WebRtcNotReadyError, WebRtcPeerNotFoundError

### Community 16 - "Web Package Dependencies"
Cohesion: 0.05
Nodes (47): nextConfig, dependencies, @base-ui/react@^1.9.0, better-auth@^1.7.27, class-variance-authority@^0.7.1, cn@^0.5.2, effect@^4.1.5, @metamorph/shared@workspace:* (+39 more)

### Community 17 - "API Package Dependencies"
Cohesion: 0.06
Nodes (43): dependencies, @aws-sdk/client-s3@^3.1175.0, @aws-sdk/s3-request-presigner@^3.1175.0, better-auth@^1.7.27, drizzle-orm@1.0.0-rc.6, effect@^4.1.5, @effect/platform-node@^4.1.5, @effect/sql-pg@^4.1.5 (+35 more)

### Community 18 - "test_gating.py"
Cohesion: 0.07
Nodes (9): SileroStreamingVad, _chunk_for_frames(), test_seedvc_record_infer_latency_aggregates_15_blocks(), test_silero_vad_fifo_slices_exact_512_sample_frames(), test_silero_vad_hysteresis_and_hangover_prevent_chatter(), test_silero_vad_incremental_feed_and_evaluate_matches_batch_is_speech_16k(), test_silero_vad_lookahead_window_keeps_speech_active_across_emission(), test_silero_vad_reset_clears_buffers_and_calls_reset_fn() (+1 more)

### Community 20 - "character-dialog.tsx"
Cohesion: 0.11
Nodes (38): Home(), HomeAuthView(), ALLOWED_AUDIO_TYPES, ALLOWED_IMAGE_TYPES, CharacterDialog(), CharactersView(), handleToggleVoicePreview(), stopAudioPreview() (+30 more)

### Community 21 - "AssetLoader"
Cohesion: 0.13
Nodes (7): AssetError, AssetLoader, test_base_asset_loader_blocks_ssrf_redirects_and_bad_content_length(), test_base_asset_loader_caps_streaming_body_without_content_length(), test_base_asset_loader_enforces_allowlist_and_limits(), test_base_asset_loader_fetches_and_decodes_base64(), test_base_asset_loader_resolve_bytes()

### Community 22 - ".handle_offer"
Cohesion: 0.10
Nodes (10): JWTClaims, _ActivePeer, WebRtcSessionController, _on_control_message(), _on_control_open(), _on_disconnected(), _supersede(), _poll_stats() (+2 more)

### Community 23 - "seedvc.py"
Cohesion: 0.13
Nodes (5): prepare_reference_audio(), resample_audio_hq(), resample_audio_linear(), SeedVCVoiceSession, test_prepare_reference_audio_trims_silence_removes_dc_and_normalizes()

### Community 24 - "EngineSettings"
Cohesion: 0.08
Nodes (12): EngineSettings, LifecycleConflictError, BootstrapStatus, SessionStatusResponse, WebRtcAnswerResponse, WebRtcAudioConfig, WebRtcIceCandidateRequest, WebRtcIceRestartRequest (+4 more)

### Community 25 - "_testing.py"
Cohesion: 0.14
Nodes (9): test_oversized_base64_audio_upload_returns_422(), test_partial_voice_config_patches_preserve_earlier_overrides(), test_voice_asset_loader_decodes_and_resamples(), test_voice_pod_streams_and_emits_speech_active_over_datachannel(), test_voice_worker_survives_transient_error_and_degrades_after_repeated_failures(), build_voice_test_settings(), create_mock_voice_app(), make_f32_chunk() (+1 more)

### Community 26 - "enhancer.py"
Cohesion: 0.12
Nodes (6): LavaSRGraphCache, _configure_lr_refiner(), _invoke_enhance(), LavaSREnhancer, _bwe_eager(), _pad_to_multiple_1d()

### Community 27 - "webrtc/manager.py"
Cohesion: 0.06
Nodes (10): _CpuI420Chunk, _Yuv420Frame, _configure_and_seed_compile_cache(), _configure_compile_cache_env(), _dir_has_files(), _pack_and_upload_compile_cache(), _read_compile_mode_marker(), _resolve_video_compile_mode() (+2 more)

### Community 28 - "mint_jwt"
Cohesion: 0.09
Nodes (24): build_engine_test_settings(), create_mock_engine_app(), _better_auth_token(), _jwks_app(), test_datachannel_auth_refresh_extends_expiry_past_initial_ttl(), test_http_auth_binds_first_user_when_user_id_unset(), test_http_auth_enforces_eddsa_claims_and_modalities(), test_http_auth_via_jwks() (+16 more)

### Community 29 - "Web Personas & Token Client"
Cohesion: 0.06
Nodes (70): CreatePersonaInput, PersonaRecord, UpdatePersonaInput, CharacterDialogProps, StudioControlsProps, useActiveSession(), useAssets(), useCreateSession() (+62 more)

### Community 30 - "engine-schemas.ts"
Cohesion: 0.07
Nodes (29): EngineControlClientAuthRefreshMessage, EngineControlClientNetworkStatsMessage, EngineControlClientPingMessage, EngineControlClientStopMessage, EngineControlClientTrackStateMessage, EngineControlClientUpdateConfigMessage, EngineControlServerAuthOkMessage, EngineControlServerConfigUpdatedMessage (+21 more)

### Community 31 - "API Geo Macro Regions"
Cohesion: 0.11
Nodes (25): AF_COUNTRIES, APAC_COUNTRIES, countryToMacroRegion(), EU_COUNTRIES, expandPreferredRegions(), extractClientCountry(), GEO_COUNTRY_HEADERS, INVALID_COUNTRY_CODES (+17 more)

### Community 32 - "seedvc.py"
Cohesion: 0.05
Nodes (31): _BaseCudaGraphCache, CfmGraphCache, compute_needed_hift_mel_frames(), configure_torch_cuda_backends(), fast_length_regulate(), fold_all_weight_norms(), HiftGraphCache, XlsrGraphCache (+23 more)

### Community 33 - "codecs.py"
Cohesion: 0.09
Nodes (13): create_h264_decoder(), create_video_encoder(), extract_i420_from_sample(), format_stun_uri(), format_turn_uri(), make_i420_gst_buffer(), _probe_gst_element(), probe_nvdec_h264() (+5 more)

### Community 34 - "studio-stage.tsx"
Cohesion: 0.19
Nodes (23): MediaDeviceSplitButton(), StudioStage(), StudioViewLayout, formatTimer(), getSessionReadyMessage(), getStageStatusBadge(), isSessionProvisioningOrWarming(), StageStatusBadge (+15 more)

### Community 35 - "engine-py/server: log forwarder"
Cohesion: 0.13
Nodes (4): EngineLogForwarder, sign_log_batch(), test_log_forwarder_signs_and_ships_raw_lines_without_stripping(), _handler()

### Community 37 - "EngineSettings"
Cohesion: 0.10
Nodes (3): PeerCallbacks, _default_transport_factory(), FakeWebRtcPeerTransport

### Community 39 - "LifecycleState"
Cohesion: 0.12
Nodes (5): LifecycleState, HealthResponse, ReadyResponse, health(), ready()

### Community 40 - "engine-tokens.ts"
Cohesion: 0.16
Nodes (11): decryptPrivateKeyPem(), deriveAesKey(), encryptPrivateKeyPem(), EngineJwtClaims, EngineTokenError, EngineTokenServiceShape, generateEd25519KeyMaterial, KEY_ENCRYPTION_INFO (+3 more)

### Community 41 - "apps/infra: tsconfig"
Cohesion: 0.08
Nodes (25): compilerOptions, alwaysStrict, declaration, experimentalDecorators, inlineSourceMap, inlineSources, isolatedModules, lib (+17 more)

### Community 42 - "_testing.py"
Cohesion: 0.13
Nodes (9): test_oversized_and_conflicting_image_uploads_return_422(), test_partial_video_config_patches_preserve_earlier_overrides(), test_video_asset_loader_decodes_url_and_base64(), test_video_pod_rv2v_and_hot_swap(), FakeWebRtcHub, make_jpeg_bytes(), StaticAssetTransport, build_video_test_settings() (+1 more)

### Community 45 - "react"
Cohesion: 0.12
Nodes (18): CharactersPage(), AppLayout(), StudioPage(), inter, jetbrainsMono, metadata, RootLayout(), viewport (+10 more)

### Community 46 - "Root: package"
Cohesion: 0.11
Nodes (24): description, devDependencies, @effect/language-service@^0.87.5, @effect/tsgo@0.73.4, oxfmt@^0.79.0, oxlint@1.94.0, oxlint-tsgolint@7.0.2008, turbo@^2.11.13 (+16 more)

### Community 47 - "assets.py"
Cohesion: 0.16
Nodes (3): _decode_audio_sync(), _decode_image_sync(), _decode_wav_bytes_stdlib()

### Community 48 - "EngineSessionManager"
Cohesion: 0.10
Nodes (8): AudioStartConfig, ConfigUpdateResponse, SessionConfigPatch, ShutdownResponse, VideoStartConfig, shutdown_instance(), update_session_config(), EngineSessionManager

### Community 49 - "studio-view.tsx"
Cohesion: 0.08
Nodes (28): handleSubmit(), handleUploadAudio(), handleUploadPhoto(), StudioView(), createCaptureRecord(), handleApplyPrompt(), handleCaptureOutputSnapshot(), handlePickStyleSuggestion() (+20 more)

### Community 50 - "SeedVCVoicePipeline"
Cohesion: 0.10
Nodes (4): _default_voice_pipeline(), VoicePipeline, SeedVCVoicePipeline, _make_pipe()

### Community 51 - "video/accel.py"
Cohesion: 0.15
Nodes (15): _patch_streaming_session(), _cleanup_critical_event(), _decode_worker_prioritized(), _denoise_chunk_graph_deferred(), _dit_worker_deferred(), _get_critical_event(), _graph_runner_for_chunk(), _is_stop_requested() (+7 more)

### Community 52 - "dsp.py"
Cohesion: 0.05
Nodes (16): LightVocalPolish, _rbj_bandpass_zero_peak_sos(), _rbj_highpass_sos(), _rbj_peaking_sos(), soft_limit_audio(), _sosfilt_stateful(), StudioVocalChain, _as_finite_float() (+8 more)

### Community 53 - "importlib"
Cohesion: 0.15
Nodes (8): _convert_state_dict(), main(), optimize_dit_checkpoint(), prepare_voice_models(), prune_xlsr(), main(), quantize_dit_state_dict(), _strip_known_prefixes()

### Community 54 - "webrtc/__init__.py"
Cohesion: 0.22
Nodes (3): assert_gstreamer_available(), is_gstreamer_available(), _load_gst_modules()

### Community 57 - "apps/web: components"
Cohesion: 0.09
Nodes (21): aliases, components, hooks, lib, ui, utils, iconLibrary, menuAccent (+13 more)

### Community 58 - "session/manager.py"
Cohesion: 0.10
Nodes (8): SyncTelemetry, EngineStreamSession, _emit_cb(), _poll_thread(), ModalityForbiddenError, zero_sync_telemetry(), AUDIO_PUSH_CB, VIDEO_PUSH_CB

### Community 59 - "engine-py/webrtc: gst peer"
Cohesion: 0.13
Nodes (10): apply_opus_ptime_to_sdp(), apply_video_bitrate_to_sdp(), embed_ice_candidates_in_sdp(), _on_answer_created(), _on_local_set(), _on_remote_set(), _on_answer_created(), _on_local_set() (+2 more)

### Community 60 - ".github/workflows: engine docker"
Cohesion: 0.10
Nodes (21): with, build-args, cache-dependency-glob, cache-from, cache-to, context, enable-cache, fetch-depth (+13 more)

### Community 61 - "character-dialog.tsx"
Cohesion: 0.18
Nodes (6): Field(), FieldLabel(), FieldSeparator(), fieldVariants, Label(), Separator()

### Community 62 - "AuthError"
Cohesion: 0.11
Nodes (3): AuthError, JWTAuthenticator, require_http_auth()

### Community 63 - "webrtc/manager.py"
Cohesion: 0.12
Nodes (8): extract_gst_stats_entries(), _collect_field(), _collect_inner(), NetworkFeedback, parse_webrtc_stats_entries(), _to_plain_stat_value(), _on_stats(), test_extract_gst_stats_entries_detaches_glib_enums_and_objects()

### Community 64 - ".prepare"
Cohesion: 0.09
Nodes (8): default_vendor_dir(), _prepare_video_assets(), _ensure_video_models_downloaded(), _dl_joy(), _dl_mimo(), _snapshot_download_compat(), _configure_gpu_joyomni_env(), _PreparedVideoAssets

### Community 65 - "scripts"
Cohesion: 0.11
Nodes (19): scripts, build, dev, fallow, fallow:audit, format, format:check, format:py (+11 more)

### Community 66 - "server.ts"
Cohesion: 0.15
Nodes (10): ALLOWED_AUDIO_MIME, AUDIO_MIME_EXT, AudioProcessingError, AudioProcessorShape, makeAudioProcessor(), ProcessedRefAudio, RefAudioInput, resolveSafeInputExtension() (+2 more)

### Community 67 - "GstRuntime"
Cohesion: 0.13
Nodes (4): lifespan(), _boot_sequence(), _run_async_boot(), GstRuntime

### Community 68 - "video/accel.py"
Cohesion: 0.08
Nodes (18): _block_uses_gelu_tanh(), _embed_time_only(), _find_mlp_up_down_and_act(), install_joyai_runtime_hooks(), load_prequantized_fp8_dit(), _load_pth_dit_low_ram(), _patch_dit_hot_loops(), _fast_block_forward() (+10 more)

### Community 69 - "telemetry.ts"
Cohesion: 0.16
Nodes (15): ScoreVastOfferOptions, buildMachineTelemetrySnapshot(), EMPTY_MACHINE_TELEMETRY_SNAPSHOT, HostReputationSummary, MachineStatsRecord, MachineTelemetrySnapshot, MAX_CACHED_MACHINES_SNAPSHOT, noopMachineTelemetryStore (+7 more)

### Community 70 - "test_gst_webrtc_end_to_end_h264_opus_datachannel_loopback"
Cohesion: 0.13
Nodes (3): test_gst_webrtc_end_to_end_h264_opus_datachannel_loopback(), _on_offer_pad(), _record_rtp_ssrc()

### Community 71 - "main.py"
Cohesion: 0.14
Nodes (4): get_settings(), configure_engine_logging(), create_app(), run()

### Community 72 - "VideoFrameOut"
Cohesion: 0.20
Nodes (3): VideoFrameOut, SimulatedVideoSession, _collect_frames()

### Community 73 - "Root: turbo"
Cohesion: 0.12
Nodes (16): dependsOn, outputs, cache, persistent, futureFlags, experimentalPythonWorkspaces, dependsOn, $schema (+8 more)

### Community 74 - "_patch_graph_runner"
Cohesion: 0.08
Nodes (20): cuda_graph_capture_guard(), _CudaGraphCaptureRWLock, _patch_graph_runner(), _capture_hoisted_txt(), run_commit(), run_denoise(), run_denoise_phase(), run_store() (+12 more)

### Community 75 - "AdaptiveBitrateController"
Cohesion: 0.16
Nodes (4): AbrDecision, AdaptiveBitrateController, compute_opus_fec_loss_pct(), test_adaptive_bitrate_aimd_drops_fast_and_recovers_gradually()

### Community 76 - "test_lavasr_enhancer_denoise_reference_and_upscale_handles_istft_tail_drop"
Cohesion: 0.12
Nodes (6): test_lavasr_enhancer_denoise_reference_and_upscale_handles_istft_tail_drop(), enhance(), __getitem__(), reshape(), squeeze(), unsqueeze()

### Community 77 - "_ensure_librosa_importable"
Cohesion: 0.11
Nodes (8): _FakeTensor, test_lavasr_enhancer_direct_48k_bwe_configures_fast_lr_merge_and_handles_tail_drop(), enhance(), __getitem__(), infer(), reshape(), squeeze(), unsqueeze()

### Community 78 - "Root: .oxlintrc"
Cohesion: 0.12
Nodes (15): categories, correctness, suspicious, env, builtin, ignorePatterns, rootDir, overrides (+7 more)

### Community 79 - "packages/shared-ts"
Cohesion: 0.14
Nodes (15): dependencies, effect@^4.1.5, devDependencies, @types/node@^26.6.6, exports, effect, @types/node, name (+7 more)

### Community 80 - "domain.ts"
Cohesion: 0.15
Nodes (12): MintedIceServers, SessionConnectionInfo, SessionIceServersResponse, SessionConfigUpdatedEvent, SessionConnectionMode, SessionFailedEvent, SessionReadyEvent, SessionStatusEvent (+4 more)

### Community 81 - "_install_fake_xvideo_modules"
Cohesion: 0.16
Nodes (6): _install_fake_xvideo_modules(), __call__(), sample(), test_pytorch_291_concurrent_capture_and_rng_across_modalities(), _capture_voice(), test_pytorch_291_voice_then_video_capture_and_vae_sample()

### Community 82 - "test_seedvc_defaults_use_light_vocal_polish_and_skip_reference_denoising"
Cohesion: 0.20
Nodes (5): test_seedvc_defaults_use_light_vocal_polish_and_skip_reference_denoising(), __getitem__(), mean(), __sub__(), unsqueeze()

### Community 83 - "test_bt709_egress_packing_roundtrips_skin_and_foliage_colors"
Cohesion: 0.09
Nodes (12): test_bt709_egress_packing_roundtrips_skin_and_foliage_colors(), __add__(), __mul__(), __radd__(), __rmul__(), __sub__(), __add__(), __mul__() (+4 more)

### Community 84 - "test_signaling_and_control.py"
Cohesion: 0.16
Nodes (6): test_apply_opus_ptime_to_sdp_configures_low_latency_framing(), test_assert_gstreamer_available_reports_missing_elements_and_version(), test_embed_ice_candidates_merges_without_duplication(), test_load_gst_modules_imports_gi_repository_namespaces_via_meta_path(), test_low_latency_engine_settings_defaults(), test_parse_offer_sdp_codecs_prefers_h264_high_then_main_then_constrained_baseline()

### Community 85 - "turbo/generators: config"
Cohesion: 0.30
Nodes (13): assertValid(), findExistingTsPackageByName(), generator(), getRepoRoot(), getTsPackageShortName(), normalizePyBaseName(), normalizeTsInput(), runWorkspaceSync() (+5 more)

### Community 87 - "Root: tsconfig.base"
Cohesion: 0.15
Nodes (13): compilerOptions, esModuleInterop, forceConsistentCasingInFileNames, isolatedModules, module, moduleResolution, noUncheckedIndexedAccess, plugins (+5 more)

### Community 90 - "storage.ts"
Cohesion: 0.25
Nodes (9): ObjectStorageShape, PutObjectInput, SignedUploadUrlInput, SignedUrlInput, signLocalDownload(), StorageError, StoredObject, verifyLocalDownload() (+1 more)

### Community 91 - "docs: AGENTS"
Cohesion: 0.20
Nodes (8): metamorph, pnpm, uv, Expo Dark System, Inter, JetBrains Mono, Turborepo Package Generators, Turborepo

### Community 93 - "AudioChunkOut"
Cohesion: 0.24
Nodes (5): AudioChunkOut, test_seedvc_push_audio_feeds_vad_incrementally_and_resets_on_pts_jump(), _fake_process(), test_seedvc_push_audio_resyncs_pts_across_dropped_chunks(), _fake_process()

### Community 96 - ".github/workflows: engine docker"
Cohesion: 0.18
Nodes (10): concurrency, cancel-in-progress, group, jobs, test, name, permissions, contents (+2 more)

### Community 97 - "docs: engine"
Cohesion: 0.20
Nodes (10): apps/engine-py AGENTS.md, GPU Engine Orchestrator, Vast.ai REST v0, Inference Engine Documentation (docs/engine.md), FastAPI + GStreamer 1.0 webrtcbin Stack, metamorph-engine (apps/engine-py), Mock Backend (SimulatedVoicePipeline / SimulatedVideoPipeline), EngineSettings (config.py) (+2 more)

### Community 99 - "packages/shared-ts: tsconfig.build"
Cohesion: 0.20
Nodes (9): compilerOptions, declaration, declarationMap, noEmit, outDir, rootDir, types, extends (+1 more)

### Community 100 - "docs: api"
Cohesion: 0.28
Nodes (9): apps/api AGENTS.md, Better Auth, Drizzle ORM, Effect v4, EngineTokenService, @metamorph/api, Real-Time Sessions & WebRTC API (/sessions), TurnService (+1 more)

### Community 101 - "engine-py/tests: test cuda guard"
Cohesion: 0.47
Nodes (4): test_no_inference_mode_enters_inference_false_before_no_grad(), _get(), _inference_mode(), _no_grad()

### Community 103 - "_create_dual_app"
Cohesion: 0.52
Nodes (4): _create_dual_app(), test_dual_engine_rejects_unauthorized_modality_in_token(), test_dual_modality_health_ready_status(), test_dual_modality_webrtc_streaming_and_hotswap()

### Community 105 - "apps/infra: README"
Cohesion: 0.22
Nodes (9): apps/infra AGENTS.md, ComputeStack, DatabaseStack, @metamorph/infra, NetworkStack, Pipeline-Development, Pipeline-Production, AWS Secrets Manager (+1 more)

### Community 106 - "Docs Web & Tooling Guide"
Cohesion: 0.25
Nodes (9): apps/web AGENTS.md, Next.js Web README, @metamorph/shared, oxfmt, oxlint, ruff, @metamorph/web, Next.js 16.4.6 (+1 more)

### Community 107 - "apps/web: tsconfig"
Cohesion: 0.22
Nodes (9): compilerOptions, allowImportingTsExtensions, allowJs, incremental, jsx, lib, noEmit, paths (+1 more)

### Community 108 - "Root: docker compose"
Cohesion: 0.22
Nodes (8): command, container_name, image, ports, restart, volumes, services, coturn

### Community 111 - ".github/workflows: engine docker"
Cohesion: 0.32
Nodes (8): steps, UV_PYTHON_PREFERENCE, env, id, name, run, uses, steps

### Community 112 - "apps/api: tsconfig.build"
Cohesion: 0.29
Nodes (6): compilerOptions, noEmit, outDir, rootDir, extends, include

### Community 113 - "codecs.py"
Cohesion: 0.33
Nodes (3): OfferMediaInfo, parse_offer_sdp_codecs(), test_parse_offer_sdp_codecs_handles_bundle_only_port_zero()

### Community 114 - ".github/workflows: engine docker"
Cohesion: 0.29
Nodes (7): env, if, name, needs, runs-on, IMAGE_REPO, build-and-deploy

### Community 115 - ".github/workflows: engine docker"
Cohesion: 0.29
Nodes (7): on, pull_request, push, paths, branches, paths, tags

### Community 116 - "Root: .oxfmtrc"
Cohesion: 0.29
Nodes (6): ignorePatterns, overrides, $schema, sortImports, sortTailwindcss, functions

### Community 117 - "packages/shared-ts: tsconfig"
Cohesion: 0.29
Nodes (6): compilerOptions, noEmit, rewriteRelativeImportExtensions, types, extends, include

### Community 118 - "apps/api: tsconfig"
Cohesion: 0.33
Nodes (5): compilerOptions, noEmit, rewriteRelativeImportExtensions, extends, include

### Community 120 - "._make_cuda_ns"
Cohesion: 0.20
Nodes (4): __init__(), __init__(), __init__(), device()

### Community 123 - "apps/web: tsconfig"
Cohesion: 0.33
Nodes (4): exclude, extends, include, $schema

### Community 124 - "Docs Media & Video Architecture"
Cohesion: 0.33
Nodes (5): Supported GPU Matrix & Auto-Tuned JOYOMNI Env, JoyAI-Video-Edit (streaming DiT + xVAE), JoyAIVideoPipeline, TemporalVideoPostProcessor (Zero-SPAN CAS + PyrLK), Video Editing Module (video/)

### Community 125 - "docs: api"
Cohesion: 0.33
Nodes (4): HTTP Probes & Session Control Endpoints, JWTAuthenticator (server/auth.py), Server & Protocol Module (server/), EngineTokenService (apps/api)

### Community 126 - ".github/workflows: engine docker"
Cohesion: 0.33
Nodes (6): max_jobs, default, description, type, workflow_dispatch, inputs

### Community 127 - "Root: pnpm workspace"
Cohesion: 0.33
Nodes (5): allowBuilds, esbuild, @parcel/watcher, @swc/core, packages

### Community 128 - "_frames_to_tensor"
Cohesion: 0.50
Nodes (3): _encode_streaming_prompt(), _frames_to_tensor(), _resize_frame()

### Community 134 - "Docs WebRTC & A/V Sync"
Cohesion: 0.50
Nodes (5): EngineAVSyncAligner, GstRuntime GLib MainLoop Daemon, Session Module (session/), WebRTC & A/V Sync Module (webrtc/), WebRTC Signaling Endpoints & Control DataChannel

### Community 136 - "Docs Media & Video Architecture"
Cohesion: 0.50
Nodes (4): Reference Assets API (/assets), FFmpeg, ObjectStorage (S3), Personas API (/personas)

### Community 137 - "docs: engine"
Cohesion: 0.50
Nodes (4): LavaSR v2 BWE & Denoiser, Seed-VC v1 Real-Time Model, Silero VAD, Voice Cloning Module (voice/)

## Knowledge Gaps
- **44 isolated node(s):** `metamorph`, `metamorph-engine`, `RFC-8489`, `Better Auth`, `Drizzle ORM` (+39 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1272 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **37 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `EngineSettings` connect `EngineSettings` to `VideoSessionConfig`, `protocol.py`, `video/base.py`, `AssetLoader`, `.handle_offer`, `_testing.py`, `webrtc/manager.py`, `mint_jwt`, `seedvc.py`, `codecs.py`, `InstanceLifecycleManager`, `EngineSettings`, `engine-py/webrtc: gst peer`, `_testing.py`, `assets.py`, `EngineSessionManager`, `SeedVCVoicePipeline`, `test_gst_loopback.py`, `session/manager.py`, `AuthError`, `.prepare`, `GstRuntime`, `test_gst_webrtc_end_to_end_h264_opus_datachannel_loopback`, `main.py`, `test_seedvc_defaults_use_light_vocal_polish_and_skip_reference_denoising`, `test_signaling_and_control.py`, `SimulatedVideoPipeline`, `.__init__`?**
  _High betweenness centrality (0.041) - this node is a cross-community bridge._
- **Are the 32 inferred relationships involving `EngineSettings` (e.g. with `create_app()` and `JWTAuthenticator`) actually correct?**
  _`EngineSettings` has 32 INFERRED edges - model-reasoned connections that need verification._
- **What connects `metamorph`, `metamorph-engine`, `RFC-8489` to the rest of the system?**
  _44 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `ref_effect` be split into smaller, more focused modules?**
  _Cohesion score 0.06327160493827161 - nodes in this community are weakly interconnected._
- **Why does `WebRtcSessionController` connect `.handle_offer` to `protocol.py`, `video/base.py`, `post_webrtc_offer`, `EngineSettings`, `InstanceLifecycleManager`, `EngineSettings`, `LifecycleState`, `EngineSessionManager`, `AuthError`, `webrtc/manager.py`, `main.py`, `VideoFrameOut`, `AdaptiveBitrateController`?**
  _High betweenness centrality (0.017) - this node is a cross-community bridge._
- **Are the 11 inferred relationships involving `GstWebRtcPeerTransport` (e.g. with `EngineSettings` and `FrameFlags`) actually correct?**
  _`GstWebRtcPeerTransport` has 11 INFERRED edges - model-reasoned connections that need verification._
- **Should `API Assets & Errors` be split into smaller, more focused modules?**
  _Cohesion score 0.06976744186046512 - nodes in this community are weakly interconnected._