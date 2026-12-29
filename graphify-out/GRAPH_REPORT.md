# Graph Report - metamorph  (2026-12-29)

## Corpus Check
- 256 files · ~167,188 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 24 file(s) not represented in the graph (top: (none) 12, .hbs 5, .example 2)

## Summary
- 3152 nodes · 7447 edges · 146 communities (111 shown, 35 thin omitted)
- Extraction: 91% EXTRACTED · 9% INFERRED · 0% AMBIGUOUS · INFERRED: 681 edges (avg confidence: 0.9)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `9695f7c3`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- webrtc/manager.py
- session/manager.py
- vastai.ts
- Engine Media Track Session
- create_app
- Infra CDK App & Stage
- API Assets & Errors
- Web Personas & Token Client
- API Orchestrator Config
- numpy
- Web Studio View Layout
- RealtimeSessionClient
- API System & Auth Services
- time
- API Database Schema
- _patch_joyai_compile_and_warmup
- webrtc.py
- Engine FakeTensor Test Helpers
- Web Character Dialog UI
- studio-stage.tsx
- video/accel.py
- API Package Dependencies
- SileroStreamingVad
- gst_peer.py
- Web Package Dependencies
- EngineSettings
- API Geo Macro Regions
- engine-py/session: assets
- patch_seedvc_dit_and_cfm
- ndarray
- web/app: layout
- engine-py/voice: accel
- test_lavasr_enhancer_direct_48k_bwe_configures_fast_lr_merge_and_handles_tail_drop
- _testing.py
- engine-py/webrtc: gst peer
- enhancer.py
- .warmup
- FakePeerConnection
- packages/shared-ts: engine schemas
- test_video_session.py
- engine-py/voice: seedvc
- engine-py/webrtc: gst peer
- tests/video: test pipeline
- engine-py/server: lifecycle
- engine-py/server: log forwarder
- engine-py/webrtc: gst peer
- apps/infra: tsconfig
- Root: package
- engine-py/webrtc: manager
- engine-py/video: accel
- FakeWebRtcPeerTransport
- telemetry.ts
- engine-py/scripts: prepare voice models
- apps/web: components
- studio-view.tsx
- engine-py/webrtc: abr
- .github/workflows: engine docker
- tests/video: test upscaler
- LifecycleState
- test_upscaler.py
- Root: package
- engine-py/tests: test cuda guard
- parse_offer_sdp_codecs
- engine-py/video: upscaler
- api/orchestrator: engine client
- tests/webrtc: test gst loopback
- Root: turbo
- joyai.py
- AudioChunkOut
- test_lavasr_enhancer_denoise_reference_and_upscale_handles_istft_tail_drop
- Root: .oxlintrc
- packages/shared-ts
- tests/video: test upscaler
- engine-py/webrtc: abr
- _FakeConv2d
- turbo/generators: config
- Root: tsconfig.base
- docs: api
- assets.py
- test_joyai_runtime_hooks_and_patch_assets_present
- docs: AGENTS
- docs: engine
- AudioSessionConfig
- .github/workflows: engine docker
- engine-tokens.ts
- codecs.py
- AuthError
- packages/shared-ts: tsconfig.build
- apps/infra: README
- apps/web: tsconfig
- Root: docker compose
- Docs Media & Video Architecture
- engine-py/video: upscaler
- Docs Web & Tooling Guide
- .github/workflows: engine docker
- apps/api: tsconfig.build
- field.tsx
- voice/base.py
- .github/workflows: engine docker
- .github/workflows: engine docker
- Root: .oxfmtrc
- .openPeerConnection
- packages/shared-ts: tsconfig
- apps/api: tsconfig
- engine-py/tests: test cuda guard
- engine-py/tests: testing
- tests/video: test upscaler
- storage.ts
- apps/web: tsconfig
- .github/workflows: engine docker
- Root: pnpm workspace
- apps/engine-py: main
- test_seedvc_defaults_use_light_vocal_polish_and_skip_reference_denoising
- Docs WebRTC & A/V Sync
- .load_and_warmup
- infra/scripts: deploy server
- Docs Engine Lifecycle State
- Docs Type Checkers
- Root: pyproject
- apps/engine-py: pyproject
- app/layout.tsx
- .sendControl
- _capture_hoisted_txt
- SimulatedVoicePipeline
- test_dual_modality_session.py
- test_cuda_graph_capture_replays_once_so_first_call_returns_computed_output
- test_normalize_xlsr_wave_applies_cold_silence_variance_floor
- FakeMediaStream
- _frames_to_tensor
- ._configure_ice_servers
- jwks_signer
- scripts
- seedvc.py
- test_load_gst_modules_imports_gi_repository_namespaces_via_meta_path
- BootstrapStatus
- LiveOutputRecorder

## God Nodes (most connected - your core abstractions)
1. `EngineSettings` - 66 edges
2. `RealtimeSessionClient` - 57 edges
3. `GstWebRtcPeerTransport` - 52 edges
4. `StudioView()` - 48 edges
5. `WebRtcSessionController` - 45 edges
6. `EngineSessionManager` - 41 edges
7. `_FakeTensor` - 40 edges
8. `EngineStreamSession` - 39 edges
9. `VideoFrameOut` - 35 edges
10. `InstanceLifecycleManager` - 35 edges

## Surprising Connections (you probably didn't know these)
- `MediaAsset` --references--> `AssetKind`  [EXTRACTED]
  apps/web/src/lib/api-client.ts → packages/shared-ts/src/domain.ts
- `SessionTokenResponse` --references--> `Modality`  [EXTRACTED]
  apps/web/src/lib/api-client.ts → packages/shared-ts/src/engine-schemas.ts
- `MintedEngineToken` --references--> `Modality`  [EXTRACTED]
  apps/api/src/services/engine-tokens.ts → packages/shared-ts/src/engine-schemas.ts
- `MintSessionTokenInput` --references--> `Modality`  [EXTRACTED]
  apps/api/src/services/engine-tokens.ts → packages/shared-ts/src/engine-schemas.ts
- `@metamorph/web` --implements--> `Expo Dark System`  [INFERRED]
  docs/web.md → DESIGN.md

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **AWS CDK API Infrastructure Stacks** — apps_infra_readme_infra, apps_infra_readme_network_stack, apps_infra_readme_storage_stack, apps_infra_readme_database_stack, apps_infra_readme_compute_stack [EXTRACTED 1.00]
- **Polyglot Monorepo Tooling Stack** — docs_monorepo_turborepo, agents_pnpm, agents_uv, docs_tooling_oxfmt, docs_tooling_oxlint, docs_tooling_tsc, docs_tooling_ruff, docs_tooling_ty [EXTRACTED 1.00]
- **Real-Time WebRTC Signaling, Auth & TURN Flow** — docs_api_sessions_endpoints, docs_api_engine_token_service, docs_api_turn_service, docs_monorepo_coturn, docs_engine_jwt_authenticator, docs_engine_webrtc_module [EXTRACTED 1.00]

## Communities (146 total, 35 thin omitted)

### Community 0 - "webrtc/manager.py"
Cohesion: 0.09
Nodes (6): JWTAuthenticator, require_http_auth(), ConfigUpdateResponse, SessionStatusResponse, ShutdownResponse, WebRtcAudioConfig

### Community 1 - "session/manager.py"
Cohesion: 0.10
Nodes (8): AudioStartConfig, BootstrapStatus, SessionConfigPatch, VideoStartConfig, EngineSessionManager, ModalityForbiddenError, AUDIO_PUSH_CB, VIDEO_PUSH_CB

### Community 2 - "vastai.ts"
Cohesion: 0.07
Nodes (49): NoCapacityError, ProviderUnavailableError, EngineOrchestrator, CacheUrlResolution, CacheUrlResolver, decodeProviderJson, GpuProvider, makeProviderRegistry() (+41 more)

### Community 3 - "Engine Media Track Session"
Cohesion: 0.05
Nodes (17): SyncTelemetry, Track, _emit_cb(), _poll_thread(), TrackLatencyTracker, EngineAVSyncAligner, _HeldAudio, _HeldVideo (+9 more)

### Community 4 - "create_app"
Cohesion: 0.11
Nodes (12): create_app(), test_oversized_base64_audio_upload_returns_422(), test_partial_voice_config_patches_preserve_earlier_overrides(), test_voice_asset_loader_decodes_and_resamples(), test_voice_pod_streams_and_emits_speech_active_over_datachannel(), test_voice_worker_survives_transient_error_and_degrades_after_repeated_failures(), test_simulated_video_backend_auto_wires_and_reports_mock_health(), build_voice_test_settings() (+4 more)

### Community 5 - "Infra CDK App & Stage"
Cohesion: 0.06
Nodes (53): app, env, AppStage, AppStageProps, ComputeStack, ComputeStackProps, config, StageName (+45 more)

### Community 6 - "API Assets & Errors"
Cohesion: 0.07
Nodes (69): AssetListResponse, AssetsGroup, MediaAssetResponse, UploadAssetMultipart, BadGateway, BadRequest, Conflict, Forbidden (+61 more)

### Community 7 - "Web Personas & Token Client"
Cohesion: 0.06
Nodes (67): CreatePersonaInput, UpdatePersonaInput, MintedIceServers, CharacterDialogProps, StudioControlsProps, queryKeys, useActiveSession(), useAssets() (+59 more)

### Community 8 - "API Orchestrator Config"
Cohesion: 0.07
Nodes (54): defaultOrchestratorConfig, OrchestratorConfig, OrchestratorConfigShape, ActiveSessionConflictError, InstanceNotFoundError, InstanceStateError, StoreError, WebhookVerificationError (+46 more)

### Community 9 - "numpy"
Cohesion: 0.21
Nodes (4): AudioChunkIn, _sine(), test_simulated_voice_converts_speech_and_passthrough(), test_simulated_voice_vad_silence_and_resampling()

### Community 10 - "Web Studio View Layout"
Cohesion: 0.09
Nodes (26): handleSubmit(), handleUploadAudio(), handleUploadPhoto(), StudioView(), createCaptureRecord(), handleApplyPrompt(), handleCaptureOutputSnapshot(), handlePickStyleSuggestion() (+18 more)

### Community 11 - "RealtimeSessionClient"
Cohesion: 0.14
Nodes (3): applyLowLatencyVideoHint(), computeRms(), RealtimeSessionClient

### Community 12 - "API System & Auth Services"
Cohesion: 0.05
Nodes (49): Api, auth, AuthConfig, AuthInstance, AuthSession, createAuth(), createDrizzleDatabase(), isCrossSiteHttps() (+41 more)

### Community 13 - "time"
Cohesion: 0.08
Nodes (11): _configure_and_seed_compile_cache(), _configure_compile_cache_env(), _dir_has_files(), _ensure_video_models_downloaded(), _dl_joy(), _dl_mimo(), _pack_and_upload_compile_cache(), _read_compile_mode_marker() (+3 more)

### Community 14 - "API Database Schema"
Cohesion: 0.10
Nodes (32): engineSession, engineSigningKey, mediaAsset, persona, warmPoolInstance, account, jwks, session (+24 more)

### Community 15 - "_patch_joyai_compile_and_warmup"
Cohesion: 0.08
Nodes (12): _CpuI420Chunk, _as_rgb_pil(), _configure_gpu_joyomni_env(), _JoyAIModules, _patch_joyai_compile_and_warmup(), _convert_conv3d_channels_last(), _maybe_setup_decode(), _maybe_setup_encode() (+4 more)

### Community 16 - "webrtc.py"
Cohesion: 0.08
Nodes (13): LifecycleConflictError, WebRtcAnswerResponse, WebRtcIceCandidateRequest, WebRtcIceRestartRequest, WebRtcIceRestartResponse, WebRtcOfferRequest, WebRtcOkResponse, delete_webrtc_session() (+5 more)

### Community 17 - "Engine FakeTensor Test Helpers"
Cohesion: 0.07
Nodes (12): _FakeTensor, _install_fake_xvideo_modules(), __call__(), __init__(), sample(), _PyTorch291Sim, __init__(), test_pytorch_291_concurrent_capture_and_rng_across_modalities() (+4 more)

### Community 18 - "Web Character Dialog UI"
Cohesion: 0.15
Nodes (26): CharactersPage(), StudioPage(), RequireAuth(), ALLOWED_AUDIO_TYPES, ALLOWED_IMAGE_TYPES, CharacterDialog(), CharactersView(), handleToggleVoicePreview() (+18 more)

### Community 19 - "studio-stage.tsx"
Cohesion: 0.25
Nodes (17): MediaDeviceSplitButton(), StudioStage(), Badge(), badgeVariants, DropdownMenu(), DropdownMenuContent(), DropdownMenuGroup(), DropdownMenuItem() (+9 more)

### Community 20 - "video/accel.py"
Cohesion: 0.07
Nodes (24): _block_uses_gelu_tanh(), _embed_time_only(), _find_mlp_up_down_and_act(), install_joyai_runtime_hooks(), load_prequantized_fp8_dit(), _load_pth_dit_low_ram(), _patch_dit_hot_loops(), _fast_block_forward() (+16 more)

### Community 21 - "API Package Dependencies"
Cohesion: 0.06
Nodes (43): dependencies, @aws-sdk/client-s3@^3.1175.0, @aws-sdk/s3-request-presigner@^3.1175.0, better-auth@^1.7.27, drizzle-orm@1.0.0-rc.6, effect@^4.1.5, @effect/platform-node@^4.1.5, @effect/sql-pg@^4.1.5 (+35 more)

### Community 22 - "SileroStreamingVad"
Cohesion: 0.07
Nodes (9): SileroStreamingVad, _chunk_for_frames(), test_seedvc_record_infer_latency_aggregates_15_blocks(), test_silero_vad_fifo_slices_exact_512_sample_frames(), test_silero_vad_hysteresis_and_hangover_prevent_chatter(), test_silero_vad_incremental_feed_and_evaluate_matches_batch_is_speech_16k(), test_silero_vad_lookahead_window_keeps_speech_active_across_emission(), test_silero_vad_reset_clears_buffers_and_calls_reset_fn() (+1 more)

### Community 23 - "gst_peer.py"
Cohesion: 0.09
Nodes (4): assert_gstreamer_available(), is_gstreamer_available(), _load_gst_modules(), test_voice_and_session_manager_do_not_eagerly_import_video_modules()

### Community 24 - "Web Package Dependencies"
Cohesion: 0.07
Nodes (39): dependencies, @base-ui/react@^1.9.0, better-auth@^1.7.27, class-variance-authority@^0.7.1, cn@^0.5.2, effect@^4.1.5, @metamorph/shared@workspace:*, next@16.4.6 (+31 more)

### Community 26 - "API Geo Macro Regions"
Cohesion: 0.09
Nodes (26): AF_COUNTRIES, APAC_COUNTRIES, countryToMacroRegion(), EU_COUNTRIES, expandPreferredRegions(), extractClientCountry(), GEO_COUNTRY_HEADERS, INVALID_COUNTRY_CODES (+18 more)

### Community 27 - "engine-py/session: assets"
Cohesion: 0.12
Nodes (10): AssetError, AssetLoader, zero_sync_telemetry(), test_base_asset_loader_blocks_ssrf_redirects_and_bad_content_length(), test_base_asset_loader_caps_streaming_body_without_content_length(), test_base_asset_loader_enforces_allowlist_and_limits(), test_base_asset_loader_fetches_and_decodes_base64(), test_base_asset_loader_resolve_bytes() (+2 more)

### Community 28 - "patch_seedvc_dit_and_cfm"
Cohesion: 0.29
Nodes (5): _is_real_seedvc_model(), patch_seedvc_dit_and_cfm(), _can_use_fast_euler(), _make_fast_attn_forward(), _patched_solve_euler()

### Community 29 - "ndarray"
Cohesion: 0.12
Nodes (6): soft_limit_audio(), _sosfilt_stateful(), StudioVocalChain, test_soft_limit_audio_transparent_below_threshold_and_bounds_peaks(), test_studio_vocal_chain_chunk_continuity_hpf_deesser_and_limiter(), test_studio_vocal_chain_vectorized_gain_curves_match_scalar_reference()

### Community 30 - "web/app: layout"
Cohesion: 0.14
Nodes (22): nextConfig, AppLayout(), Home(), GoogleButton(), handleGoogleSignIn(), GoogleButtonProps, HomeAuthView(), AppShell() (+14 more)

### Community 31 - "engine-py/voice: accel"
Cohesion: 0.07
Nodes (21): cuda_rng_guard(), no_inference_mode(), _guarded_sample(), _BaseCudaGraphCache, CfmGraphCache, _run_step_graph(), configure_torch_cuda_backends(), fast_length_regulate() (+13 more)

### Community 32 - "test_lavasr_enhancer_direct_48k_bwe_configures_fast_lr_merge_and_handles_tail_drop"
Cohesion: 0.07
Nodes (8): _ensure_dac_importable(), _ensure_librosa_importable(), _make_shim_module(), test_lavasr_enhancer_direct_48k_bwe_configures_fast_lr_merge_and_handles_tail_drop(), infer(), test_seedvc_librosa_mel_shim_overrides_installed_librosa(), test_seedvc_librosa_mel_shim_produces_slaney_filterbank(), test_seedvc_shims_set_valid_module_specs_for_find_spec()

### Community 33 - "_testing.py"
Cohesion: 0.08
Nodes (23): build_engine_test_settings(), create_mock_engine_app(), _better_auth_token(), _jwks_app(), test_datachannel_auth_refresh_extends_expiry_past_initial_ttl(), test_http_auth_binds_first_user_when_user_id_unset(), test_http_auth_enforces_eddsa_claims_and_modalities(), test_http_auth_via_jwks() (+15 more)

### Community 35 - "enhancer.py"
Cohesion: 0.08
Nodes (9): _configure_lr_refiner(), ensure_lavasr_importable(), _has_baked_lavasr_weights(), _invoke_enhance(), LavaSREnhancer, _bwe_eager(), _make_shim_module(), _offline_local_snapshot() (+1 more)

### Community 36 - ".warmup"
Cohesion: 0.11
Nodes (14): _cast_state_to_float32(), _file_size_or_none(), _from_pretrained_offline(), _has_local_hf_weights(), _load_seedvc_checkpoint(), _load_seedvc_state_dict(), _load_xlsr_model(), _load_campplus_state() (+6 more)

### Community 37 - "FakePeerConnection"
Cohesion: 0.07
Nodes (4): FakeDataChannel, FakePeerConnection, FakeSender, FakeTrack

### Community 38 - "packages/shared-ts: engine schemas"
Cohesion: 0.07
Nodes (29): EngineControlClientAuthRefreshMessage, EngineControlClientNetworkStatsMessage, EngineControlClientPingMessage, EngineControlClientStopMessage, EngineControlClientTrackStateMessage, EngineControlClientUpdateConfigMessage, EngineControlServerAuthOkMessage, EngineControlServerConfigUpdatedMessage (+21 more)

### Community 39 - "test_video_session.py"
Cohesion: 0.16
Nodes (8): test_oversized_and_conflicting_image_uploads_return_422(), test_partial_video_config_patches_preserve_earlier_overrides(), test_video_asset_loader_decodes_url_and_base64(), test_video_pod_rv2v_and_hot_swap(), FakeWebRtcHub, StaticAssetTransport, build_video_test_settings(), create_mock_video_app()

### Community 40 - "engine-py/voice: seedvc"
Cohesion: 0.08
Nodes (7): compute_needed_hift_mel_frames(), LightVocalPolish, SeedVCVoicePipeline, SeedVCVoiceSession, _slaney_mel_filterbank(), test_light_vocal_polish_chunk_continuity_hpf_transparency_and_limiter(), _make_pipe()

### Community 41 - "engine-py/webrtc: gst peer"
Cohesion: 0.10
Nodes (12): apply_opus_ptime_to_sdp(), embed_ice_candidates_in_sdp(), _on_answer_created(), _on_local_set(), _on_remote_set(), _on_answer_created(), _on_local_set(), _on_remote_set() (+4 more)

### Community 42 - "tests/video: test pipeline"
Cohesion: 0.08
Nodes (7): test_video_accel_frame0_streaming_and_partial_aware_inflight_accounting(), __add__(), __mul__(), _op(), __radd__(), __rmul__(), __sub__()

### Community 43 - "engine-py/server: lifecycle"
Cohesion: 0.06
Nodes (4): InstanceLifecycleManager, get_session_status(), shutdown_instance(), update_session_config()

### Community 44 - "engine-py/server: log forwarder"
Cohesion: 0.09
Nodes (7): get_settings(), configure_engine_logging(), run(), EngineLogForwarder, sign_log_batch(), test_log_forwarder_signs_and_ships_raw_lines_without_stripping(), _handler()

### Community 46 - "apps/infra: tsconfig"
Cohesion: 0.08
Nodes (25): compilerOptions, alwaysStrict, declaration, experimentalDecorators, inlineSourceMap, inlineSources, isolatedModules, lib (+17 more)

### Community 47 - "Root: package"
Cohesion: 0.11
Nodes (24): description, devDependencies, @effect/language-service@^0.87.5, @effect/tsgo@0.73.4, oxfmt@^0.79.0, oxlint@1.94.0, oxlint-tsgolint@7.0.2008, turbo@^2.11.13 (+16 more)

### Community 48 - "engine-py/webrtc: manager"
Cohesion: 0.11
Nodes (11): JWTClaims, WebRtcVideoConfig, _ActivePeer, WebRtcSessionController, _on_control_message(), _on_control_open(), _on_disconnected(), _supersede() (+3 more)

### Community 49 - "engine-py/video: accel"
Cohesion: 0.18
Nodes (13): _patch_streaming_session(), _cleanup_critical_event(), _decode_worker_prioritized(), _dit_worker_deferred(), _get_critical_event(), _graph_runner_for_chunk(), _pack_decoded_pixels(), _pack_h264_decoded() (+5 more)

### Community 50 - "FakeWebRtcPeerTransport"
Cohesion: 0.09
Nodes (3): PeerCallbacks, _default_transport_factory(), FakeWebRtcPeerTransport

### Community 51 - "telemetry.ts"
Cohesion: 0.15
Nodes (16): providerMachineStats, ScoreVastOfferOptions, buildMachineTelemetrySnapshot(), EMPTY_MACHINE_TELEMETRY_SNAPSHOT, HostReputationSummary, MachineStatsRecord, MachineTelemetrySnapshot, MAX_CACHED_MACHINES_SNAPSHOT (+8 more)

### Community 52 - "engine-py/scripts: prepare voice models"
Cohesion: 0.09
Nodes (11): _convert_state_dict(), main(), optimize_dit_checkpoint(), prepare_voice_models(), prune_xlsr(), main(), quantize_dit_state_dict(), _strip_known_prefixes() (+3 more)

### Community 53 - "apps/web: components"
Cohesion: 0.09
Nodes (21): aliases, components, hooks, lib, ui, utils, iconLibrary, menuAccent (+13 more)

### Community 54 - "studio-view.tsx"
Cohesion: 0.09
Nodes (37): MobileStudioView(), handleShareOrSaveCapture(), MobileStudioViewProps, NativeModalSheet(), STUDIO_MODE_DESCRIPTIONS, StudioConfigState, StudioStageProps, StudioViewLayout (+29 more)

### Community 55 - "engine-py/webrtc: abr"
Cohesion: 0.12
Nodes (9): _as_finite_float(), extract_gst_stats_entries(), _collect_field(), _collect_inner(), parse_webrtc_stats_entries(), _to_plain_stat_value(), _on_stats(), test_extract_gst_stats_entries_detaches_glib_enums_and_objects() (+1 more)

### Community 56 - ".github/workflows: engine docker"
Cohesion: 0.10
Nodes (21): with, build-args, cache-dependency-glob, cache-from, cache-to, context, enable-cache, fetch-depth (+13 more)

### Community 58 - "LifecycleState"
Cohesion: 0.13
Nodes (5): LifecycleState, HealthResponse, ReadyResponse, health(), ready()

### Community 59 - "test_upscaler.py"
Cohesion: 0.15
Nodes (10): _FakeSiLU, _install_fake_modules(), _make_fake_torch(), _isfinite(), _pad(), _make_identity_span_state_dict(), test_span_forward_normalizes_input_without_denormalizing_output(), test_span_upscaler_calibration_probe_and_upscale_pipeline() (+2 more)

### Community 60 - "Root: package"
Cohesion: 0.11
Nodes (19): scripts, build, dev, fallow, fallow:audit, format, format:check, format:py (+11 more)

### Community 61 - "engine-py/tests: test cuda guard"
Cohesion: 0.14
Nodes (10): cuda_graph_capture_guard(), _CudaGraphCaptureRWLock, test_rw_lock_allows_concurrent_readers(), test_rw_lock_reader_reentrancy_does_not_deadlock_with_waiting_writer(), test_rw_lock_writer_reentrancy_and_no_upgrade(), test_rw_lock_writer_waits_for_readers_and_blocks_new_readers(), _reader1(), _reader2() (+2 more)

### Community 62 - "parse_offer_sdp_codecs"
Cohesion: 0.29
Nodes (4): OfferMediaInfo, parse_offer_sdp_codecs(), test_parse_offer_sdp_codecs_handles_bundle_only_port_zero(), test_parse_offer_sdp_codecs_prefers_h264_constrained_baseline_and_preserves_order()

### Community 63 - "engine-py/video: upscaler"
Cohesion: 0.20
Nodes (3): _cuda_native_bf16_supported(), SpanVideoUpscaler, _unwrap_state_dict()

### Community 64 - "api/orchestrator: engine client"
Cohesion: 0.15
Nodes (22): decodeConfigUpdate, decodeJsonResponse(), decodeReady, decodeShutdown, decodeStatus, decodeWebRtcAnswer, decodeWebRtcIceRestart, decodeWebRtcOk (+14 more)

### Community 65 - "tests/webrtc: test gst loopback"
Cohesion: 0.13
Nodes (3): test_gst_webrtc_end_to_end_h264_opus_datachannel_loopback(), _on_offer_pad(), _record_rtp_ssrc()

### Community 66 - "Root: turbo"
Cohesion: 0.12
Nodes (16): dependsOn, outputs, cache, persistent, futureFlags, experimentalPythonWorkspaces, dependsOn, $schema (+8 more)

### Community 67 - "joyai.py"
Cohesion: 0.06
Nodes (15): FrameFlags, _default_video_pipeline(), EngineStreamSession, VideoFrameIn, VideoFrameOut, VideoGateEvent, VideoPipeline, VideoSession (+7 more)

### Community 68 - "AudioChunkOut"
Cohesion: 0.24
Nodes (5): AudioChunkOut, test_seedvc_push_audio_feeds_vad_incrementally_and_resets_on_pts_jump(), _fake_process(), test_seedvc_push_audio_resyncs_pts_across_dropped_chunks(), _fake_process()

### Community 70 - "Root: .oxlintrc"
Cohesion: 0.12
Nodes (15): categories, correctness, suspicious, env, builtin, ignorePatterns, rootDir, overrides (+7 more)

### Community 71 - "packages/shared-ts"
Cohesion: 0.14
Nodes (15): dependencies, effect@^4.1.5, devDependencies, @types/node@^26.6.6, exports, effect, @types/node, name (+7 more)

### Community 72 - "tests/video: test upscaler"
Cohesion: 0.18
Nodes (3): _FakeModule, _FakePixelShuffle, _FakeSequential

### Community 73 - "engine-py/webrtc: abr"
Cohesion: 0.15
Nodes (5): AbrDecision, AdaptiveBitrateController, compute_opus_fec_loss_pct(), NetworkFeedback, test_adaptive_bitrate_aimd_drops_fast_and_recovers_gradually()

### Community 74 - "_FakeConv2d"
Cohesion: 0.29
Nodes (4): _conv2d_np(), _FakeConv2d, _interpolate(), _resize_np()

### Community 75 - "turbo/generators: config"
Cohesion: 0.27
Nodes (13): assertValid(), findExistingTsPackageByName(), generator(), getRepoRoot(), getTsPackageShortName(), normalizePyBaseName(), normalizeTsInput(), runWorkspaceSync() (+5 more)

### Community 76 - "Root: tsconfig.base"
Cohesion: 0.15
Nodes (13): compilerOptions, esModuleInterop, forceConsistentCasingInFileNames, isolatedModules, module, moduleResolution, noUncheckedIndexedAccess, plugins (+5 more)

### Community 77 - "docs: api"
Cohesion: 0.20
Nodes (12): apps/api AGENTS.md, Better Auth, Drizzle ORM, Effect v4, EngineTokenService, @metamorph/api, GPU Engine Orchestrator, Real-Time Sessions & WebRTC API (/sessions) (+4 more)

### Community 78 - "assets.py"
Cohesion: 0.15
Nodes (4): _decode_audio_sync(), _decode_image_sync(), _decode_wav_bytes_stdlib(), make_jpeg_bytes()

### Community 80 - "docs: AGENTS"
Cohesion: 0.20
Nodes (8): metamorph, pnpm, uv, Expo Dark System, Inter, JetBrains Mono, Turborepo Package Generators, Turborepo

### Community 81 - "docs: engine"
Cohesion: 0.22
Nodes (11): apps/engine-py AGENTS.md, engine-docker.yml CI/CD, EngineSettings, LavaSR v2, metamorph-engine, Mock Engine Backend (ENGINE_BACKEND=mock), Silero VAD, Video Pipeline (video/) (+3 more)

### Community 82 - "AudioSessionConfig"
Cohesion: 0.20
Nodes (3): AudioSessionConfig, VoiceSession, SimulatedVoiceSession

### Community 83 - ".github/workflows: engine docker"
Cohesion: 0.18
Nodes (10): concurrency, cancel-in-progress, group, jobs, test, name, permissions, contents (+2 more)

### Community 84 - "engine-tokens.ts"
Cohesion: 0.15
Nodes (12): decryptPrivateKeyPem(), deriveAesKey(), encryptPrivateKeyPem(), EngineJwtClaims, EngineTokenError, EngineTokenService, EngineTokenServiceShape, generateEd25519KeyMaterial (+4 more)

### Community 85 - "codecs.py"
Cohesion: 0.07
Nodes (11): create_h264_decoder(), create_video_encoder(), extract_i420_from_sample(), make_i420_gst_buffer(), _probe_gst_element(), probe_nvdec_h264(), probe_nvenc_h264(), set_enum_property_any() (+3 more)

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

### Community 92 - "engine-py/video: upscaler"
Cohesion: 0.29
Nodes (4): _build_span_model(), fuse_eval_conv(), _pad_1x1_to_3x3(), test_conv3xc_fuse_matches_unfused_branches()

### Community 93 - "Docs Web & Tooling Guide"
Cohesion: 0.29
Nodes (8): apps/web AGENTS.md, Next.js Web README, oxfmt, oxlint, ruff, @metamorph/web, Next.js 16.4.6, Tailwind CSS 4.3.3

### Community 94 - ".github/workflows: engine docker"
Cohesion: 0.32
Nodes (8): steps, UV_PYTHON_PREFERENCE, env, id, name, run, uses, steps

### Community 95 - "apps/api: tsconfig.build"
Cohesion: 0.29
Nodes (6): compilerOptions, noEmit, outDir, rootDir, extends, include

### Community 96 - "field.tsx"
Cohesion: 0.16
Nodes (6): Field(), FieldSeparator(), fieldVariants, Label(), Separator(), cn

### Community 98 - ".github/workflows: engine docker"
Cohesion: 0.29
Nodes (7): env, if, name, needs, runs-on, IMAGE_REPO, build-and-deploy

### Community 99 - ".github/workflows: engine docker"
Cohesion: 0.29
Nodes (7): on, pull_request, push, paths, branches, paths, tags

### Community 100 - "Root: .oxfmtrc"
Cohesion: 0.29
Nodes (6): ignorePatterns, overrides, $schema, sortImports, sortTailwindcss, functions

### Community 101 - ".openPeerConnection"
Cohesion: 0.17
Nodes (5): applyOutboundVideoConstraints(), preferH264OnTransceiver(), preferLowLatencyOpusInSdp(), toRtcIceServers(), EngineControlServerMessage

### Community 102 - "packages/shared-ts: tsconfig"
Cohesion: 0.29
Nodes (6): compilerOptions, noEmit, rewriteRelativeImportExtensions, types, extends, include

### Community 103 - "apps/api: tsconfig"
Cohesion: 0.33
Nodes (5): compilerOptions, noEmit, rewriteRelativeImportExtensions, extends, include

### Community 104 - "engine-py/tests: test cuda guard"
Cohesion: 0.47
Nodes (4): test_no_inference_mode_enters_inference_false_before_no_grad(), _get(), _inference_mode(), _no_grad()

### Community 107 - "storage.ts"
Cohesion: 0.24
Nodes (10): ObjectStorage, ObjectStorageShape, PutObjectInput, SignedUploadUrlInput, SignedUrlInput, signLocalDownload(), StorageError, StoredObject (+2 more)

### Community 108 - "apps/web: tsconfig"
Cohesion: 0.33
Nodes (4): exclude, extends, include, $schema

### Community 109 - ".github/workflows: engine docker"
Cohesion: 0.33
Nodes (6): max_jobs, default, description, type, workflow_dispatch, inputs

### Community 110 - "Root: pnpm workspace"
Cohesion: 0.33
Nodes (5): allowBuilds, esbuild, @parcel/watcher, @swc/core, packages

### Community 111 - "apps/engine-py: main"
Cohesion: 0.50
Nodes (3): lifespan(), _boot_sequence(), _run_async_boot()

### Community 114 - "Docs WebRTC & A/V Sync"
Cohesion: 0.50
Nodes (4): EngineAVSyncAligner, WebRTC DataChannel Control Protocol, GStreamer WebRTC & A/V Sync (webrtc/), @metamorph/shared

### Community 129 - "app/layout.tsx"
Cohesion: 0.24
Nodes (6): inter, jetbrainsMono, metadata, RootLayout(), viewport, Providers()

### Community 131 - "_capture_hoisted_txt"
Cohesion: 0.36
Nodes (6): _capture_hoisted_txt(), run_commit(), run_denoise(), run_denoise_phase(), run_store(), run_store_commit_phase()

### Community 133 - "test_dual_modality_session.py"
Cohesion: 0.52
Nodes (4): _create_dual_app(), test_dual_engine_rejects_unauthorized_modality_in_token(), test_dual_modality_health_ready_status(), test_dual_modality_webrtc_streaming_and_hotswap()

### Community 135 - "test_normalize_xlsr_wave_applies_cold_silence_variance_floor"
Cohesion: 0.17
Nodes (3): _normalize_xlsr_wave(), semantic_fn(), test_normalize_xlsr_wave_applies_cold_silence_variance_floor()

### Community 137 - "_frames_to_tensor"
Cohesion: 0.27
Nodes (4): _denoise_chunk_graph_deferred(), _encode_streaming_prompt(), _frames_to_tensor(), _resize_frame()

### Community 138 - "._configure_ice_servers"
Cohesion: 0.40
Nodes (3): format_stun_uri(), format_turn_uri(), test_turn_and_stun_uri_percent_encoding()

### Community 140 - "scripts"
Cohesion: 0.33
Nodes (6): scripts, build, dev, start, test, typecheck

### Community 141 - "seedvc.py"
Cohesion: 0.10
Nodes (8): prepare_reference_audio(), _rbj_bandpass_zero_peak_sos(), _rbj_highpass_sos(), _rbj_peaking_sos(), resample_audio_hq(), resample_audio_linear(), test_prepare_reference_audio_trims_silence_removes_dc_and_normalizes(), test_prepare_voice_models_bakes_lavasr_snapshot()

## Knowledge Gaps
- **36 isolated node(s):** `metamorph`, `metamorph-engine`, `RFC-8489`, `EngineAVSyncAligner`, `Engine Lifecycle Webhook Endpoint` (+31 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1283 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **35 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `EngineSettings` connect `EngineSettings` to `webrtc/manager.py`, `session/manager.py`, `create_app`, `numpy`, `gst_peer.py`, `engine-py/session: assets`, `_testing.py`, `test_video_session.py`, `engine-py/voice: seedvc`, `engine-py/webrtc: gst peer`, `engine-py/server: lifecycle`, `engine-py/server: log forwarder`, `engine-py/webrtc: gst peer`, `engine-py/webrtc: manager`, `FakeWebRtcPeerTransport`, `tests/webrtc: test gst loopback`, `joyai.py`, `assets.py`, `AuthError`, `voice/base.py`, `.hot_swap`, `test_seedvc_defaults_use_light_vocal_polish_and_skip_reference_denoising`, `SimulatedVoicePipeline`, `seedvc.py`?**
  _High betweenness centrality (0.026) - this node is a cross-community bridge._
- **Are the 32 inferred relationships involving `EngineSettings` (e.g. with `create_app()` and `JWTAuthenticator`) actually correct?**
  _`EngineSettings` has 32 INFERRED edges - model-reasoned connections that need verification._
- **What connects `metamorph`, `metamorph-engine`, `RFC-8489` to the rest of the system?**
  _36 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `webrtc/manager.py` be split into smaller, more focused modules?**
  _Cohesion score 0.08771929824561403 - nodes in this community are weakly interconnected._
- **Why does `InstanceLifecycleManager` connect `engine-py/server: lifecycle` to `webrtc/manager.py`, `create_app`, `EngineSettings`, `engine-py/webrtc: manager`, `LifecycleState`?**
  _High betweenness centrality (0.022) - this node is a cross-community bridge._
- **Are the 11 inferred relationships involving `GstWebRtcPeerTransport` (e.g. with `EngineSettings` and `FrameFlags`) actually correct?**
  _`GstWebRtcPeerTransport` has 11 INFERRED edges - model-reasoned connections that need verification._
- **Should `session/manager.py` be split into smaller, more focused modules?**
  _Cohesion score 0.10241820768136557 - nodes in this community are weakly interconnected._