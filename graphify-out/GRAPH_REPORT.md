# Graph Report - metamorph  (2026-12-29)

## Corpus Check
- 256 files · ~167,188 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 24 file(s) not represented in the graph (top: (none) 12, .hbs 5, .example 2)

## Summary
- 3153 nodes · 7439 edges · 149 communities (108 shown, 41 thin omitted)
- Extraction: 91% EXTRACTED · 9% INFERRED · 0% AMBIGUOUS · INFERRED: 675 edges (avg confidence: 0.9)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `aa8607a0`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- test_lifecycle.py
- VideoSessionConfig
- vastai.ts
- Engine Media Track Session
- _testing.py
- Infra CDK App & Stage
- API Assets & Errors
- Web Personas & Token Client
- API Orchestrator Config
- numpy
- Web Studio View Layout
- Web Realtime Media & SDP
- API System & Auth Services
- gst_peer.py
- API Database Schema
- _patch_joyai_compile_and_warmup
- webrtc/manager.py
- Engine FakeTensor Test Helpers
- Web Character Dialog UI
- studio-stage.tsx
- Any
- API Package Dependencies
- test_gating.py
- main.py
- Web Package Dependencies
- EngineSettings
- API Geo Macro Regions
- engine-py/session: assets
- engine-py/voice: accel
- ndarray
- web/app: layout
- engine-py/voice: accel
- test_lavasr_enhancer_direct_48k_bwe_configures_fast_lr_merge_and_handles_tail_drop
- mint_jwt
- engine-py/webrtc: gst peer
- enhancer.py
- engine-py/voice: seedvc
- FakePeerConnection
- packages/shared-ts: engine schemas
- routes/assets.ts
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
- PeerCallbacks
- engine-py/scripts: prepare voice models
- apps/web: components
- studio-view.tsx
- engine-py/webrtc: abr
- .github/workflows: engine docker
- tests/video: test upscaler
- services/auth.ts
- tests/video: test upscaler
- Root: package
- engine-py/tests: test cuda guard
- test_signaling_and_control.py
- engine-py/video: upscaler
- api/orchestrator: engine client
- tests/webrtc: test gst loopback
- Root: turbo
- VideoSession
- test_seedvc_push_audio_feeds_vad_incrementally_and_resets_on_pts_jump
- voice/test_pipeline.py
- Root: .oxlintrc
- packages/shared-ts
- tests/video: test upscaler
- engine-py/webrtc: abr
- tests/video: test upscaler
- turbo/generators: config
- Root: tsconfig.base
- docs: api
- .is_speech_16k
- test_joyai_runtime_hooks_and_patch_assets_present
- docs: AGENTS
- docs: engine
- build_engine_test_settings
- .github/workflows: engine docker
- engine-tokens.ts
- set_if_property
- sizing.ts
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
- _ensure_video_models_downloaded
- .github/workflows: engine docker
- .github/workflows: engine docker
- Root: .oxfmtrc
- packages/shared-ts: engine schemas
- packages/shared-ts: tsconfig
- apps/api: tsconfig
- engine-py/tests: test cuda guard
- engine-py/tests: testing
- tests/video: test upscaler
- install_joyai_runtime_hooks
- apps/web: tsconfig
- .github/workflows: engine docker
- Root: pnpm workspace
- apps/engine-py: main
- JoyAIVideoSession
- Docs WebRTC & A/V Sync
- .prepare
- infra/scripts: deploy server
- Docs Engine Lifecycle State
- Docs Type Checkers
- Root: pyproject
- apps/engine-py: pyproject
- SileroStreamingVad
- test_gst_webrtc_chrome_rtx_offer_announces_nonzero_primary_ssrc
- _capture_hoisted_txt
- VideoFrameOut
- .warmup
- test_cuda_graph_capture_replays_once_so_first_call_returns_computed_output
- test_normalize_xlsr_wave_applies_cold_silence_variance_floor
- _patch_pipeline_latent_stats
- .from_pretrained
- domain.ts
- jwks_signer
- _patch_graph_runner
- _rbj_highpass_sos
- test_compile_cache_tar_zst_roundtrip
- test_silero_vad_reset_clears_buffers_and_calls_reset_fn
- LiveOutputRecorder
- test_studio_vocal_chain_vectorized_gain_curves_match_scalar_reference
- compute_aspect_crop_box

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
- `@metamorph/web` --implements--> `Expo Dark System`  [INFERRED]
  docs/web.md → DESIGN.md
- `RealtimeSessionClient` --references--> `AudioStartConfig`  [EXTRACTED]
  apps/web/src/lib/media/session-engine-client.ts → packages/shared-ts/src/engine-schemas.ts
- `RealtimeSessionClient` --references--> `Modality`  [EXTRACTED]
  apps/web/src/lib/media/session-engine-client.ts → packages/shared-ts/src/engine-schemas.ts

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **AWS CDK API Infrastructure Stacks** — apps_infra_readme_infra, apps_infra_readme_network_stack, apps_infra_readme_storage_stack, apps_infra_readme_database_stack, apps_infra_readme_compute_stack [EXTRACTED 1.00]
- **Polyglot Monorepo Tooling Stack** — docs_monorepo_turborepo, agents_pnpm, agents_uv, docs_tooling_oxfmt, docs_tooling_oxlint, docs_tooling_tsc, docs_tooling_ruff, docs_tooling_ty [EXTRACTED 1.00]
- **Real-Time WebRTC Signaling, Auth & TURN Flow** — docs_api_sessions_endpoints, docs_api_engine_token_service, docs_api_turn_service, docs_monorepo_coturn, docs_engine_jwt_authenticator, docs_engine_webrtc_module [EXTRACTED 1.00]

## Communities (149 total, 41 thin omitted)

### Community 0 - "test_lifecycle.py"
Cohesion: 0.15
Nodes (7): test_async_startup_failure_triggers_shutdown_webhook(), test_async_startup_serves_health_and_503_ready_while_warming(), test_disconnect_grace_timeout_and_reconnect_cancellation(), test_explicit_http_shutdown_triggers_teardown(), test_readiness_and_startup_idle_shutdown_fires_signed_webhook(), test_single_user_takeover_closes_stale_peer_without_disconnect_countdown(), WebhookRecorder

### Community 1 - "VideoSessionConfig"
Cohesion: 0.25
Nodes (4): VideoSessionConfig, SimulatedVideoPipeline, SimulatedVideoSession, test_simulated_video_chunk_buffering_and_i420_flags()

### Community 2 - "vastai.ts"
Cohesion: 0.06
Nodes (54): NoCapacityError, ProviderUnavailableError, CacheUrlResolution, CacheUrlResolver, decodeProviderJson, GpuProvider, makeProviderRegistry(), ManagedProviderInstance (+46 more)

### Community 3 - "Engine Media Track Session"
Cohesion: 0.06
Nodes (15): Track, _emit_cb(), _poll_thread(), TrackLatencyTracker, EngineAVSyncAligner, _HeldAudio, _HeldVideo, _FakeClock (+7 more)

### Community 4 - "_testing.py"
Cohesion: 0.05
Nodes (29): get_settings(), create_app(), AssetError, _decode_audio_sync(), _decode_image_sync(), _decode_wav_bytes_stdlib(), _create_dual_app(), test_dual_engine_rejects_unauthorized_modality_in_token() (+21 more)

### Community 5 - "Infra CDK App & Stage"
Cohesion: 0.06
Nodes (53): app, env, AppStage, AppStageProps, ComputeStack, ComputeStackProps, config, StageName (+45 more)

### Community 6 - "API Assets & Errors"
Cohesion: 0.08
Nodes (56): AssetListResponse, AssetsGroup, MediaAssetResponse, UploadAssetMultipart, BadGateway, BadRequest, Conflict, Forbidden (+48 more)

### Community 7 - "Web Personas & Token Client"
Cohesion: 0.07
Nodes (59): CreatePersonaInput, UpdatePersonaInput, useActiveSession(), useAssets(), useCreateSession(), useDeleteAsset(), useDeletePersona(), usePersonas() (+51 more)

### Community 8 - "API Orchestrator Config"
Cohesion: 0.08
Nodes (51): ActiveSessionConflictError, InstanceNotFoundError, InstanceStateError, StoreError, WebhookVerificationError, OrchestratorEventBus, OrchestratorEventBusShape, assertSessionControllable() (+43 more)

### Community 9 - "numpy"
Cohesion: 0.07
Nodes (14): AudioChunkIn, AudioChunkOut, AudioSessionConfig, VoicePipeline, VoiceSession, _rbj_peaking_sos(), resample_audio_hq(), resample_audio_linear() (+6 more)

### Community 10 - "Web Studio View Layout"
Cohesion: 0.09
Nodes (24): handleSubmit(), handleUploadAudio(), handleUploadPhoto(), StudioView(), createCaptureRecord(), handleApplyPrompt(), handleCaptureOutputSnapshot(), handlePickStyleSuggestion() (+16 more)

### Community 11 - "Web Realtime Media & SDP"
Cohesion: 0.06
Nodes (10): applyLowLatencyVideoHint(), applyOutboundVideoConstraints(), computeRms(), preferH264OnTransceiver(), preferLowLatencyOpusInSdp(), RealtimeSessionCallbacks, RealtimeSessionClient, toRtcIceServers() (+2 more)

### Community 12 - "API System & Auth Services"
Cohesion: 0.06
Nodes (41): Api, OrchestratorConfig, EngineClient, AssetRepository, PersonaRecord, PersonaRepository, UsageRepository, PersonasHandlers (+33 more)

### Community 13 - "gst_peer.py"
Cohesion: 0.05
Nodes (12): FrameFlags, _Yuv420Frame, VideoFrameIn, VideoGateEvent, _configure_and_seed_compile_cache(), _configure_compile_cache_env(), _pack_and_upload_compile_cache(), _as_finite_float() (+4 more)

### Community 14 - "API Database Schema"
Cohesion: 0.10
Nodes (31): engineSession, engineSigningKey, mediaAsset, persona, providerMachineStats, warmPoolInstance, account, jwks (+23 more)

### Community 15 - "_patch_joyai_compile_and_warmup"
Cohesion: 0.21
Nodes (7): _patch_joyai_compile_and_warmup(), _convert_conv3d_channels_last(), _maybe_setup_decode(), _maybe_setup_encode(), _maybe_setup_encode_dynamic(), _save_orig_encode(), _wrapped_warmup_full()

### Community 16 - "webrtc/manager.py"
Cohesion: 0.04
Nodes (30): LifecycleState, AudioStartConfig, BootstrapStatus, ConfigUpdateResponse, HealthResponse, ReadyResponse, SessionConfigPatch, SessionStatusResponse (+22 more)

### Community 17 - "Engine FakeTensor Test Helpers"
Cohesion: 0.05
Nodes (14): _FakeTensor, _install_fake_xvideo_modules(), __call__(), __init__(), sample(), _PyTorch291Sim, __init__(), test_pytorch_291_concurrent_capture_and_rng_across_modalities() (+6 more)

### Community 18 - "Web Character Dialog UI"
Cohesion: 0.18
Nodes (21): ALLOWED_AUDIO_TYPES, ALLOWED_IMAGE_TYPES, CharacterDialog(), CharactersView(), handleToggleVoicePreview(), stopAudioPreview(), Alert(), AlertDescription() (+13 more)

### Community 19 - "studio-stage.tsx"
Cohesion: 0.17
Nodes (25): MediaDeviceSplitButton(), StudioStage(), StudioViewLayout, formatTimer(), getSessionReadyMessage(), getStageStatusBadge(), isSessionProvisioningOrWarming(), StageStatusBadge (+17 more)

### Community 20 - "Any"
Cohesion: 0.15
Nodes (11): _block_uses_gelu_tanh(), _embed_time_only(), _find_mlp_up_down_and_act(), load_prequantized_fp8_dit(), _load_pth_dit_low_ram(), _patch_dit_hot_loops(), _fast_block_forward(), _fast_transformer_forward() (+3 more)

### Community 21 - "API Package Dependencies"
Cohesion: 0.06
Nodes (41): dependencies, @aws-sdk/client-s3@^3.1175.0, @aws-sdk/s3-request-presigner@^3.1175.0, better-auth@^1.7.27, drizzle-orm@1.0.0-rc.6, effect@^4.1.5, @effect/platform-node@^4.1.5, @effect/sql-pg@^4.1.5 (+33 more)

### Community 22 - "test_gating.py"
Cohesion: 0.13
Nodes (7): _chunk_for_frames(), test_seedvc_push_audio_resyncs_pts_across_dropped_chunks(), _fake_process(), test_seedvc_record_infer_latency_aggregates_15_blocks(), test_silero_vad_hysteresis_and_hangover_prevent_chatter(), test_silero_vad_lookahead_window_keeps_speech_active_across_emission(), test_silero_vad_zero_threshold_bypasses_scorer()

### Community 23 - "main.py"
Cohesion: 0.13
Nodes (5): configure_engine_logging(), assert_gstreamer_available(), GstRuntime, is_gstreamer_available(), _load_gst_modules()

### Community 24 - "Web Package Dependencies"
Cohesion: 0.05
Nodes (53): nextConfig, dependencies, @base-ui/react@^1.9.0, better-auth@^1.7.27, class-variance-authority@^0.7.1, cn@^0.5.2, effect@^4.1.5, @metamorph/shared@workspace:* (+45 more)

### Community 25 - "EngineSettings"
Cohesion: 0.07
Nodes (8): EngineSettings, _default_video_pipeline(), _default_voice_pipeline(), EngineStreamSession, zero_sync_telemetry(), VideoPipeline, AUDIO_PUSH_CB, VIDEO_PUSH_CB

### Community 26 - "API Geo Macro Regions"
Cohesion: 0.10
Nodes (26): AF_COUNTRIES, APAC_COUNTRIES, countryToMacroRegion(), EU_COUNTRIES, expandPreferredRegions(), extractClientCountry(), GEO_COUNTRY_HEADERS, INVALID_COUNTRY_CODES (+18 more)

### Community 27 - "engine-py/session: assets"
Cohesion: 0.11
Nodes (8): AssetLoader, test_base_asset_loader_blocks_ssrf_redirects_and_bad_content_length(), test_base_asset_loader_caps_streaming_body_without_content_length(), test_base_asset_loader_enforces_allowlist_and_limits(), test_base_asset_loader_fetches_and_decodes_base64(), test_base_asset_loader_resolve_bytes(), test_voice_asset_loader_decodes_and_resamples(), StaticAssetTransport

### Community 28 - "engine-py/voice: accel"
Cohesion: 0.08
Nodes (16): cuda_graph_capture_guard(), cuda_rng_guard(), _patch_vae_rng_guard(), _guarded_sample(), compute_needed_hift_mel_frames(), _is_real_hift_generator(), _is_real_seedvc_model(), patch_hift_generator() (+8 more)

### Community 29 - "ndarray"
Cohesion: 0.17
Nodes (3): _sosfilt_stateful(), StudioVocalChain, test_studio_vocal_chain_chunk_continuity_hpf_deesser_and_limiter()

### Community 30 - "web/app: layout"
Cohesion: 0.16
Nodes (18): CharactersPage(), AppLayout(), StudioPage(), Home(), GoogleButton(), handleGoogleSignIn(), GoogleButtonProps, HomeAuthView() (+10 more)

### Community 31 - "engine-py/voice: accel"
Cohesion: 0.12
Nodes (11): no_inference_mode(), _BaseCudaGraphCache, CfmGraphCache, _run_step_graph(), HiftGraphCache, LavaSRGraphCache, solve_euler_fast(), XlsrGraphCache (+3 more)

### Community 33 - "mint_jwt"
Cohesion: 0.19
Nodes (11): create_mock_engine_app(), _better_auth_token(), _jwks_app(), test_datachannel_auth_refresh_extends_expiry_past_initial_ttl(), test_http_auth_binds_first_user_when_user_id_unset(), test_http_auth_enforces_eddsa_claims_and_modalities(), test_http_auth_via_jwks(), test_no_verification_key_configured_rejects_tokens() (+3 more)

### Community 35 - "enhancer.py"
Cohesion: 0.13
Nodes (5): _configure_lr_refiner(), _invoke_enhance(), LavaSREnhancer, _bwe_eager(), _pad_to_multiple_1d()

### Community 36 - "engine-py/voice: seedvc"
Cohesion: 0.06
Nodes (23): configure_torch_cuda_backends(), fast_length_regulate(), fold_all_weight_norms(), ensure_lavasr_importable(), _make_shim_module(), _cast_state_to_float32(), _ensure_dac_importable(), _file_size_or_none() (+15 more)

### Community 37 - "FakePeerConnection"
Cohesion: 0.07
Nodes (4): FakeDataChannel, FakePeerConnection, FakeSender, FakeTrack

### Community 38 - "packages/shared-ts: engine schemas"
Cohesion: 0.07
Nodes (27): EngineControlClientAuthRefreshMessage, EngineControlClientNetworkStatsMessage, EngineControlClientPingMessage, EngineControlClientStopMessage, EngineControlClientTrackStateMessage, EngineControlClientUpdateConfigMessage, EngineControlServerAuthOkMessage, EngineControlServerConfigUpdatedMessage (+19 more)

### Community 39 - "routes/assets.ts"
Cohesion: 0.11
Nodes (22): PayloadTooLarge, CreateMediaAssetInput, MediaAssetRecord, ALLOWED_IMAGE_MIME, AssetContentRoute, AssetsHandlers, decodeAssetKind, formatAssetResponse() (+14 more)

### Community 40 - "engine-py/voice: seedvc"
Cohesion: 0.10
Nodes (3): LightVocalPolish, SeedVCVoicePipeline, SeedVCVoiceSession

### Community 41 - "engine-py/webrtc: gst peer"
Cohesion: 0.12
Nodes (13): apply_opus_ptime_to_sdp(), embed_ice_candidates_in_sdp(), format_stun_uri(), format_turn_uri(), _on_answer_created(), _on_local_set(), _on_remote_set(), _on_answer_created() (+5 more)

### Community 42 - "tests/video: test pipeline"
Cohesion: 0.08
Nodes (7): test_video_accel_frame0_streaming_and_partial_aware_inflight_accounting(), __add__(), __mul__(), _op(), __radd__(), __rmul__(), __sub__()

### Community 43 - "engine-py/server: lifecycle"
Cohesion: 0.06
Nodes (4): InstanceLifecycleManager, health(), ready(), _graph_runner_for_chunk()

### Community 44 - "engine-py/server: log forwarder"
Cohesion: 0.12
Nodes (5): run(), EngineLogForwarder, sign_log_batch(), test_log_forwarder_signs_and_ships_raw_lines_without_stripping(), _handler()

### Community 46 - "apps/infra: tsconfig"
Cohesion: 0.08
Nodes (25): compilerOptions, alwaysStrict, declaration, experimentalDecorators, inlineSourceMap, inlineSources, isolatedModules, lib (+17 more)

### Community 47 - "Root: package"
Cohesion: 0.11
Nodes (24): description, devDependencies, @effect/language-service@^0.87.5, @effect/tsgo@0.73.4, oxfmt@^0.79.0, oxlint@1.94.0, oxlint-tsgolint@7.0.2008, turbo@^2.11.13 (+16 more)

### Community 48 - "engine-py/webrtc: manager"
Cohesion: 0.06
Nodes (15): AuthError, JWTAuthenticator, JWTClaims, require_http_auth(), LifecycleConflictError, NetworkFeedback, _ActivePeer, WebRtcSessionController (+7 more)

### Community 49 - "engine-py/video: accel"
Cohesion: 0.13
Nodes (16): _patch_streaming_session(), _cleanup_critical_event(), _decode_worker_prioritized(), _denoise_chunk_graph_deferred(), _dit_worker_deferred(), _encode_streaming_prompt(), _frames_to_tensor(), _get_critical_event() (+8 more)

### Community 51 - "PeerCallbacks"
Cohesion: 0.12
Nodes (5): _probe_gst_element(), probe_nvdec_h264(), probe_nvenc_h264(), PeerCallbacks, _default_transport_factory()

### Community 52 - "engine-py/scripts: prepare voice models"
Cohesion: 0.14
Nodes (8): _convert_state_dict(), main(), optimize_dit_checkpoint(), prepare_voice_models(), prune_xlsr(), main(), quantize_dit_state_dict(), _strip_known_prefixes()

### Community 53 - "apps/web: components"
Cohesion: 0.09
Nodes (21): aliases, components, hooks, lib, ui, utils, iconLibrary, menuAccent (+13 more)

### Community 54 - "studio-view.tsx"
Cohesion: 0.09
Nodes (41): CharacterDialogProps, MobileStudioView(), handleShareOrSaveCapture(), MobileStudioViewProps, NativeModalSheet(), STUDIO_MODE_DESCRIPTIONS, StudioConfigState, StudioControls() (+33 more)

### Community 55 - "engine-py/webrtc: abr"
Cohesion: 0.14
Nodes (6): extract_gst_stats_entries(), _collect_field(), _collect_inner(), _to_plain_stat_value(), _on_stats(), test_extract_gst_stats_entries_detaches_glib_enums_and_objects()

### Community 56 - ".github/workflows: engine docker"
Cohesion: 0.10
Nodes (21): with, build-args, cache-dependency-glob, cache-from, cache-to, context, enable-cache, fetch-depth (+13 more)

### Community 58 - "services/auth.ts"
Cohesion: 0.15
Nodes (14): auth, AuthConfig, AuthInstance, AuthSession, createAuth(), createDrizzleDatabase(), isCrossSiteHttps(), pool (+6 more)

### Community 59 - "tests/video: test upscaler"
Cohesion: 0.22
Nodes (6): SpanVideoUpscaler, _install_fake_modules(), _make_identity_span_state_dict(), test_span_upscaler_calibration_probe_and_upscale_pipeline(), test_span_upscaler_falls_back_to_bicubic_on_failed_probe(), test_span_upscaler_rejects_emulated_bf16_and_uses_nhwc_channels_last()

### Community 60 - "Root: package"
Cohesion: 0.11
Nodes (19): scripts, build, dev, fallow, fallow:audit, format, format:check, format:py (+11 more)

### Community 61 - "engine-py/tests: test cuda guard"
Cohesion: 0.16
Nodes (8): _CudaGraphCaptureRWLock, test_rw_lock_allows_concurrent_readers(), test_rw_lock_reader_reentrancy_does_not_deadlock_with_waiting_writer(), test_rw_lock_writer_waits_for_readers_and_blocks_new_readers(), _reader1(), _reader2(), _record(), _writer()

### Community 62 - "test_signaling_and_control.py"
Cohesion: 0.12
Nodes (8): OfferMediaInfo, parse_offer_sdp_codecs(), test_assert_gstreamer_available_reports_missing_elements_and_version(), test_load_gst_modules_imports_gi_repository_namespaces_via_meta_path(), test_low_latency_engine_settings_defaults(), test_parse_offer_sdp_codecs_handles_bundle_only_port_zero(), test_parse_offer_sdp_codecs_prefers_h264_constrained_baseline_and_preserves_order(), test_webrtc_ice_candidate_and_disconnect_transitions_to_grace()

### Community 64 - "api/orchestrator: engine client"
Cohesion: 0.18
Nodes (16): decodeConfigUpdate, decodeJsonResponse(), decodeReady, decodeShutdown, decodeStatus, decodeWebRtcAnswer, decodeWebRtcIceRestart, decodeWebRtcOk (+8 more)

### Community 65 - "tests/webrtc: test gst loopback"
Cohesion: 0.13
Nodes (3): test_gst_webrtc_end_to_end_h264_opus_datachannel_loopback(), _on_offer_pad(), _record_rtp_ssrc()

### Community 66 - "Root: turbo"
Cohesion: 0.12
Nodes (16): dependsOn, outputs, cache, persistent, futureFlags, experimentalPythonWorkspaces, dependsOn, $schema (+8 more)

### Community 69 - "voice/test_pipeline.py"
Cohesion: 0.05
Nodes (11): prepare_reference_audio(), _ensure_librosa_importable(), _slaney_mel_filterbank(), test_lavasr_enhancer_denoise_reference_and_upscale_handles_istft_tail_drop(), test_light_vocal_polish_chunk_continuity_hpf_transparency_and_limiter(), test_prepare_reference_audio_trims_silence_removes_dc_and_normalizes(), test_prepare_voice_models_bakes_lavasr_snapshot(), test_seedvc_librosa_mel_shim_overrides_installed_librosa() (+3 more)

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
Cohesion: 0.16
Nodes (4): AbrDecision, AdaptiveBitrateController, compute_opus_fec_loss_pct(), test_adaptive_bitrate_aimd_drops_fast_and_recovers_gradually()

### Community 74 - "tests/video: test upscaler"
Cohesion: 0.18
Nodes (6): _conv2d_np(), _FakeConv2d, _FakeSiLU, _interpolate(), _resize_np(), test_span_forward_normalizes_input_without_denormalizing_output()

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

### Community 82 - "build_engine_test_settings"
Cohesion: 0.19
Nodes (5): build_engine_test_settings(), test_ready_webhook_retries_after_transient_5xx_and_delivers(), test_datachannel_network_stats_drives_encoder_abr_and_opus_fec(), test_http_ice_restart_renegotiates_existing_peer_and_rejects_stale_peer(), test_parse_webrtc_stats_entries_handles_rtcp_rr_and_fixed_point_ntp()

### Community 83 - ".github/workflows: engine docker"
Cohesion: 0.18
Nodes (10): concurrency, cancel-in-progress, group, jobs, test, name, permissions, contents (+2 more)

### Community 84 - "engine-tokens.ts"
Cohesion: 0.16
Nodes (12): decryptPrivateKeyPem(), deriveAesKey(), encryptPrivateKeyPem(), EngineJwtClaims, EngineTokenError, EngineTokenServiceShape, generateEd25519KeyMaterial, KEY_ENCRYPTION_INFO (+4 more)

### Community 85 - "set_if_property"
Cohesion: 0.13
Nodes (5): extract_i420_from_sample(), make_i420_gst_buffer(), set_enum_property_any(), set_if_property(), update_encoder_bitrate()

### Community 86 - "sizing.ts"
Cohesion: 0.20
Nodes (8): defaultOrchestratorConfig, OrchestratorConfigShape, buildEngineEnv(), BuildEngineEnvInput, ResolveHardwareInput, resolveHardwareProfile(), FakeChildProcess, makeRequest()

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
Cohesion: 0.17
Nodes (7): Field(), FieldLabel(), FieldSeparator(), fieldVariants, Label(), Separator(), cn

### Community 97 - "_ensure_video_models_downloaded"
Cohesion: 0.23
Nodes (7): _dir_has_files(), _ensure_video_models_downloaded(), _dl_joy(), _dl_mimo(), _read_compile_mode_marker(), _resolve_video_compile_mode(), _snapshot_download_compat()

### Community 98 - ".github/workflows: engine docker"
Cohesion: 0.29
Nodes (7): env, if, name, needs, runs-on, IMAGE_REPO, build-and-deploy

### Community 99 - ".github/workflows: engine docker"
Cohesion: 0.29
Nodes (7): on, pull_request, push, paths, branches, paths, tags

### Community 100 - "Root: .oxfmtrc"
Cohesion: 0.29
Nodes (6): ignorePatterns, overrides, $schema, sortImports, sortTailwindcss, functions

### Community 101 - "packages/shared-ts: engine schemas"
Cohesion: 0.18
Nodes (11): MintedIceServers, SessionConnectionInfo, SessionIceServersResponse, SessionConnectionMode, EngineControlClientMessage, EngineControlServerMessage, IceServerConfig, WebRtcAnswerResponse (+3 more)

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
Cohesion: 0.18
Nodes (4): _FakeDevice, _make_fake_torch(), _isfinite(), _pad()

### Community 107 - "install_joyai_runtime_hooks"
Cohesion: 0.18
Nodes (3): install_joyai_runtime_hooks(), _patch_fp8_gelu_fusion(), _patch_sgl_fused_ops()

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

### Community 113 - "JoyAIVideoSession"
Cohesion: 0.16
Nodes (3): _CpuI420Chunk, JoyAIVideoSession, test_joyai_inflight_cap_and_split_chunk_flags()

### Community 114 - "Docs WebRTC & A/V Sync"
Cohesion: 0.50
Nodes (4): EngineAVSyncAligner, WebRTC DataChannel Control Protocol, GStreamer WebRTC & A/V Sync (webrtc/), @metamorph/shared

### Community 116 - ".prepare"
Cohesion: 0.12
Nodes (4): default_vendor_dir(), _prepare_video_assets(), _configure_gpu_joyomni_env(), _PreparedVideoAssets

### Community 131 - "_capture_hoisted_txt"
Cohesion: 0.36
Nodes (6): _capture_hoisted_txt(), run_commit(), run_denoise(), run_denoise_phase(), run_store(), run_store_commit_phase()

### Community 136 - "_patch_pipeline_latent_stats"
Cohesion: 0.60
Nodes (4): _patch_pipeline_latent_stats(), _denormalize_latents(), _get_stats(), _normalize_latents()

### Community 138 - "domain.ts"
Cohesion: 0.25
Nodes (7): SessionConfigUpdatedEvent, SessionFailedEvent, SessionReadyEvent, SessionStatusEvent, SessionStoppedEvent, EngineConfigUpdateResponse, EngineSessionStatusResponse

### Community 140 - "_patch_graph_runner"
Cohesion: 0.47
Nodes (4): _patch_graph_runner(), _detach_pub_alias(), _seed_from_cache(), _seed_prev1_only()

## Knowledge Gaps
- **36 isolated node(s):** `metamorph`, `metamorph-engine`, `RFC-8489`, `EngineAVSyncAligner`, `Engine Lifecycle Webhook Endpoint` (+31 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1284 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **41 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `EngineSettings` connect `EngineSettings` to `VideoSessionConfig`, `_testing.py`, `numpy`, `gst_peer.py`, `webrtc/manager.py`, `Engine FakeTensor Test Helpers`, `main.py`, `engine-py/session: assets`, `mint_jwt`, `engine-py/voice: seedvc`, `engine-py/voice: seedvc`, `engine-py/server: lifecycle`, `engine-py/webrtc: gst peer`, `engine-py/webrtc: manager`, `FakeWebRtcPeerTransport`, `PeerCallbacks`, `test_signaling_and_control.py`, `tests/webrtc: test gst loopback`, `VideoSession`, `build_engine_test_settings`, `.prepare`, `test_gst_webrtc_chrome_rtx_offer_announces_nonzero_primary_ssrc`?**
  _High betweenness centrality (0.056) - this node is a cross-community bridge._
- **Are the 32 inferred relationships involving `EngineSettings` (e.g. with `create_app()` and `JWTAuthenticator`) actually correct?**
  _`EngineSettings` has 32 INFERRED edges - model-reasoned connections that need verification._
- **What connects `metamorph`, `metamorph-engine`, `RFC-8489` to the rest of the system?**
  _36 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `test_lifecycle.py` be split into smaller, more focused modules?**
  _Cohesion score 0.14761904761904762 - nodes in this community are weakly interconnected._
- **Why does `EngineStreamSession` connect `EngineSettings` to `VideoSessionConfig`, `Engine Media Track Session`, `numpy`, `gst_peer.py`, `webrtc/manager.py`, `VideoSession`, `.hot_swap`, `VideoFrameOut`?**
  _High betweenness centrality (0.016) - this node is a cross-community bridge._
- **Are the 11 inferred relationships involving `GstWebRtcPeerTransport` (e.g. with `EngineSettings` and `FrameFlags`) actually correct?**
  _`GstWebRtcPeerTransport` has 11 INFERRED edges - model-reasoned connections that need verification._
- **Should `vastai.ts` be split into smaller, more focused modules?**
  _Cohesion score 0.061057692307692306 - nodes in this community are weakly interconnected._