# Graph Report - metamorph  (2027-01-01)

## Corpus Check
- 279 files · ~156,909 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 24 file(s) not represented in the graph (top: (none) 12, .hbs 5, .example 2)

## Summary
- 3122 nodes · 7458 edges · 147 communities (111 shown, 36 thin omitted)
- Extraction: 91% EXTRACTED · 9% INFERRED · 0% AMBIGUOUS · INFERRED: 666 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `2850ca95`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- server.ts
- ref_effect
- video/accel/__init__.py
- test_av_sync.py
- app-stage.ts
- RealtimeSessionClient
- VideoSessionConfig
- EngineSettings
- api-client.ts
- Modality
- no_inference_mode
- vastai.ts
- engine-client.ts
- _patch_joyai_compile_and_warmup
- EngineStreamSession
- orchestrator/lifecycle.ts
- Web Package Dependencies
- API Package Dependencies
- test_gating.py
- FakePeerConnection
- character-dialog.tsx
- assets.py
- pipeline.py
- numpy
- WebRtcSessionController
- _testing.py
- LavaSREnhancer
- joyai.py
- mint_jwt
- session-engine-client.ts
- engine-schemas.ts
- geo.ts
- test_signaling_and_control.py
- codecs.py
- studio-stage.tsx
- engine-py/server: log forwarder
- InstanceLifecycleManager
- EngineSettings
- engine-py/webrtc: gst peer
- test_lifecycle.py
- scripts
- apps/infra: tsconfig
- build_video_test_settings
- WebRtcPeerTransport
- tests/video: test pipeline
- mobile-studio-view.tsx
- Root: package
- VideoFrameOut
- get_session_status
- StudioView
- gst_peer.py
- _patch_streaming_session
- test_cuda_graph_capture_replays_once_so_first_call_returns_computed_output
- importlib
- TrackLatencyTracker
- audio-processor.ts
- VideoSession
- apps/web: components
- protocol.py
- engine-py/webrtc: gst peer
- .github/workflows: engine docker
- seedvc/loader.py
- JWTClaims
- webrtc/manager.py
- EngineSessionManager
- test_lavasr_enhancer_direct_48k_bwe_configures_fast_lr_merge_and_handles_tail_drop
- field.tsx
- _probe_gst_element
- AudioLevelMeters
- EngineAVSyncAligner
- test_gst_webrtc_end_to_end_h264_opus_datachannel_loopback
- _CudaGraphCaptureRWLock
- LifecycleState
- Root: turbo
- storage.ts
- AdaptiveBitrateController
- build_engine_test_settings
- test_gst_webrtc_chrome_rtx_offer_announces_nonzero_primary_ssrc
- Root: .oxlintrc
- packages/shared-ts
- FakeSender
- _install_fake_xvideo_modules
- .load_and_warmup
- test_bt709_egress_packing_roundtrips_skin_and_foliage_colors
- main.py
- turbo/generators: config
- extract_i420_from_sample
- Root: tsconfig.base
- _FakeTensor
- _PyTorch291Sim
- parse_offer_sdp_codecs
- docs: AGENTS
- test_seedvc_shims_set_valid_module_specs_for_find_spec
- FakeMediaStream
- .handle_async_request
- .github/workflows: engine docker
- docs: engine
- scripts
- packages/shared-ts: tsconfig.build
- docs: api
- lifespan
- AudioChunkOut
- .resolved_vendor_dir
- test_normalize_xlsr_wave_applies_cold_silence_variance_floor
- apps/infra: README
- Docs Web & Tooling Guide
- apps/web: tsconfig
- Root: docker compose
- clearMotionDegradationHint
- .github/workflows: engine docker
- apps/api: tsconfig.build
- .github/workflows: engine docker
- .github/workflows: engine docker
- Root: .oxfmtrc
- packages/shared-ts: tsconfig
- apps/api: tsconfig
- _create_dual_app
- ._make_cuda_ns
- test_prepare_voice_models_bakes_lavasr_snapshot
- apps/web: tsconfig
- Docs Media & Video Architecture
- docs: api
- .github/workflows: engine docker
- Root: pnpm workspace
- _frames_to_tensor
- MonkeyPatch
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
1. `EngineSettings` - 68 edges
2. `RealtimeSessionClient` - 55 edges
3. `GstWebRtcPeerTransport` - 52 edges
4. `WebRtcSessionController` - 46 edges
5. `StudioView()` - 45 edges
6. `EngineStreamSession` - 39 edges
7. `EngineSessionManager` - 38 edges
8. `_FakeTensor` - 36 edges
9. `InstanceLifecycleManager` - 35 edges
10. `VideoFrameOut` - 35 edges

## Surprising Connections (you probably didn't know these)
- `@metamorph/web` --implements--> `Expo Dark System`  [INFERRED]
  docs/web.md → DESIGN.md
- `RealtimeSessionClient` --references--> `Modality`  [EXTRACTED]
  apps/web/src/lib/media/session-engine-client.ts → packages/shared-ts/src/engine-schemas.ts
- `StudioContextValue` --references--> `OrchestratedSessionStatus`  [EXTRACTED]
  apps/web/src/components/studio/studio-context.tsx → packages/shared-ts/src/domain.ts
- `ResolveHardwareInput` --references--> `Modality`  [EXTRACTED]
  apps/api/src/orchestrator/sizing.ts → packages/shared-ts/src/engine-schemas.ts
- `ProvisionRequest` --references--> `Modality`  [EXTRACTED]
  apps/api/src/orchestrator/provider.ts → packages/shared-ts/src/engine-schemas.ts

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **AWS CDK API Infrastructure Stacks** — apps_infra_readme_infra, apps_infra_readme_network_stack, apps_infra_readme_storage_stack, apps_infra_readme_database_stack, apps_infra_readme_compute_stack [EXTRACTED 1.00]
- **EdDSA JWKS Authentication Contract** — docs_engine_token_service, docs_engine_jwt_jwks_contract, docs_engine_jwt_authenticator, docs_engine_http_routes, docs_engine_webrtc_signaling [EXTRACTED 1.00]
- **Unified WebRTC A/V Media & Sync Flow** — docs_engine_voice_module, docs_engine_video_module, docs_engine_av_sync_aligner, docs_engine_webrtc_module, docs_engine_webrtc_signaling [EXTRACTED 1.00]
- **Polyglot Monorepo Tooling Stack** — docs_monorepo_turborepo, agents_pnpm, agents_uv, docs_tooling_oxfmt, docs_tooling_oxlint, docs_tooling_tsc, docs_tooling_ruff, docs_tooling_ty [EXTRACTED 1.00]
- **Real-Time WebRTC Signaling, Auth & TURN Flow** — docs_api_sessions_endpoints, docs_api_engine_token_service, docs_api_turn_service, docs_monorepo_coturn, docs_engine_jwt_authenticator, docs_engine_webrtc_module [EXTRACTED 1.00]

## Communities (147 total, 36 thin omitted)

### Community 0 - "server.ts"
Cohesion: 0.05
Nodes (44): AuthConfig, AuthInstance, AuthSession, auth, createAuth(), createDrizzleDatabase(), isCrossSiteHttps(), pool (+36 more)

### Community 1 - "ref_effect"
Cohesion: 0.07
Nodes (71): AssetsGroup, UploadAssetMultipart, BadGateway, BadRequest, Conflict, Forbidden, NotFound, PayloadTooLarge (+63 more)

### Community 2 - "video/accel/__init__.py"
Cohesion: 0.05
Nodes (29): cuda_graph_capture_guard(), cuda_rng_guard(), _block_uses_gelu_tanh(), _embed_time_only(), _patch_dit_hot_loops(), _fast_block_forward(), _fast_transformer_forward(), _CpuI420Chunk (+21 more)

### Community 3 - "test_av_sync.py"
Cohesion: 0.14
Nodes (7): make_i420_frame(), _FakeClock, test_audio_slice_ms_20_override_preserves_20ms_slices(), test_dual_track_holds_faster_video_to_match_slower_audio(), test_single_track_video_8_frame_chunk_paces_smoothly_without_tail_burst(), test_single_track_video_has_zero_cross_track_hold(), test_single_track_voice_has_no_double_pacing_or_carryover()

### Community 4 - "app-stage.ts"
Cohesion: 0.06
Nodes (52): app, env, AppStage, AppStageProps, CLOUDFRONT_ORIGIN_PREFIX_LISTS, ComputeStack, ComputeStackProps, config (+44 more)

### Community 5 - "RealtimeSessionClient"
Cohesion: 0.10
Nodes (8): preferLowLatencyOpusInSdp(), RealtimeSessionCallbacks, RealtimeSessionClient, AudioStartConfig, BootstrapStatus, EngineControlClientMessage, EngineControlServerMessage, VideoStartConfig

### Community 6 - "VideoSessionConfig"
Cohesion: 0.17
Nodes (4): VideoSessionConfig, SimulatedVideoPipeline, SimulatedVideoSession, test_simulated_video_chunk_buffering_and_i420_flags()

### Community 7 - "EngineSettings"
Cohesion: 0.08
Nodes (3): EngineSettings, _default_video_pipeline(), JoyAIVideoPipeline

### Community 8 - "api-client.ts"
Cohesion: 0.11
Nodes (37): useActiveSession(), useCreatePersona(), useCreateSession(), useDeletePersona(), usePersonas(), useSessionEngineStatus(), useStopSession(), useUpdatePersona() (+29 more)

### Community 9 - "Modality"
Cohesion: 0.06
Nodes (52): engineSession, engineSigningKey, mediaAsset, persona, providerMachineStats, warmPoolInstance, account, session (+44 more)

### Community 10 - "no_inference_mode"
Cohesion: 0.12
Nodes (12): no_inference_mode(), _capture_hoisted_txt(), run_commit(), run_denoise(), run_denoise_phase(), run_store(), run_store_commit_phase(), _run_step_graph() (+4 more)

### Community 11 - "vastai.ts"
Cohesion: 0.06
Nodes (50): ProviderUnavailableError, CacheUrlResolver, decodeProviderJson, GpuProvider, makeProviderRegistry(), mapProviderHttpError(), normalizeGpuCacheSlug(), ProviderInstanceStatus (+42 more)

### Community 12 - "engine-client.ts"
Cohesion: 0.10
Nodes (28): decodeConfigUpdate, decodeJsonResponse(), decodeReady, decodeShutdown, decodeStatus, decodeWebRtcAnswer, decodeWebRtcIceRestart, decodeWebRtcOk (+20 more)

### Community 13 - "_patch_joyai_compile_and_warmup"
Cohesion: 0.11
Nodes (9): _apply_scheduler_shift(), _patch_joyai_compile_and_warmup(), _convert_conv3d_channels_last(), _maybe_setup_decode(), _maybe_setup_encode(), _maybe_setup_encode_dynamic(), _save_orig_encode(), _wrapped_warmup_full() (+1 more)

### Community 14 - "EngineStreamSession"
Cohesion: 0.11
Nodes (4): SyncTelemetry, EngineStreamSession, _emit_cb(), _poll_thread()

### Community 15 - "orchestrator/lifecycle.ts"
Cohesion: 0.06
Nodes (72): OrchestratorConfigShape, ActiveSessionConflictError, InstanceNotFoundError, InstanceStateError, NoCapacityError, StoreError, WebhookVerificationError, decodeSessionEvent (+64 more)

### Community 16 - "Web Package Dependencies"
Cohesion: 0.07
Nodes (38): dependencies, @base-ui/react@^1.9.0, better-auth@^1.7.27, class-variance-authority@^0.7.1, effect@^4.1.5, @metamorph/shared@workspace:*, next@16.4.6, @phosphor-icons/react@^2.1.10 (+30 more)

### Community 17 - "API Package Dependencies"
Cohesion: 0.06
Nodes (41): dependencies, @aws-sdk/client-s3@^3.1175.0, @aws-sdk/s3-request-presigner@^3.1175.0, better-auth@^1.7.27, drizzle-orm@1.0.0-rc.6, effect@^4.1.5, @effect/platform-node@^4.1.5, @effect/sql-pg@^4.1.5 (+33 more)

### Community 18 - "test_gating.py"
Cohesion: 0.06
Nodes (11): SileroStreamingVad, _chunk_for_frames(), test_seedvc_push_audio_feeds_vad_incrementally_and_resets_on_pts_jump(), _fake_process(), test_seedvc_record_infer_latency_aggregates_15_blocks(), test_silero_vad_fifo_slices_exact_512_sample_frames(), test_silero_vad_hysteresis_and_hangover_prevent_chatter(), test_silero_vad_incremental_feed_and_evaluate_matches_batch_is_speech_16k() (+3 more)

### Community 19 - "FakePeerConnection"
Cohesion: 0.09
Nodes (3): FakeDataChannel, FakePeerConnection, FakeTrack

### Community 20 - "character-dialog.tsx"
Cohesion: 0.11
Nodes (40): Home(), HomeAuthView(), ALLOWED_AUDIO_TYPES, ALLOWED_IMAGE_TYPES, CharacterDialog(), CharacterDialogProps, CharactersView(), handleToggleVoicePreview() (+32 more)

### Community 21 - "assets.py"
Cohesion: 0.09
Nodes (10): AssetError, AssetLoader, _decode_audio_sync(), _decode_image_sync(), _decode_wav_bytes_stdlib(), test_base_asset_loader_blocks_ssrf_redirects_and_bad_content_length(), test_base_asset_loader_caps_streaming_body_without_content_length(), test_base_asset_loader_enforces_allowlist_and_limits() (+2 more)

### Community 22 - "pipeline.py"
Cohesion: 0.03
Nodes (34): FrameFlags, _default_voice_pipeline(), AudioChunkIn, AudioSessionConfig, VoicePipeline, VoiceSession, LightVocalPolish, SimulatedVoicePipeline (+26 more)

### Community 23 - "numpy"
Cohesion: 0.10
Nodes (10): prepare_reference_audio(), _rbj_highpass_sos(), resample_audio_hq(), resample_audio_linear(), soft_limit_audio(), _sosfilt_stateful(), _as_finite_float(), test_light_vocal_polish_chunk_continuity_hpf_transparency_and_limiter() (+2 more)

### Community 24 - "WebRtcSessionController"
Cohesion: 0.10
Nodes (8): _ActivePeer, _on_control_message(), _on_control_open(), _on_disconnected(), _supersede(), _poll_stats(), _watchdog(), _heartbeat()

### Community 25 - "_testing.py"
Cohesion: 0.06
Nodes (17): get_settings(), create_app(), test_dual_modality_webrtc_streaming_and_hotswap(), test_video_asset_loader_decodes_url_and_base64(), test_oversized_base64_audio_upload_returns_422(), test_voice_asset_loader_decodes_and_resamples(), test_voice_pod_streams_and_emits_speech_active_over_datachannel(), test_voice_session_uses_locked_seedvc_defaults() (+9 more)

### Community 26 - "LavaSREnhancer"
Cohesion: 0.14
Nodes (5): _configure_lr_refiner(), ensure_lavasr_importable(), _make_shim_module(), _pad_to_multiple_1d(), _resolve_bwe_dir()

### Community 27 - "joyai.py"
Cohesion: 0.05
Nodes (18): _configure_and_seed_compile_cache(), _configure_compile_cache_env(), _dir_has_files(), _ensure_video_models_downloaded(), _dl_joy(), _dl_mimo(), _pack_and_upload_compile_cache(), _purge_compile_cache() (+10 more)

### Community 28 - "mint_jwt"
Cohesion: 0.19
Nodes (10): _better_auth_token(), _jwks_app(), test_datachannel_auth_refresh_extends_expiry_past_initial_ttl(), test_http_auth_binds_first_user_when_user_id_unset(), test_http_auth_enforces_eddsa_claims_and_modalities(), test_http_auth_via_jwks(), test_no_verification_key_configured_rejects_tokens(), test_webrtc_token_expiry_watchdog_closes_peer() (+2 more)

### Community 29 - "session-engine-client.ts"
Cohesion: 0.16
Nodes (16): extractNetworkStatsSample(), NetworkStatsControlPayload, RxStatsSample, applyOutboundVideoConstraints(), buildCameraConstraints(), CameraConstraintOptions, DEFAULT_CAPTURE_FPS, DEFAULT_CAPTURE_HEIGHT (+8 more)

### Community 30 - "engine-schemas.ts"
Cohesion: 0.07
Nodes (29): EngineControlClientAuthRefreshMessage, EngineControlClientNetworkStatsMessage, EngineControlClientPingMessage, EngineControlClientStopMessage, EngineControlClientTrackStateMessage, EngineControlClientUpdateConfigMessage, EngineControlServerAuthOkMessage, EngineControlServerConfigUpdatedMessage (+21 more)

### Community 31 - "geo.ts"
Cohesion: 0.10
Nodes (27): AF_COUNTRIES, APAC_COUNTRIES, countryToMacroRegion(), EU_COUNTRIES, expandPreferredRegions(), extractClientCountry(), GEO_COUNTRY_HEADERS, INVALID_COUNTRY_CODES (+19 more)

### Community 32 - "test_signaling_and_control.py"
Cohesion: 0.12
Nodes (4): jwks_signer(), jwks_for(), test_load_gst_modules_imports_gi_repository_namespaces_via_meta_path(), test_low_latency_engine_settings_defaults()

### Community 33 - "codecs.py"
Cohesion: 0.11
Nodes (15): create_h264_decoder(), create_video_encoder(), format_stun_uri(), format_turn_uri(), set_enum_property_any(), set_if_property(), update_encoder_bitrate(), attach_audio_egress() (+7 more)

### Community 34 - "studio-stage.tsx"
Cohesion: 0.17
Nodes (25): useAudioLevels(), useStudio(), DesktopVoiceMeters(), MediaDeviceSplitButton(), StudioStage(), formatTimer(), getSessionReadyMessage(), getStageStatusBadge() (+17 more)

### Community 35 - "engine-py/server: log forwarder"
Cohesion: 0.12
Nodes (5): run(), EngineLogForwarder, sign_log_batch(), test_log_forwarder_signs_and_ships_raw_lines_without_stripping(), _handler()

### Community 37 - "EngineSettings"
Cohesion: 0.08
Nodes (4): PeerCallbacks, _default_transport_factory(), FakeWebRtcHub, FakeWebRtcPeerTransport

### Community 39 - "test_lifecycle.py"
Cohesion: 0.16
Nodes (7): test_async_startup_failure_triggers_shutdown_webhook(), test_async_startup_serves_health_and_503_ready_while_warming(), test_disconnect_grace_timeout_and_reconnect_cancellation(), test_explicit_http_shutdown_triggers_teardown(), test_readiness_and_startup_idle_shutdown_fires_signed_webhook(), test_single_user_takeover_closes_stale_peer_without_disconnect_countdown(), WebhookRecorder

### Community 40 - "scripts"
Cohesion: 0.11
Nodes (19): scripts, build, dev, fallow, fallow:audit, format, format:check, format:py (+11 more)

### Community 41 - "apps/infra: tsconfig"
Cohesion: 0.08
Nodes (25): compilerOptions, alwaysStrict, declaration, experimentalDecorators, inlineSourceMap, inlineSources, isolatedModules, lib (+17 more)

### Community 42 - "build_video_test_settings"
Cohesion: 0.27
Nodes (5): test_oversized_and_conflicting_image_uploads_return_422(), test_video_orientation_locks_720p_16fps_dimensions(), test_video_pod_rv2v_and_hot_swap(), build_video_test_settings(), create_mock_video_app()

### Community 45 - "mobile-studio-view.tsx"
Cohesion: 0.11
Nodes (21): nextConfig, CharactersPage(), AppLayout(), StudioPage(), inter, jetbrainsMono, metadata, RootLayout() (+13 more)

### Community 46 - "Root: package"
Cohesion: 0.11
Nodes (24): description, devDependencies, @effect/language-service@^0.87.5, @effect/tsgo@0.73.4, oxfmt@^0.79.0, oxlint@1.94.0, oxlint-tsgolint@7.0.2008, turbo@^2.11.13 (+16 more)

### Community 47 - "VideoFrameOut"
Cohesion: 0.14
Nodes (3): VideoFrameOut, _collect_frames(), test_joyai_inflight_cap_and_split_chunk_flags()

### Community 49 - "StudioView"
Cohesion: 0.07
Nodes (44): handleSubmit(), handleUploadAudio(), handleUploadPhoto(), AudioLevelsSnapshot, AudioLevelStore, StudioContext, StudioContextValue, StudioConfigState (+36 more)

### Community 50 - "gst_peer.py"
Cohesion: 0.11
Nodes (4): zero_sync_telemetry(), VideoFrameIn, VideoGateEvent, VideoPipeline

### Community 51 - "_patch_streaming_session"
Cohesion: 0.14
Nodes (15): _patch_streaming_session(), _cleanup_critical_event(), _decode_worker_prioritized(), _denoise_chunk_graph_deferred(), _dit_worker_deferred(), _get_critical_event(), _graph_runner_for_chunk(), _is_stop_requested() (+7 more)

### Community 53 - "importlib"
Cohesion: 0.24
Nodes (5): _convert_state_dict(), main(), optimize_dit_checkpoint(), prepare_voice_models(), prune_xlsr()

### Community 54 - "TrackLatencyTracker"
Cohesion: 0.17
Nodes (3): Track, TrackLatencyTracker, test_chunk_start_video_egress_eliminates_phantom_jitter_and_origin_drift()

### Community 55 - "audio-processor.ts"
Cohesion: 0.14
Nodes (12): ALLOWED_AUDIO_MIME, AUDIO_MIME_EXT, AudioProcessingError, AudioProcessor, AudioProcessorShape, makeAudioProcessor(), ProcessedRefAudio, RefAudioInput (+4 more)

### Community 56 - "VideoSession"
Cohesion: 0.21
Nodes (3): VideoSession, _as_rgb_pil(), JoyAIVideoSession

### Community 57 - "apps/web: components"
Cohesion: 0.09
Nodes (21): aliases, components, hooks, lib, ui, utils, iconLibrary, menuAccent (+13 more)

### Community 58 - "protocol.py"
Cohesion: 0.07
Nodes (18): LifecycleConflictError, AudioStartConfig, VideoStartConfig, WebRtcAnswerResponse, WebRtcAudioConfig, WebRtcIceCandidateRequest, WebRtcIceRestartRequest, WebRtcIceRestartResponse (+10 more)

### Community 59 - "engine-py/webrtc: gst peer"
Cohesion: 0.11
Nodes (13): IceServerConfig, apply_opus_ptime_to_sdp(), apply_video_bitrate_to_sdp(), embed_ice_candidates_in_sdp(), _on_answer_created(), _on_local_set(), _on_remote_set(), _on_answer_created() (+5 more)

### Community 60 - ".github/workflows: engine docker"
Cohesion: 0.10
Nodes (21): with, build-args, cache-dependency-glob, cache-from, cache-to, context, enable-cache, fetch-depth (+13 more)

### Community 61 - "seedvc/loader.py"
Cohesion: 0.05
Nodes (21): _BaseCudaGraphCache, CfmGraphCache, HiftGraphCache, _solve_euler_fast(), XlsrGraphCache, fast_length_regulate(), _is_real_seedvc_model(), patch_seedvc_dit_and_cfm() (+13 more)

### Community 62 - "JWTClaims"
Cohesion: 0.10
Nodes (4): AuthError, JWTAuthenticator, JWTClaims, require_http_auth()

### Community 63 - "webrtc/manager.py"
Cohesion: 0.13
Nodes (8): extract_gst_stats_entries(), _collect_field(), _collect_inner(), parse_webrtc_stats_entries(), _to_plain_stat_value(), _on_stats(), test_extract_gst_stats_entries_detaches_glib_enums_and_objects(), test_parse_webrtc_stats_entries_handles_rtcp_rr_and_fixed_point_ntp()

### Community 64 - "EngineSessionManager"
Cohesion: 0.09
Nodes (10): BootstrapStatus, ConfigUpdateResponse, SessionConfigPatch, ShutdownResponse, shutdown_instance(), update_session_config(), EngineSessionManager, ModalityForbiddenError (+2 more)

### Community 65 - "test_lavasr_enhancer_direct_48k_bwe_configures_fast_lr_merge_and_handles_tail_drop"
Cohesion: 0.13
Nodes (6): test_lavasr_enhancer_direct_48k_bwe_configures_fast_lr_merge_and_handles_tail_drop(), __getitem__(), infer(), reshape(), squeeze(), unsqueeze()

### Community 66 - "field.tsx"
Cohesion: 0.17
Nodes (7): cn@^0.5.2, Field(), FieldSeparator(), fieldVariants, Label(), Separator(), cn

### Community 67 - "_probe_gst_element"
Cohesion: 0.25
Nodes (3): _probe_gst_element(), probe_nvdec_h264(), probe_nvenc_h264()

### Community 68 - "AudioLevelMeters"
Cohesion: 0.22
Nodes (4): AudioLevelMeters, AudioLevelMetersDeps, computeRms(), MeterTimerHandle

### Community 69 - "EngineAVSyncAligner"
Cohesion: 0.23
Nodes (4): EngineAVSyncAligner, _HeldAudio, _HeldVideo, test_pausing_audio_drops_aligner_out_of_dual_sync()

### Community 70 - "test_gst_webrtc_end_to_end_h264_opus_datachannel_loopback"
Cohesion: 0.12
Nodes (3): test_gst_webrtc_end_to_end_h264_opus_datachannel_loopback(), _on_offer_pad(), _record_rtp_ssrc()

### Community 71 - "_CudaGraphCaptureRWLock"
Cohesion: 0.16
Nodes (8): _CudaGraphCaptureRWLock, test_rw_lock_allows_concurrent_readers(), test_rw_lock_reader_reentrancy_does_not_deadlock_with_waiting_writer(), test_rw_lock_writer_waits_for_readers_and_blocks_new_readers(), _reader1(), _reader2(), _record(), _writer()

### Community 72 - "LifecycleState"
Cohesion: 0.11
Nodes (5): LifecycleState, HealthResponse, ReadyResponse, health(), ready()

### Community 73 - "Root: turbo"
Cohesion: 0.12
Nodes (16): dependsOn, outputs, cache, persistent, futureFlags, experimentalPythonWorkspaces, dependsOn, $schema (+8 more)

### Community 74 - "storage.ts"
Cohesion: 0.25
Nodes (9): ObjectStorageShape, PutObjectInput, SignedUploadUrlInput, SignedUrlInput, signLocalDownload(), StorageError, StoredObject, verifyLocalDownload() (+1 more)

### Community 75 - "AdaptiveBitrateController"
Cohesion: 0.15
Nodes (5): AbrDecision, AdaptiveBitrateController, compute_opus_fec_loss_pct(), NetworkFeedback, test_adaptive_bitrate_aimd_drops_fast_and_recovers_gradually()

### Community 76 - "build_engine_test_settings"
Cohesion: 0.24
Nodes (6): build_engine_test_settings(), create_mock_engine_app(), test_ready_webhook_retries_after_transient_5xx_and_delivers(), test_datachannel_network_stats_drives_encoder_abr_and_opus_fec(), test_http_ice_restart_renegotiates_existing_peer_and_rejects_stale_peer(), test_webrtc_ice_candidate_and_disconnect_transitions_to_grace()

### Community 78 - "Root: .oxlintrc"
Cohesion: 0.12
Nodes (15): categories, correctness, suspicious, env, builtin, ignorePatterns, rootDir, overrides (+7 more)

### Community 79 - "packages/shared-ts"
Cohesion: 0.14
Nodes (15): dependencies, effect@^4.1.5, devDependencies, @types/node@^26.6.6, exports, effect, @types/node, name (+7 more)

### Community 81 - "_install_fake_xvideo_modules"
Cohesion: 0.13
Nodes (8): _install_fake_xvideo_modules(), __call__(), sample(), _make_voice_caches(), __call__(), test_pytorch_291_concurrent_capture_and_rng_across_modalities(), _capture_voice(), test_pytorch_291_voice_then_video_capture_and_vae_sample()

### Community 83 - "test_bt709_egress_packing_roundtrips_skin_and_foliage_colors"
Cohesion: 0.09
Nodes (12): test_bt709_egress_packing_roundtrips_skin_and_foliage_colors(), __add__(), __mul__(), __radd__(), __rmul__(), __sub__(), __add__(), __mul__() (+4 more)

### Community 84 - "main.py"
Cohesion: 0.12
Nodes (6): configure_engine_logging(), assert_gstreamer_available(), GstRuntime, is_gstreamer_available(), _load_gst_modules(), test_assert_gstreamer_available_reports_missing_elements_and_version()

### Community 85 - "turbo/generators: config"
Cohesion: 0.27
Nodes (13): assertValid(), findExistingTsPackageByName(), generator(), getRepoRoot(), getTsPackageShortName(), normalizePyBaseName(), normalizeTsInput(), runWorkspaceSync() (+5 more)

### Community 87 - "Root: tsconfig.base"
Cohesion: 0.15
Nodes (13): compilerOptions, esModuleInterop, forceConsistentCasingInFileNames, isolatedModules, module, moduleResolution, noUncheckedIndexedAccess, plugins (+5 more)

### Community 88 - "_FakeTensor"
Cohesion: 0.11
Nodes (6): _FakeTensor, test_seedvc_uses_locked_voice_defaults_and_light_vocal_polish(), __getitem__(), mean(), __sub__(), unsqueeze()

### Community 90 - "parse_offer_sdp_codecs"
Cohesion: 0.29
Nodes (4): OfferMediaInfo, parse_offer_sdp_codecs(), test_parse_offer_sdp_codecs_handles_bundle_only_port_zero(), test_parse_offer_sdp_codecs_prefers_h264_high_then_main_then_constrained_baseline()

### Community 91 - "docs: AGENTS"
Cohesion: 0.20
Nodes (8): metamorph, pnpm, uv, Expo Dark System, Inter, JetBrains Mono, Turborepo Package Generators, Turborepo

### Community 92 - "test_seedvc_shims_set_valid_module_specs_for_find_spec"
Cohesion: 0.29
Nodes (3): test_seedvc_librosa_mel_shim_overrides_installed_librosa(), test_seedvc_librosa_mel_shim_produces_slaney_filterbank(), test_seedvc_shims_set_valid_module_specs_for_find_spec()

### Community 96 - ".github/workflows: engine docker"
Cohesion: 0.18
Nodes (10): concurrency, cancel-in-progress, group, jobs, test, name, permissions, contents (+2 more)

### Community 97 - "docs: engine"
Cohesion: 0.20
Nodes (10): apps/engine-py AGENTS.md, GPU Engine Orchestrator, Vast.ai REST v0, Inference Engine Documentation (docs/engine.md), FastAPI + GStreamer 1.0 webrtcbin Stack, metamorph-engine (apps/engine-py), Mock Backend (SimulatedVoicePipeline / SimulatedVideoPipeline), EngineSettings (config.py) (+2 more)

### Community 98 - "scripts"
Cohesion: 0.33
Nodes (6): scripts, build, dev, start, test, typecheck

### Community 99 - "packages/shared-ts: tsconfig.build"
Cohesion: 0.20
Nodes (9): compilerOptions, declaration, declarationMap, noEmit, outDir, rootDir, types, extends (+1 more)

### Community 100 - "docs: api"
Cohesion: 0.28
Nodes (9): apps/api AGENTS.md, Better Auth, Drizzle ORM, Effect v4, EngineTokenService, @metamorph/api, Real-Time Sessions & WebRTC API (/sessions), TurnService (+1 more)

### Community 101 - "lifespan"
Cohesion: 0.50
Nodes (3): lifespan(), _boot_sequence(), _run_async_boot()

### Community 102 - "AudioChunkOut"
Cohesion: 0.50
Nodes (3): AudioChunkOut, test_seedvc_push_audio_resyncs_pts_across_dropped_chunks(), _fake_process()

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

### Community 119 - "_create_dual_app"
Cohesion: 0.67
Nodes (3): _create_dual_app(), test_dual_engine_rejects_unauthorized_modality_in_token(), test_dual_modality_health_ready_status()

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
- **44 isolated node(s):** `RFC-8489`, `metamorph`, `metamorph-engine`, `Better Auth`, `Drizzle ORM` (+39 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1260 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **36 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `EngineSettings` connect `EngineSettings` to `VideoSessionConfig`, `EngineStreamSession`, `assets.py`, `pipeline.py`, `WebRtcSessionController`, `_testing.py`, `test_signaling_and_control.py`, `InstanceLifecycleManager`, `EngineSettings`, `engine-py/webrtc: gst peer`, `build_video_test_settings`, `gst_peer.py`, `protocol.py`, `JWTClaims`, `EngineSessionManager`, `test_gst_webrtc_end_to_end_h264_opus_datachannel_loopback`, `build_engine_test_settings`, `test_gst_webrtc_chrome_rtx_offer_announces_nonzero_primary_ssrc`, `main.py`, `_FakeTensor`, `.__init__`, `.resolved_vendor_dir`?**
  _High betweenness centrality (0.040) - this node is a cross-community bridge._
- **Are the 31 inferred relationships involving `EngineSettings` (e.g. with `create_app()` and `JWTAuthenticator`) actually correct?**
  _`EngineSettings` has 31 INFERRED edges - model-reasoned connections that need verification._
- **What connects `RFC-8489`, `metamorph`, `metamorph-engine` to the rest of the system?**
  _44 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `server.ts` be split into smaller, more focused modules?**
  _Cohesion score 0.045715778474399164 - nodes in this community are weakly interconnected._
- **Why does `InstanceLifecycleManager` connect `InstanceLifecycleManager` to `EngineSettings`, `_testing.py`, `get_session_status`, `protocol.py`, `JWTClaims`, `EngineSessionManager`, `LifecycleState`, `main.py`?**
  _High betweenness centrality (0.027) - this node is a cross-community bridge._
- **Are the 11 inferred relationships involving `GstWebRtcPeerTransport` (e.g. with `EngineSettings` and `FrameFlags`) actually correct?**
  _`GstWebRtcPeerTransport` has 11 INFERRED edges - model-reasoned connections that need verification._
- **Should `ref_effect` be split into smaller, more focused modules?**
  _Cohesion score 0.06685366993922394 - nodes in this community are weakly interconnected._