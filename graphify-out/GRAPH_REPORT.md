# Graph Report - metamorph  (2027-01-02)

## Corpus Check
- 306 files · ~182,292 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 24 file(s) not represented in the graph (top: (none) 12, .hbs 5, .example 2)

## Summary
- 3411 nodes · 8397 edges · 153 communities (119 shown, 34 thin omitted)
- Extraction: 91% EXTRACTED · 9% INFERRED · 0% AMBIGUOUS · INFERRED: 724 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `36668823`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- server.ts
- api-client.ts
- video/accel/__init__.py
- TrackLatencyTracker
- app-stage.ts
- RealtimeSessionClient
- VideoFrameOut
- colab-client.ts
- api-client.ts
- repositories/index.ts
- no_inference_mode
- vastai.ts
- engine-schemas.ts
- test_apply_scheduler_shift_and_startup_settle_gate
- audio-processor.test.ts
- orchestrator/lifecycle.ts
- Web Package Dependencies
- API Package Dependencies
- SileroStreamingVad
- FakePeerConnection
- api/index.ts
- EngineSettings
- AudioChunkIn
- hift.py
- WebRtcSessionController
- _testing.py
- LavaSREnhancer
- cache.py
- local.ts
- sessions/helpers.ts
- OfflineJobProcessor
- geo.ts
- build_engine_test_settings
- codecs.py
- studio-stage.tsx
- OfflineQueueWorker
- InstanceLifecycleManager
- EngineSettings
- engine-py/webrtc: gst peer
- build_engine_test_settings
- pipeline.py
- apps/infra: tsconfig
- EngineLogForwarder
- WebRtcPeerTransport
- tests/video: test pipeline
- mobile-studio-view.tsx
- Root: package
- services/orchestrator.ts
- webrtc/manager.py
- StudioView
- webrtc/manager.py
- _patch_streaming_session
- colab-manager.ts
- importlib
- install_t4_disk_offload_hooks
- engine-tokens.ts
- test_lifecycle.py
- apps/web: components
- studio-controls.tsx
- engine-py/webrtc: gst peer
- .github/workflows: engine docker
- test_av_sync.py
- middleware/auth.ts
- webrtc/manager.py
- EngineSessionManager
- dit_cfm.py
- offline-composer.tsx
- field.tsx
- scripts
- test_lavasr_enhancer_direct_48k_bwe_configures_fast_lr_merge_and_handles_tail_drop
- test_gst_webrtc_end_to_end_h264_opus_datachannel_loopback
- cuda_graphs.py
- makeColabApiClient
- Root: turbo
- routes/offline-jobs.ts
- AdaptiveBitrateController
- Track
- AudioSessionConfig
- Root: .oxlintrc
- packages/shared-ts
- numpy
- _install_fake_xvideo_modules
- .prepare
- test_bt709_egress_packing_roundtrips_skin_and_foliage_colors
- _patch_joyai_compile_and_warmup
- turbo/generators: config
- _op
- Root: tsconfig.base
- _FakeTensor
- _PyTorch291Sim
- parse_offer_sdp_codecs
- docs: AGENTS
- voice/test_pipeline.py
- FakeMediaStream
- .handle_async_request
- video/accel/__init__.py
- .github/workflows: engine docker
- docs: engine
- app/layout.tsx
- packages/shared-ts: tsconfig.build
- docs: api
- makeOfflineColabManager
- ._make_cuda_ns
- subprocess
- EngineAVSyncAligner
- apps/infra: README
- Docs Web & Tooling Guide
- apps/web: tsconfig
- Root: docker compose
- _capture_hoisted_txt
- jwks_signer
- .github/workflows: engine docker
- apps/api: tsconfig.build
- test_no_inference_mode_enters_inference_false_before_no_grad
- .github/workflows: engine docker
- .github/workflows: engine docker
- Root: .oxfmtrc
- packages/shared-ts: tsconfig
- apps/api: tsconfig
- test_pausing_audio_drops_aligner_out_of_dual_sync
- .start
- GstRuntime
- apps/web: tsconfig
- Docs Media & Video Architecture
- docs: api
- .github/workflows: engine docker
- Root: pnpm workspace
- video/test_pipeline.py
- _ensure_video_models_downloaded
- test_rw_lock_writer_waits_for_readers_and_blocks_new_readers
- ._run_voice_clone
- Docs WebRTC & A/V Sync
- extract_i420_from_sample
- Docs Media & Video Architecture
- docs: engine
- infra/scripts: deploy server
- engine-docker.yml CI/CD Workflow / Unified CUDA 12.8 Docker Image (apps/engine-py/Dockerfile)
- Docs Type Checkers
- Docs Engine Lifecycle State
- Root: pyproject
- apps/engine-py: pyproject

## God Nodes (most connected - your core abstractions)
1. `EngineSettings` - 76 edges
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
- `CreateMediaAssetInput` --references--> `AssetKind`  [EXTRACTED]
  apps/api/src/repositories/assets.ts → packages/shared-ts/src/domain.ts
- `OfflineJobCompletePatch` --references--> `VideoOrientation`  [EXTRACTED]
  apps/api/src/repositories/offline-jobs.ts → packages/shared-ts/src/domain.ts
- `@metamorph/web` --implements--> `Expo Dark System`  [INFERRED]
  docs/web.md → DESIGN.md
- `RealtimeSessionClient` --references--> `Modality`  [EXTRACTED]
  apps/web/src/lib/media/session-engine-client.ts → packages/shared-ts/src/engine-schemas.ts
- `StudioContextValue` --references--> `OrchestratedSessionStatus`  [EXTRACTED]
  apps/web/src/components/studio/studio-context.tsx → packages/shared-ts/src/domain.ts

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **AWS CDK API Infrastructure Stacks** — apps_infra_readme_infra, apps_infra_readme_network_stack, apps_infra_readme_storage_stack, apps_infra_readme_database_stack, apps_infra_readme_compute_stack [EXTRACTED 1.00]
- **EdDSA JWKS Authentication Contract** — docs_engine_token_service, docs_engine_jwt_jwks_contract, docs_engine_jwt_authenticator, docs_engine_http_routes, docs_engine_webrtc_signaling [EXTRACTED 1.00]
- **Unified WebRTC A/V Media & Sync Flow** — docs_engine_voice_module, docs_engine_video_module, docs_engine_av_sync_aligner, docs_engine_webrtc_module, docs_engine_webrtc_signaling [EXTRACTED 1.00]
- **Polyglot Monorepo Tooling Stack** — docs_monorepo_turborepo, agents_pnpm, agents_uv, docs_tooling_oxfmt, docs_tooling_oxlint, docs_tooling_tsc, docs_tooling_ruff, docs_tooling_ty [EXTRACTED 1.00]
- **Real-Time WebRTC Signaling, Auth & TURN Flow** — docs_api_sessions_endpoints, docs_api_engine_token_service, docs_api_turn_service, docs_monorepo_coturn, docs_engine_jwt_authenticator, docs_engine_webrtc_module [EXTRACTED 1.00]

## Communities (153 total, 34 thin omitted)

### Community 0 - "server.ts"
Cohesion: 0.04
Nodes (47): AuthConfig, AuthInstance, AuthSession, auth, createAuth(), createDrizzleDatabase(), isCrossSiteHttps(), pool (+39 more)

### Community 1 - "api-client.ts"
Cohesion: 0.07
Nodes (45): OfflineJobsGroup, PersonasGroup, CreateOfflineJobInput, OfflineJobRecord, API_BASE_URL, CreateOfflineJobResult, MediaAsset, WebRtcIceRestartPayload (+37 more)

### Community 2 - "video/accel/__init__.py"
Cohesion: 0.29
Nodes (5): _block_uses_gelu_tanh(), _embed_time_only(), _patch_dit_hot_loops(), _fast_block_forward(), _fast_transformer_forward()

### Community 3 - "TrackLatencyTracker"
Cohesion: 0.18
Nodes (3): TrackLatencyTracker, _HeldVideo, test_chunk_start_video_egress_eliminates_phantom_jitter_and_origin_drift()

### Community 4 - "app-stage.ts"
Cohesion: 0.06
Nodes (53): app, env, AppStage, AppStageProps, CLOUDFRONT_ORIGIN_PREFIX_LISTS, ComputeStack, ComputeStackProps, config (+45 more)

### Community 5 - "RealtimeSessionClient"
Cohesion: 0.05
Nodes (29): HotSwapConfigInput, AudioLevelMeters, AudioLevelMetersDeps, computeRms(), MeterTimerHandle, extractNetworkStatsSample(), NetworkStatsControlPayload, RxStatsSample (+21 more)

### Community 6 - "VideoFrameOut"
Cohesion: 0.07
Nodes (10): VideoFrameOut, VideoSession, VideoSessionConfig, _as_rgb_pil(), JoyAIVideoSession, SimulatedVideoPipeline, SimulatedVideoSession, _collect_frames() (+2 more)

### Community 7 - "colab-client.ts"
Cohesion: 0.17
Nodes (11): buildAssignQuery(), ColabApiClient, ColabApiClientConfig, ColabExecutionResult, ColabKernelInfo, ColabRuntimeProxyInfo, NodeWebSocketCtor, NodeWebSocketInit (+3 more)

### Community 8 - "api-client.ts"
Cohesion: 0.08
Nodes (39): OfflineComposer(), handleSelectVideo(), handleSubmit(), queryKeys, useActiveSession(), useCreateOfflineJob(), useCreateSession(), useDeletePersona() (+31 more)

### Community 9 - "repositories/index.ts"
Cohesion: 0.07
Nodes (47): engineSession, engineSigningKey, mediaAsset, offlineColabRuntime, offlineJob, persona, warmPoolInstance, account (+39 more)

### Community 10 - "no_inference_mode"
Cohesion: 0.21
Nodes (4): no_inference_mode(), _BaseCudaGraphCache, _run_step_graph(), _solve_euler_fast()

### Community 11 - "vastai.ts"
Cohesion: 0.06
Nodes (48): providerMachineStats, defaultOrchestratorConfig, CacheUrlResolver, decodeProviderJson, mapProviderHttpError(), normalizeGpuCacheSlug(), decodeVastCreate, decodeVastList (+40 more)

### Community 12 - "engine-schemas.ts"
Cohesion: 0.06
Nodes (47): decodeConfigUpdate, decodeJsonResponse(), decodeReady, decodeShutdown, decodeStatus, decodeWebRtcAnswer, decodeWebRtcIceRestart, decodeWebRtcOk (+39 more)

### Community 13 - "test_apply_scheduler_shift_and_startup_settle_gate"
Cohesion: 0.18
Nodes (3): _apply_scheduler_shift(), _wrapped_warmup_full(), test_apply_scheduler_shift_and_startup_settle_gate()

### Community 14 - "audio-processor.test.ts"
Cohesion: 0.11
Nodes (16): ALLOWED_AUDIO_MIME, AUDIO_MIME_EXT, AudioProcessingError, AudioProcessor, AudioProcessorShape, makeAudioProcessor(), ProcessedRefAudio, RefAudioInput (+8 more)

### Community 15 - "orchestrator/lifecycle.ts"
Cohesion: 0.08
Nodes (66): OrchestratorConfigShape, ActiveSessionConflictError, InstanceNotFoundError, InstanceStateError, NoCapacityError, ProviderUnavailableError, StoreError, WebhookVerificationError (+58 more)

### Community 16 - "Web Package Dependencies"
Cohesion: 0.06
Nodes (43): dependencies, @base-ui/react@^1.9.0, better-auth@^1.7.27, class-variance-authority@^0.7.1, cn@^0.5.2, effect@^4.1.5, @metamorph/shared@workspace:*, next@16.4.6 (+35 more)

### Community 17 - "API Package Dependencies"
Cohesion: 0.06
Nodes (41): dependencies, @aws-sdk/client-s3@^3.1175.0, @aws-sdk/s3-request-presigner@^3.1175.0, better-auth@^1.7.27, drizzle-orm@1.0.0-rc.6, effect@^4.1.5, @effect/platform-node@^4.1.5, @effect/sql-pg@^4.1.5 (+33 more)

### Community 18 - "SileroStreamingVad"
Cohesion: 0.07
Nodes (9): SileroStreamingVad, _chunk_for_frames(), test_seedvc_record_infer_latency_aggregates_15_blocks(), test_silero_vad_fifo_slices_exact_512_sample_frames(), test_silero_vad_hysteresis_and_hangover_prevent_chatter(), test_silero_vad_incremental_feed_and_evaluate_matches_batch_is_speech_16k(), test_silero_vad_lookahead_window_keeps_speech_active_across_emission(), test_silero_vad_reset_clears_buffers_and_calls_reset_fn() (+1 more)

### Community 19 - "FakePeerConnection"
Cohesion: 0.07
Nodes (4): FakeDataChannel, FakePeerConnection, FakeSender, FakeTrack

### Community 20 - "api/index.ts"
Cohesion: 0.21
Nodes (19): AssetsGroup, UploadAssetMultipart, NotFound, PayloadTooLarge, ServiceUnavailable, UnprocessableEntity, Api, MediaAssetRecord (+11 more)

### Community 21 - "EngineSettings"
Cohesion: 0.05
Nodes (9): EngineSettings, get_settings(), _default_video_pipeline(), _default_voice_pipeline(), _JoyAIModules, JoyAIVideoPipeline, VoicePipeline, PeerCallbacks (+1 more)

### Community 22 - "AudioChunkIn"
Cohesion: 0.10
Nodes (11): AudioChunkIn, AudioChunkOut, SimulatedVoicePipeline, SimulatedVoiceSession, test_seedvc_push_audio_feeds_vad_incrementally_and_resets_on_pts_jump(), _fake_process(), test_seedvc_push_audio_resyncs_pts_across_dropped_chunks(), _fake_process() (+3 more)

### Community 23 - "hift.py"
Cohesion: 0.17
Nodes (6): configure_torch_cuda_backends(), fold_all_weight_norms(), _is_real_hift_generator(), patch_hift_generator(), _gpu_sinegen_forward(), _set_nonpersistent_buffer()

### Community 24 - "WebRtcSessionController"
Cohesion: 0.04
Nodes (20): AuthError, JWTAuthenticator, JWTClaims, require_http_auth(), LifecycleConflictError, WebRtcAnswerResponse, WebRtcAudioConfig, WebRtcOfferRequest (+12 more)

### Community 25 - "_testing.py"
Cohesion: 0.04
Nodes (38): create_app(), AssetError, AssetLoader, _decode_audio_sync(), _decode_image_sync(), _decode_wav_bytes_stdlib(), test_base_asset_loader_blocks_ssrf_redirects_and_bad_content_length(), test_base_asset_loader_caps_streaming_body_without_content_length() (+30 more)

### Community 26 - "LavaSREnhancer"
Cohesion: 0.14
Nodes (5): _configure_lr_refiner(), ensure_lavasr_importable(), _make_shim_module(), _pad_to_multiple_1d(), _resolve_bwe_dir()

### Community 27 - "cache.py"
Cohesion: 0.12
Nodes (10): _configure_and_seed_compile_cache(), _configure_compile_cache_env(), _dir_has_files(), _pack_and_upload_compile_cache(), _purge_compile_cache(), _read_compile_mode_marker(), _resolve_video_compile_mode(), _runtime_cache_fingerprint() (+2 more)

### Community 28 - "local.ts"
Cohesion: 0.12
Nodes (11): ProviderInstanceStatus, ProvisionedInstance, ProvisionRequest, LocalProcessRecord, LocalProviderConfig, makeLocalProvider(), pipePrefixedLogs(), resolveWorkspaceRoot() (+3 more)

### Community 29 - "sessions/helpers.ts"
Cohesion: 0.28
Nodes (18): BadGateway, BadRequest, Conflict, Forbidden, SessionsGroup, getClientCountryFromRequest, normalizeRegionList(), CurrentSession (+10 more)

### Community 30 - "OfflineJobProcessor"
Cohesion: 0.13
Nodes (7): decode_video_i420(), _download_streaming(), mux_i420_to_mp4(), OfflineJobProcessor, OfflineJobResult, remux_video_with_cloned_audio(), _upload_streaming()

### Community 31 - "geo.ts"
Cohesion: 0.16
Nodes (17): AF_COUNTRIES, APAC_COUNTRIES, countryToMacroRegion(), EU_COUNTRIES, expandPreferredRegions(), extractClientCountry(), GEO_COUNTRY_HEADERS, INVALID_COUNTRY_CODES (+9 more)

### Community 32 - "build_engine_test_settings"
Cohesion: 0.21
Nodes (7): build_engine_test_settings(), create_mock_engine_app(), _jwks_app(), test_ready_webhook_retries_after_transient_5xx_and_delivers(), test_datachannel_network_stats_drives_encoder_abr_and_opus_fec(), test_http_ice_restart_renegotiates_existing_peer_and_rejects_stale_peer(), test_webrtc_ice_candidate_and_disconnect_transitions_to_grace()

### Community 33 - "codecs.py"
Cohesion: 0.09
Nodes (18): create_h264_decoder(), create_video_encoder(), format_stun_uri(), format_turn_uri(), _probe_gst_element(), probe_nvdec_h264(), probe_nvenc_h264(), set_enum_property_any() (+10 more)

### Community 34 - "studio-stage.tsx"
Cohesion: 0.16
Nodes (26): useAudioLevels(), useStudio(), DesktopVoiceMeters(), MediaDeviceSplitButton(), StudioStage(), formatTimer(), getSessionReadyMessage(), getStageStatusBadge() (+18 more)

### Community 35 - "OfflineQueueWorker"
Cohesion: 0.12
Nodes (9): OfflineJobSpec, main(), OfflineQueueWorker, _make_test_mp4(), _make_test_wav(), test_offline_job_spec_defaults_to_24fps(), test_offline_worker_exits_after_idle_timeout(), test_offline_worker_exits_cleanly_on_410_gone() (+1 more)

### Community 39 - "build_engine_test_settings"
Cohesion: 0.22
Nodes (9): _better_auth_token(), test_datachannel_auth_refresh_extends_expiry_past_initial_ttl(), test_http_auth_binds_first_user_when_user_id_unset(), test_http_auth_enforces_eddsa_claims_and_modalities(), test_http_auth_via_jwks(), test_no_verification_key_configured_rejects_tokens(), test_webrtc_token_expiry_watchdog_closes_peer(), generate_ed25519_keypair() (+1 more)

### Community 40 - "pipeline.py"
Cohesion: 0.08
Nodes (20): _cast_state_to_float32(), _ensure_dac_importable(), _ensure_librosa_importable(), _file_size_or_none(), _from_pretrained_offline(), _has_local_hf_weights(), _load_seedvc_checkpoint(), _load_seedvc_state_dict() (+12 more)

### Community 41 - "apps/infra: tsconfig"
Cohesion: 0.08
Nodes (25): compilerOptions, alwaysStrict, declaration, experimentalDecorators, inlineSourceMap, inlineSources, isolatedModules, lib (+17 more)

### Community 42 - "EngineLogForwarder"
Cohesion: 0.12
Nodes (5): run(), EngineLogForwarder, sign_log_batch(), test_log_forwarder_signs_and_ships_raw_lines_without_stripping(), _handler()

### Community 45 - "mobile-studio-view.tsx"
Cohesion: 0.13
Nodes (24): CharactersPage(), AppLayout(), OfflinePage(), StudioPage(), GoogleButton(), handleGoogleSignIn(), GoogleButtonProps, RequireAuth() (+16 more)

### Community 46 - "Root: package"
Cohesion: 0.11
Nodes (24): description, devDependencies, @effect/language-service@^0.87.5, @effect/tsgo@0.73.4, oxfmt@^0.79.0, oxlint@1.94.0, oxlint-tsgolint@7.0.2008, turbo@^2.11.13 (+16 more)

### Community 47 - "services/orchestrator.ts"
Cohesion: 0.13
Nodes (19): makeProviderRegistry(), ProviderRegistry, AppOrchestratorLayer, AppProviderRegistryLayer, cleanOption(), parseCsv(), parseRegionList(), PostgresReconcilerLockLayer (+11 more)

### Community 48 - "webrtc/manager.py"
Cohesion: 0.11
Nodes (8): WebRtcIceCandidateRequest, WebRtcIceRestartRequest, WebRtcIceRestartResponse, WebRtcOkResponse, delete_webrtc_session(), post_webrtc_ice(), post_webrtc_ice_restart(), WebRtcPeerNotFoundError

### Community 49 - "StudioView"
Cohesion: 0.07
Nodes (35): handleSubmit(), handleUploadAudio(), handleUploadPhoto(), AudioLevelsSnapshot, AudioLevelStore, StudioContext, StudioContextValue, StudioConfigState (+27 more)

### Community 50 - "webrtc/manager.py"
Cohesion: 0.05
Nodes (15): configure_engine_logging(), should_use_t4_disk_offload(), _parse_args(), FrameFlags, SyncTelemetry, EngineStreamSession, zero_sync_telemetry(), VideoFrameIn (+7 more)

### Community 51 - "_patch_streaming_session"
Cohesion: 0.13
Nodes (17): _patch_streaming_session(), _cleanup_critical_event(), _decode_worker_prioritized(), _denoise_chunk_graph_deferred(), _dit_worker_deferred(), _encode_streaming_prompt(), _frames_to_tensor(), _get_critical_event() (+9 more)

### Community 52 - "colab-manager.ts"
Cohesion: 0.12
Nodes (8): ColabApiClientShape, ColabAssignment, makeDisabledManager(), MakeOfflineColabManagerDeps, OfflineColabConfig, OfflineColabManager, OfflineColabManagerShape, OfflineColabReconcilerLayer

### Community 53 - "importlib"
Cohesion: 0.26
Nodes (5): _convert_state_dict(), main(), optimize_dit_checkpoint(), prepare_voice_models(), prune_xlsr()

### Community 54 - "install_t4_disk_offload_hooks"
Cohesion: 0.06
Nodes (18): install_t4_disk_offload_hooks(), _dequant_kv_to_gpu(), _int8_disk_offload_load_dit(), _load_disk_sd(), _make_cpu_hooks(), _pre(), _make_disk_hooks(), _pre() (+10 more)

### Community 55 - "engine-tokens.ts"
Cohesion: 0.15
Nodes (13): CreatePersonaInput, UpdatePersonaInput, decryptPrivateKeyPem(), deriveAesKey(), encryptPrivateKeyPem(), EngineJwtClaims, EngineTokenError, EngineTokenServiceShape (+5 more)

### Community 56 - "test_lifecycle.py"
Cohesion: 0.18
Nodes (7): test_async_startup_failure_triggers_shutdown_webhook(), test_async_startup_serves_health_and_503_ready_while_warming(), test_disconnect_grace_timeout_and_reconnect_cancellation(), test_explicit_http_shutdown_triggers_teardown(), test_readiness_and_startup_idle_shutdown_fires_signed_webhook(), test_single_user_takeover_closes_stale_peer_without_disconnect_countdown(), WebhookRecorder

### Community 57 - "apps/web: components"
Cohesion: 0.09
Nodes (21): aliases, components, hooks, lib, ui, utils, iconLibrary, menuAccent (+13 more)

### Community 58 - "studio-controls.tsx"
Cohesion: 0.16
Nodes (25): nextConfig, Home(), HomeAuthView(), StudioControls(), StudioDesktopGuard(), handleSelectCharacter(), AlertTitle(), Card() (+17 more)

### Community 59 - "engine-py/webrtc: gst peer"
Cohesion: 0.08
Nodes (14): apply_opus_ptime_to_sdp(), apply_video_bitrate_to_sdp(), embed_ice_candidates_in_sdp(), _on_answer_created(), _on_local_set(), _on_remote_set(), _on_answer_created(), _on_local_set() (+6 more)

### Community 60 - ".github/workflows: engine docker"
Cohesion: 0.10
Nodes (21): with, build-args, cache-dependency-glob, cache-from, cache-to, context, enable-cache, fetch-depth (+13 more)

### Community 61 - "test_av_sync.py"
Cohesion: 0.17
Nodes (5): _HeldAudio, _FakeClock, test_audio_slice_ms_20_override_preserves_20ms_slices(), test_dual_track_holds_faster_video_to_match_slower_audio(), test_single_track_voice_has_no_double_pacing_or_carryover()

### Community 62 - "middleware/auth.ts"
Cohesion: 0.17
Nodes (12): AccountGroup, CurrentUserResponse, EngineJwksResponse, HealthResponse, PublicJwkEntry, SystemGroup, UsageGroup, toHeaders() (+4 more)

### Community 63 - "webrtc/manager.py"
Cohesion: 0.12
Nodes (9): _as_finite_float(), extract_gst_stats_entries(), _collect_field(), _collect_inner(), parse_webrtc_stats_entries(), _to_plain_stat_value(), _on_stats(), test_extract_gst_stats_entries_detaches_glib_enums_and_objects() (+1 more)

### Community 64 - "EngineSessionManager"
Cohesion: 0.05
Nodes (18): LifecycleState, AudioStartConfig, BootstrapStatus, ConfigUpdateResponse, HealthResponse, ReadyResponse, SessionConfigPatch, SessionStatusResponse (+10 more)

### Community 65 - "dit_cfm.py"
Cohesion: 0.19
Nodes (7): fast_length_regulate(), _is_real_seedvc_model(), patch_seedvc_dit_and_cfm(), _can_use_fast_euler(), _make_fast_attn_forward(), _patched_solve_euler(), solve_euler_fast()

### Community 66 - "offline-composer.tsx"
Cohesion: 0.11
Nodes (41): ALLOWED_AUDIO_TYPES, ALLOWED_IMAGE_TYPES, CharacterDialog(), CharacterDialogProps, CharactersView(), handleToggleVoicePreview(), stopAudioPreview(), LocalVideoMeta (+33 more)

### Community 67 - "field.tsx"
Cohesion: 0.19
Nodes (5): Field(), FieldSeparator(), fieldVariants, Label(), Separator()

### Community 68 - "scripts"
Cohesion: 0.11
Nodes (19): scripts, build, dev, fallow, fallow:audit, format, format:check, format:py (+11 more)

### Community 69 - "test_lavasr_enhancer_direct_48k_bwe_configures_fast_lr_merge_and_handles_tail_drop"
Cohesion: 0.13
Nodes (6): test_lavasr_enhancer_direct_48k_bwe_configures_fast_lr_merge_and_handles_tail_drop(), __getitem__(), infer(), reshape(), squeeze(), unsqueeze()

### Community 70 - "test_gst_webrtc_end_to_end_h264_opus_datachannel_loopback"
Cohesion: 0.12
Nodes (3): test_gst_webrtc_end_to_end_h264_opus_datachannel_loopback(), _on_offer_pad(), _record_rtp_ssrc()

### Community 71 - "cuda_graphs.py"
Cohesion: 0.09
Nodes (12): cuda_graph_capture_guard(), cuda_rng_guard(), _CudaGraphCaptureRWLock, _patch_pipeline_latent_stats(), _denormalize_latents(), _get_stats(), _normalize_latents(), _patch_vae_rng_guard() (+4 more)

### Community 72 - "makeColabApiClient"
Cohesion: 0.40
Nodes (7): ColabApiError, isRecord(), makeColabApiClient(), issueColabRequest(), refreshAccessToken(), parseAssignment(), parseRuntimeProxyInfo()

### Community 73 - "Root: turbo"
Cohesion: 0.12
Nodes (16): dependsOn, outputs, cache, persistent, futureFlags, experimentalPythonWorkspaces, dependsOn, $schema (+8 more)

### Community 74 - "routes/offline-jobs.ts"
Cohesion: 0.08
Nodes (21): authenticateWorker(), decodeClaim, decodeComplete, decodeFail, decodeProgress, decodeRuntimeError, extForVideo(), formatOfflineJob() (+13 more)

### Community 75 - "AdaptiveBitrateController"
Cohesion: 0.16
Nodes (4): AbrDecision, AdaptiveBitrateController, compute_opus_fec_loss_pct(), test_adaptive_bitrate_aimd_drops_fast_and_recovers_gradually()

### Community 76 - "Track"
Cohesion: 0.20
Nodes (4): Track, make_i420_frame(), test_single_track_video_8_frame_chunk_paces_smoothly_without_tail_burst(), test_single_track_video_has_zero_cross_track_hold()

### Community 77 - "AudioSessionConfig"
Cohesion: 0.07
Nodes (6): compute_needed_hift_mel_frames(), AudioSessionConfig, VoiceSession, LightVocalPolish, SeedVCVoicePipeline, SeedVCVoiceSession

### Community 78 - "Root: .oxlintrc"
Cohesion: 0.12
Nodes (15): categories, correctness, suspicious, env, builtin, ignorePatterns, rootDir, overrides (+7 more)

### Community 79 - "packages/shared-ts"
Cohesion: 0.14
Nodes (15): dependencies, effect@^4.1.5, devDependencies, @types/node@^26.6.6, exports, effect, @types/node, name (+7 more)

### Community 80 - "numpy"
Cohesion: 0.08
Nodes (13): _i420_to_rgb_pil(), CfmGraphCache, HiftGraphCache, XlsrGraphCache, prepare_reference_audio(), _rbj_highpass_sos(), resample_audio_hq(), resample_audio_linear() (+5 more)

### Community 81 - "_install_fake_xvideo_modules"
Cohesion: 0.13
Nodes (8): _install_fake_xvideo_modules(), __call__(), sample(), _make_voice_caches(), __call__(), test_pytorch_291_concurrent_capture_and_rng_across_modalities(), _capture_voice(), test_pytorch_291_voice_then_video_capture_and_vae_sample()

### Community 82 - ".prepare"
Cohesion: 0.12
Nodes (4): default_vendor_dir(), _prepare_video_assets(), _configure_gpu_joyomni_env(), _PreparedVideoAssets

### Community 84 - "_patch_joyai_compile_and_warmup"
Cohesion: 0.25
Nodes (6): _patch_joyai_compile_and_warmup(), _convert_conv3d_channels_last(), _maybe_setup_decode(), _maybe_setup_encode(), _maybe_setup_encode_dynamic(), _save_orig_encode()

### Community 85 - "turbo/generators: config"
Cohesion: 0.30
Nodes (13): assertValid(), findExistingTsPackageByName(), generator(), getRepoRoot(), getTsPackageShortName(), normalizePyBaseName(), normalizeTsInput(), runWorkspaceSync() (+5 more)

### Community 86 - "_op"
Cohesion: 0.18
Nodes (11): __add__(), __mul__(), __radd__(), __rmul__(), __sub__(), __add__(), __mul__(), _op() (+3 more)

### Community 87 - "Root: tsconfig.base"
Cohesion: 0.15
Nodes (13): compilerOptions, esModuleInterop, forceConsistentCasingInFileNames, isolatedModules, module, moduleResolution, noUncheckedIndexedAccess, plugins (+5 more)

### Community 88 - "_FakeTensor"
Cohesion: 0.16
Nodes (6): _FakeTensor, test_seedvc_uses_locked_voice_defaults_and_light_vocal_polish(), __getitem__(), mean(), __sub__(), unsqueeze()

### Community 90 - "parse_offer_sdp_codecs"
Cohesion: 0.29
Nodes (4): OfferMediaInfo, parse_offer_sdp_codecs(), test_parse_offer_sdp_codecs_handles_bundle_only_port_zero(), test_parse_offer_sdp_codecs_prefers_h264_high_then_main_then_constrained_baseline()

### Community 91 - "docs: AGENTS"
Cohesion: 0.20
Nodes (8): metamorph, pnpm, uv, Expo Dark System, Inter, JetBrains Mono, Turborepo Package Generators, Turborepo

### Community 92 - "voice/test_pipeline.py"
Cohesion: 0.05
Nodes (9): test_cuda_graph_capture_replays_once_so_first_call_returns_computed_output(), test_light_vocal_polish_chunk_continuity_hpf_transparency_and_limiter(), test_normalize_xlsr_wave_applies_cold_silence_variance_floor(), test_prepare_reference_audio_trims_silence_removes_dc_and_normalizes(), test_prepare_voice_models_bakes_lavasr_snapshot(), test_seedvc_librosa_mel_shim_overrides_installed_librosa(), test_seedvc_librosa_mel_shim_produces_slaney_filterbank(), test_seedvc_shims_set_valid_module_specs_for_find_spec() (+1 more)

### Community 95 - "video/accel/__init__.py"
Cohesion: 0.11
Nodes (10): _CpuI420Chunk, _patch_fp8_gelu_fusion(), _patch_sgl_fused_ops(), _probe_broadcast_norm_result(), verify_upstream_hook_target(), _Yuv420Frame, install_joyai_runtime_hooks(), _load_pth_dit_low_ram() (+2 more)

### Community 96 - ".github/workflows: engine docker"
Cohesion: 0.18
Nodes (10): concurrency, cancel-in-progress, group, jobs, test, name, permissions, contents (+2 more)

### Community 97 - "docs: engine"
Cohesion: 0.20
Nodes (10): apps/engine-py AGENTS.md, GPU Engine Orchestrator, Vast.ai REST v0, Inference Engine Documentation (docs/engine.md), FastAPI + GStreamer 1.0 webrtcbin Stack, metamorph-engine (apps/engine-py), Mock Backend (SimulatedVoicePipeline / SimulatedVideoPipeline), EngineSettings (config.py) (+2 more)

### Community 98 - "app/layout.tsx"
Cohesion: 0.22
Nodes (8): @tanstack/react-query@^5.90.0, inter, jetbrainsMono, metadata, RootLayout(), viewport, Providers(), @tanstack/react-query

### Community 99 - "packages/shared-ts: tsconfig.build"
Cohesion: 0.20
Nodes (9): compilerOptions, declaration, declarationMap, noEmit, outDir, rootDir, types, extends (+1 more)

### Community 100 - "docs: api"
Cohesion: 0.28
Nodes (9): apps/api AGENTS.md, Better Auth, Drizzle ORM, Effect v4, EngineTokenService, @metamorph/api, Real-Time Sessions & WebRTC API (/sessions), TurnService (+1 more)

### Community 101 - "makeOfflineColabManager"
Cohesion: 0.24
Nodes (6): BOOTSTRAP_SCRIPT, buildColabBootstrapCode(), ColabWorkerBootstrapOptions, makeOfflineColabManager(), runLocked(), stopRuntimeSafely()

### Community 102 - "._make_cuda_ns"
Cohesion: 0.20
Nodes (4): __init__(), __init__(), __init__(), device()

### Community 103 - "subprocess"
Cohesion: 0.24
Nodes (3): probe_video_metadata(), VideoMetadata, test_voice_and_session_manager_do_not_eagerly_import_video_modules()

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

### Community 109 - "_capture_hoisted_txt"
Cohesion: 0.20
Nodes (10): _patch_graph_runner(), _capture_hoisted_txt(), run_commit(), run_denoise(), run_denoise_phase(), run_store(), run_store_commit_phase(), _detach_pub_alias() (+2 more)

### Community 111 - ".github/workflows: engine docker"
Cohesion: 0.32
Nodes (8): steps, UV_PYTHON_PREFERENCE, env, id, name, run, uses, steps

### Community 112 - "apps/api: tsconfig.build"
Cohesion: 0.29
Nodes (6): compilerOptions, noEmit, outDir, rootDir, extends, include

### Community 113 - "test_no_inference_mode_enters_inference_false_before_no_grad"
Cohesion: 0.47
Nodes (4): test_no_inference_mode_enters_inference_false_before_no_grad(), _get(), _inference_mode(), _no_grad()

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

### Community 122 - "GstRuntime"
Cohesion: 0.10
Nodes (6): lifespan(), _boot_sequence(), _run_async_boot(), GstRuntime, _load_gst_modules(), test_load_gst_modules_imports_gi_repository_namespaces_via_meta_path()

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

### Community 131 - "_ensure_video_models_downloaded"
Cohesion: 0.33
Nodes (4): _ensure_video_models_downloaded(), _dl_joy(), _dl_mimo(), _snapshot_download_compat()

### Community 132 - "test_rw_lock_writer_waits_for_readers_and_blocks_new_readers"
Cohesion: 0.70
Nodes (5): test_rw_lock_writer_waits_for_readers_and_blocks_new_readers(), _reader1(), _reader2(), _record(), _writer()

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
- **45 isolated node(s):** `RFC-6455`, `metamorph`, `metamorph-engine`, `RFC-8489`, `Better Auth` (+40 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1363 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **34 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `EngineSettings` connect `EngineSettings` to `VideoFrameOut`, `AudioChunkIn`, `WebRtcSessionController`, `_testing.py`, `OfflineJobProcessor`, `build_engine_test_settings`, `OfflineQueueWorker`, `InstanceLifecycleManager`, `EngineSettings`, `engine-py/webrtc: gst peer`, `webrtc/manager.py`, `engine-py/webrtc: gst peer`, `EngineSessionManager`, `test_gst_webrtc_end_to_end_h264_opus_datachannel_loopback`, `AudioSessionConfig`, `numpy`, `.prepare`, `_FakeTensor`?**
  _High betweenness centrality (0.047) - this node is a cross-community bridge._
- **Are the 35 inferred relationships involving `EngineSettings` (e.g. with `create_app()` and `OfflineJobProcessor`) actually correct?**
  _`EngineSettings` has 35 INFERRED edges - model-reasoned connections that need verification._
- **What connects `RFC-6455`, `metamorph`, `metamorph-engine` to the rest of the system?**
  _45 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `server.ts` be split into smaller, more focused modules?**
  _Cohesion score 0.04188144329896907 - nodes in this community are weakly interconnected._
- **Why does `GstWebRtcPeerTransport` connect `engine-py/webrtc: gst peer` to `VideoFrameOut`, `EngineSettings`, `AudioChunkIn`, `codecs.py`, `EngineSettings`, `WebRtcPeerTransport`, `webrtc/manager.py`, `engine-py/webrtc: gst peer`, `webrtc/manager.py`, `test_gst_webrtc_end_to_end_h264_opus_datachannel_loopback`, `GstRuntime`, `extract_i420_from_sample`?**
  _High betweenness centrality (0.015) - this node is a cross-community bridge._
- **Are the 11 inferred relationships involving `GstWebRtcPeerTransport` (e.g. with `EngineSettings` and `FrameFlags`) actually correct?**
  _`GstWebRtcPeerTransport` has 11 INFERRED edges - model-reasoned connections that need verification._
- **Should `api-client.ts` be split into smaller, more focused modules?**
  _Cohesion score 0.07294117647058823 - nodes in this community are weakly interconnected._