# Graph Report - metamorph  (2027-01-01)

## Corpus Check
- 255 files · ~165,758 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 24 file(s) not represented in the graph (top: (none) 12, .hbs 5, .example 2)

## Summary
- 3098 nodes · 7333 edges · 141 communities (113 shown, 28 thin omitted)
- Extraction: 91% EXTRACTED · 9% INFERRED · 0% AMBIGUOUS · INFERRED: 689 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `7deb72f3`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- orchestrator/orchestrator.ts
- API Assets & Errors
- server.ts
- test_av_sync.py
- app-stage.ts
- RealtimeSessionClient
- VideoFrameOut
- protocol.py
- webrtc/manager.py
- Modality
- voice/accel.py
- vastai.ts
- seedvc.py
- _patch_joyai_compile_and_warmup
- studio-view.tsx
- session-engine-client.ts
- Web Package Dependencies
- API Package Dependencies
- test_gating.py
- session-client.test.ts
- character-dialog.tsx
- EngineSettings
- .handle_offer
- seedvc.py
- protocol.py
- _testing.py
- enhancer.py
- webrtc/manager.py
- mint_jwt
- Web Personas & Token Client
- engine-schemas.ts
- API Geo Macro Regions
- .warmup
- codecs.py
- studio-stage.tsx
- engine-py/server: log forwarder
- InstanceLifecycleManager
- EngineSettings
- engine-py/webrtc: gst peer
- pytest
- engine-tokens.ts
- apps/infra: tsconfig
- _testing.py
- EngineSettings
- tests/video: test pipeline
- react
- Root: package
- assets.py
- get_session_status
- studio-view.tsx
- patch_seedvc_dit_and_cfm
- video/accel.py
- seedvc.py
- importlib
- webrtc/__init__.py
- FakeMediaStream
- _ensure_librosa_importable
- apps/web: components
- session/manager.py
- engine-py/webrtc: gst peer
- .github/workflows: engine docker
- character-dialog.tsx
- AuthError
- webrtc/manager.py
- .load_and_warmup
- scripts
- server.ts
- lifespan
- video/accel.py
- test_gst_webrtc_end_to_end_h264_opus_datachannel_loopback
- Root: turbo
- cuda_graph_capture_guard
- AdaptiveBitrateController
- test_lavasr_enhancer_denoise_reference_and_upscale_handles_istft_tail_drop
- _ensure_librosa_importable
- Root: .oxlintrc
- packages/shared-ts
- _install_fake_xvideo_modules
- test_seedvc_defaults_use_light_vocal_polish_and_skip_reference_denoising
- test_bt709_egress_packing_roundtrips_skin_and_foliage_colors
- _load_gst_modules
- turbo/generators: config
- Root: tsconfig.base
- Web Personas & Token Client
- _PyTorch291Sim
- docs: AGENTS
- MonkeyPatch
- _op
- .github/workflows: engine docker
- docs: engine
- test_cuda_graph_capture_replays_once_so_first_call_returns_computed_output
- packages/shared-ts: tsconfig.build
- docs: api
- engine-py/tests: test cuda guard
- install_joyai_runtime_hooks
- _create_dual_app
- test_normalize_xlsr_wave_applies_cold_silence_variance_floor
- apps/infra: README
- Docs Web & Tooling Guide
- apps/web: tsconfig
- Root: docker compose
- _patch_graph_runner
- test_signaling_and_control.py
- .github/workflows: engine docker
- apps/api: tsconfig.build
- codecs.py
- .github/workflows: engine docker
- .github/workflows: engine docker
- Root: .oxfmtrc
- packages/shared-ts: tsconfig
- apps/api: tsconfig
- voice/accel.py
- ._make_cuda_ns
- engine-py/tests: testing
- apps/web: tsconfig
- Docs Media & Video Architecture
- docs: api
- .github/workflows: engine docker
- Root: pnpm workspace
- video/accel.py
- test_rw_lock_writer_waits_for_readers_and_blocks_new_readers
- use-is-mobile.ts
- Docs WebRTC & A/V Sync
- seedvc.py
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
- `MintedIceServers` --references--> `IceServerConfig`  [EXTRACTED]
  apps/api/src/services/turn.ts → packages/shared-ts/src/engine-schemas.ts
- `@metamorph/web` --implements--> `Expo Dark System`  [INFERRED]
  docs/web.md → DESIGN.md
- `OrchestratorEventBusShape` --references--> `SessionEvent`  [EXTRACTED]
  apps/api/src/orchestrator/events.ts → packages/shared-ts/src/domain.ts
- `ProvisionSessionInput` --references--> `VideoOrientation`  [EXTRACTED]
  apps/api/src/orchestrator/orchestrator.ts → packages/shared-ts/src/domain.ts
- `ProvisionSessionInput` --references--> `Modality`  [EXTRACTED]
  apps/api/src/orchestrator/orchestrator.ts → packages/shared-ts/src/engine-schemas.ts

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **AWS CDK API Infrastructure Stacks** — apps_infra_readme_infra, apps_infra_readme_network_stack, apps_infra_readme_storage_stack, apps_infra_readme_database_stack, apps_infra_readme_compute_stack [EXTRACTED 1.00]
- **EdDSA JWKS Authentication Contract** — docs_engine_token_service, docs_engine_jwt_jwks_contract, docs_engine_jwt_authenticator, docs_engine_http_routes, docs_engine_webrtc_signaling [EXTRACTED 1.00]
- **Unified WebRTC A/V Media & Sync Flow** — docs_engine_voice_module, docs_engine_video_module, docs_engine_av_sync_aligner, docs_engine_webrtc_module, docs_engine_webrtc_signaling [EXTRACTED 1.00]
- **Polyglot Monorepo Tooling Stack** — docs_monorepo_turborepo, agents_pnpm, agents_uv, docs_tooling_oxfmt, docs_tooling_oxlint, docs_tooling_tsc, docs_tooling_ruff, docs_tooling_ty [EXTRACTED 1.00]
- **Real-Time WebRTC Signaling, Auth & TURN Flow** — docs_api_sessions_endpoints, docs_api_engine_token_service, docs_api_turn_service, docs_monorepo_coturn, docs_engine_jwt_authenticator, docs_engine_webrtc_module [EXTRACTED 1.00]

## Communities (141 total, 28 thin omitted)

### Community 0 - "orchestrator/orchestrator.ts"
Cohesion: 0.06
Nodes (60): defaultOrchestratorConfig, OrchestratorConfig, OrchestratorConfigShape, EngineClient, ActiveSessionConflictError, InstanceNotFoundError, InstanceStateError, StoreError (+52 more)

### Community 1 - "API Assets & Errors"
Cohesion: 0.07
Nodes (69): AssetListResponse, AssetsGroup, MediaAssetResponse, UploadAssetMultipart, BadGateway, BadRequest, Conflict, Forbidden (+61 more)

### Community 2 - "server.ts"
Cohesion: 0.06
Nodes (42): Api, auth, AuthConfig, AuthInstance, AuthSession, createAuth(), createDrizzleDatabase(), isCrossSiteHttps() (+34 more)

### Community 3 - "test_av_sync.py"
Cohesion: 0.05
Nodes (20): Track, _emit_cb(), _poll_thread(), TrackLatencyTracker, AudioChunkOut, EngineAVSyncAligner, _HeldAudio, make_i420_frame() (+12 more)

### Community 4 - "app-stage.ts"
Cohesion: 0.06
Nodes (53): app, env, AppStage, AppStageProps, ComputeStack, ComputeStackProps, config, StageName (+45 more)

### Community 5 - "RealtimeSessionClient"
Cohesion: 0.10
Nodes (5): computeRms(), preferLowLatencyOpusInSdp(), RealtimeSessionClient, EngineControlClientMessage, EngineControlServerMessage

### Community 6 - "VideoFrameOut"
Cohesion: 0.05
Nodes (17): _default_video_pipeline(), _Yuv420Frame, VideoFrameOut, VideoGateEvent, VideoPipeline, VideoSession, VideoSessionConfig, _as_rgb_pil() (+9 more)

### Community 7 - "protocol.py"
Cohesion: 0.07
Nodes (8): AudioSessionConfig, VoiceSession, SimulatedVoicePipeline, SimulatedVoiceSession, test_seedvc_record_infer_latency_aggregates_15_blocks(), _sine(), test_simulated_voice_converts_speech_and_passthrough(), test_simulated_voice_vad_silence_and_resampling()

### Community 8 - "webrtc/manager.py"
Cohesion: 0.09
Nodes (6): get_settings(), configure_engine_logging(), FrameFlags, VideoFrameIn, AudioChunkIn, test_dual_modality_webrtc_streaming_and_hotswap()

### Community 9 - "Modality"
Cohesion: 0.09
Nodes (37): engineSession, engineSigningKey, mediaAsset, persona, providerMachineStats, warmPoolInstance, account, jwks (+29 more)

### Community 10 - "voice/accel.py"
Cohesion: 0.07
Nodes (21): cuda_rng_guard(), no_inference_mode(), _guarded_sample(), _BaseCudaGraphCache, CfmGraphCache, _run_step_graph(), configure_torch_cuda_backends(), fast_length_regulate() (+13 more)

### Community 11 - "vastai.ts"
Cohesion: 0.07
Nodes (52): NoCapacityError, ProviderUnavailableError, CacheUrlResolution, CacheUrlResolver, decodeProviderJson, GpuProvider, makeProviderRegistry(), ManagedProviderInstance (+44 more)

### Community 12 - "seedvc.py"
Cohesion: 0.09
Nodes (8): LightVocalPolish, prepare_reference_audio(), _rbj_bandpass_zero_peak_sos(), _rbj_highpass_sos(), _rbj_peaking_sos(), resample_audio_linear(), test_light_vocal_polish_chunk_continuity_hpf_transparency_and_limiter(), test_prepare_reference_audio_trims_silence_removes_dc_and_normalizes()

### Community 13 - "_patch_joyai_compile_and_warmup"
Cohesion: 0.15
Nodes (8): _apply_scheduler_shift(), _patch_joyai_compile_and_warmup(), _convert_conv3d_channels_last(), _maybe_setup_decode(), _maybe_setup_encode(), _maybe_setup_encode_dynamic(), _save_orig_encode(), _wrapped_warmup_full()

### Community 14 - "studio-view.tsx"
Cohesion: 0.13
Nodes (32): MobileStudioView(), handleShareOrSaveCapture(), MobileStudioViewProps, NativeModalSheet(), STUDIO_MODE_DESCRIPTIONS, StudioConfigState, StudioControls(), StudioStageProps (+24 more)

### Community 15 - "session-engine-client.ts"
Cohesion: 0.13
Nodes (13): applyOutboundVideoConstraints(), buildCameraConstraints(), CameraConstraintOptions, clearMotionDegradationHint(), INITIAL_CONNECT_BACKOFF_MS, PendingIceCandidate, preferH264OnTransceiver(), rankVideoCodec() (+5 more)

### Community 16 - "Web Package Dependencies"
Cohesion: 0.06
Nodes (42): dependencies, @base-ui/react@^1.9.0, better-auth@^1.7.27, cn@^0.5.2, effect@^4.1.5, @metamorph/shared@workspace:*, @phosphor-icons/react@^2.1.10, react@19.3.0 (+34 more)

### Community 17 - "API Package Dependencies"
Cohesion: 0.06
Nodes (43): dependencies, @aws-sdk/client-s3@^3.1175.0, @aws-sdk/s3-request-presigner@^3.1175.0, better-auth@^1.7.27, drizzle-orm@1.0.0-rc.6, effect@^4.1.5, @effect/platform-node@^4.1.5, @effect/sql-pg@^4.1.5 (+35 more)

### Community 18 - "test_gating.py"
Cohesion: 0.08
Nodes (8): SileroStreamingVad, _chunk_for_frames(), test_silero_vad_fifo_slices_exact_512_sample_frames(), test_silero_vad_hysteresis_and_hangover_prevent_chatter(), test_silero_vad_incremental_feed_and_evaluate_matches_batch_is_speech_16k(), test_silero_vad_lookahead_window_keeps_speech_active_across_emission(), test_silero_vad_reset_clears_buffers_and_calls_reset_fn(), test_silero_vad_zero_threshold_bypasses_scorer()

### Community 19 - "session-client.test.ts"
Cohesion: 0.07
Nodes (4): FakeDataChannel, FakePeerConnection, FakeSender, FakeTrack

### Community 20 - "character-dialog.tsx"
Cohesion: 0.13
Nodes (33): Home(), HomeAuthView(), ALLOWED_AUDIO_TYPES, ALLOWED_IMAGE_TYPES, CharacterDialog(), CharactersView(), handleToggleVoicePreview(), stopAudioPreview() (+25 more)

### Community 21 - "EngineSettings"
Cohesion: 0.06
Nodes (7): default_vendor_dir(), EngineSettings, AssetError, AssetLoader, _decode_image_sync(), PeerCallbacks, _default_transport_factory()

### Community 22 - ".handle_offer"
Cohesion: 0.08
Nodes (10): JWTClaims, AdaptiveBitrateController, _ActivePeer, _on_control_message(), _on_control_open(), _on_disconnected(), _supersede(), _poll_stats() (+2 more)

### Community 23 - "seedvc.py"
Cohesion: 0.12
Nodes (5): _default_voice_pipeline(), compute_needed_hift_mel_frames(), resample_audio_hq(), SeedVCVoicePipeline, SeedVCVoiceSession

### Community 24 - "protocol.py"
Cohesion: 0.05
Nodes (23): require_http_auth(), LifecycleConflictError, BootstrapStatus, ConfigUpdateResponse, HealthResponse, ReadyResponse, SessionStatusResponse, ShutdownResponse (+15 more)

### Community 25 - "_testing.py"
Cohesion: 0.11
Nodes (12): create_app(), test_oversized_base64_audio_upload_returns_422(), test_partial_voice_config_patches_preserve_earlier_overrides(), test_voice_asset_loader_decodes_and_resamples(), test_voice_pod_streams_and_emits_speech_active_over_datachannel(), test_voice_worker_survives_transient_error_and_degrades_after_repeated_failures(), test_simulated_video_backend_auto_wires_and_reports_mock_health(), build_voice_test_settings() (+4 more)

### Community 26 - "enhancer.py"
Cohesion: 0.08
Nodes (9): _configure_lr_refiner(), ensure_lavasr_importable(), _has_baked_lavasr_weights(), _invoke_enhance(), LavaSREnhancer, _bwe_eager(), _make_shim_module(), _offline_local_snapshot() (+1 more)

### Community 27 - "webrtc/manager.py"
Cohesion: 0.05
Nodes (15): sign_log_batch(), _configure_and_seed_compile_cache(), _configure_compile_cache_env(), _dir_has_files(), _ensure_video_models_downloaded(), _dl_joy(), _dl_mimo(), _pack_and_upload_compile_cache() (+7 more)

### Community 28 - "mint_jwt"
Cohesion: 0.11
Nodes (19): LifecycleState, build_engine_test_settings(), create_mock_engine_app(), test_datachannel_auth_refresh_extends_expiry_past_initial_ttl(), test_http_auth_binds_first_user_when_user_id_unset(), test_http_auth_enforces_eddsa_claims_and_modalities(), test_webrtc_token_expiry_watchdog_closes_peer(), test_async_startup_failure_triggers_shutdown_webhook() (+11 more)

### Community 29 - "Web Personas & Token Client"
Cohesion: 0.09
Nodes (46): queryKeys, useActiveSession(), useAssets(), useCreateSession(), useDeleteAsset(), useDeletePersona(), usePersonas(), useSessionEngineStatus() (+38 more)

### Community 30 - "engine-schemas.ts"
Cohesion: 0.05
Nodes (51): decodeConfigUpdate, decodeJsonResponse(), decodeReady, decodeShutdown, decodeStatus, decodeWebRtcAnswer, decodeWebRtcIceRestart, decodeWebRtcOk (+43 more)

### Community 31 - "API Geo Macro Regions"
Cohesion: 0.07
Nodes (29): AF_COUNTRIES, APAC_COUNTRIES, countryToMacroRegion(), EU_COUNTRIES, expandPreferredRegions(), extractClientCountry(), GEO_COUNTRY_HEADERS, INVALID_COUNTRY_CODES (+21 more)

### Community 32 - ".warmup"
Cohesion: 0.11
Nodes (14): _cast_state_to_float32(), _file_size_or_none(), _from_pretrained_offline(), _has_local_hf_weights(), _load_seedvc_checkpoint(), _load_seedvc_state_dict(), _load_xlsr_model(), _load_campplus_state() (+6 more)

### Community 33 - "codecs.py"
Cohesion: 0.11
Nodes (9): create_h264_decoder(), create_video_encoder(), extract_i420_from_sample(), make_i420_gst_buffer(), _probe_gst_element(), probe_nvdec_h264(), probe_nvenc_h264(), set_if_property() (+1 more)

### Community 34 - "studio-stage.tsx"
Cohesion: 0.20
Nodes (21): MediaDeviceSplitButton(), StudioStage(), StudioViewLayout, formatTimer(), getSessionReadyMessage(), getStageStatusBadge(), isSessionProvisioningOrWarming(), StageStatusBadge (+13 more)

### Community 35 - "engine-py/server: log forwarder"
Cohesion: 0.13
Nodes (4): run(), EngineLogForwarder, test_log_forwarder_signs_and_ships_raw_lines_without_stripping(), _handler()

### Community 36 - "InstanceLifecycleManager"
Cohesion: 0.06
Nodes (4): InstanceLifecycleManager, health(), ready(), _graph_runner_for_chunk()

### Community 38 - "engine-py/webrtc: gst peer"
Cohesion: 0.13
Nodes (3): set_enum_property_any(), GstWebRtcPeerTransport, _update()

### Community 39 - "pytest"
Cohesion: 0.21
Nodes (7): test_base_asset_loader_blocks_ssrf_redirects_and_bad_content_length(), test_base_asset_loader_caps_streaming_body_without_content_length(), test_base_asset_loader_enforces_allowlist_and_limits(), test_base_asset_loader_fetches_and_decodes_base64(), test_base_asset_loader_resolve_bytes(), test_video_asset_loader_decodes_url_and_base64(), StaticAssetTransport

### Community 40 - "engine-tokens.ts"
Cohesion: 0.18
Nodes (10): decryptPrivateKeyPem(), deriveAesKey(), encryptPrivateKeyPem(), EngineJwtClaims, EngineTokenError, EngineTokenService, EngineTokenServiceShape, generateEd25519KeyMaterial (+2 more)

### Community 41 - "apps/infra: tsconfig"
Cohesion: 0.08
Nodes (25): compilerOptions, alwaysStrict, declaration, experimentalDecorators, inlineSourceMap, inlineSources, isolatedModules, lib (+17 more)

### Community 42 - "_testing.py"
Cohesion: 0.19
Nodes (7): test_oversized_and_conflicting_image_uploads_return_422(), test_partial_video_config_patches_preserve_earlier_overrides(), test_video_pod_rv2v_and_hot_swap(), FakeWebRtcHub, make_jpeg_bytes(), build_video_test_settings(), create_mock_video_app()

### Community 44 - "tests/video: test pipeline"
Cohesion: 0.08
Nodes (3): test_video_accel_frame0_streaming_and_partial_aware_inflight_accounting(), _denoise_chunk_graph(), request_stop()

### Community 45 - "react"
Cohesion: 0.11
Nodes (22): nextConfig, next@16.4.6, CharactersPage(), AppLayout(), StudioPage(), inter, jetbrainsMono, metadata (+14 more)

### Community 46 - "Root: package"
Cohesion: 0.11
Nodes (24): description, devDependencies, @effect/language-service@^0.87.5, @effect/tsgo@0.73.4, oxfmt@^0.79.0, oxlint@1.94.0, oxlint-tsgolint@7.0.2008, turbo@^2.11.13 (+16 more)

### Community 48 - "get_session_status"
Cohesion: 0.21
Nodes (3): get_session_status(), shutdown_instance(), update_session_config()

### Community 49 - "studio-view.tsx"
Cohesion: 0.09
Nodes (25): handleSubmit(), handleUploadAudio(), handleUploadPhoto(), StudioView(), createCaptureRecord(), handleApplyPrompt(), handleCaptureOutputSnapshot(), handlePickStyleSuggestion() (+17 more)

### Community 50 - "patch_seedvc_dit_and_cfm"
Cohesion: 0.29
Nodes (5): _is_real_seedvc_model(), patch_seedvc_dit_and_cfm(), _can_use_fast_euler(), _make_fast_attn_forward(), _patched_solve_euler()

### Community 51 - "video/accel.py"
Cohesion: 0.15
Nodes (15): _patch_streaming_session(), _cleanup_critical_event(), _decode_worker_prioritized(), _denoise_chunk_graph_deferred(), _dit_worker_deferred(), _encode_streaming_prompt(), _frames_to_tensor(), _get_critical_event() (+7 more)

### Community 52 - "seedvc.py"
Cohesion: 0.12
Nodes (6): soft_limit_audio(), _sosfilt_stateful(), StudioVocalChain, test_soft_limit_audio_transparent_below_threshold_and_bounds_peaks(), test_studio_vocal_chain_chunk_continuity_hpf_deesser_and_limiter(), test_studio_vocal_chain_vectorized_gain_curves_match_scalar_reference()

### Community 53 - "importlib"
Cohesion: 0.13
Nodes (8): _convert_state_dict(), main(), optimize_dit_checkpoint(), prepare_voice_models(), prune_xlsr(), main(), quantize_dit_state_dict(), _strip_known_prefixes()

### Community 54 - "webrtc/__init__.py"
Cohesion: 0.32
Nodes (3): assert_gstreamer_available(), is_gstreamer_available(), test_assert_gstreamer_available_reports_missing_elements_and_version()

### Community 56 - "_ensure_librosa_importable"
Cohesion: 0.13
Nodes (7): _ensure_dac_importable(), _ensure_librosa_importable(), _make_shim_module(), _slaney_mel_filterbank(), test_seedvc_librosa_mel_shim_overrides_installed_librosa(), test_seedvc_librosa_mel_shim_produces_slaney_filterbank(), test_seedvc_shims_set_valid_module_specs_for_find_spec()

### Community 57 - "apps/web: components"
Cohesion: 0.09
Nodes (21): aliases, components, hooks, lib, ui, utils, iconLibrary, menuAccent (+13 more)

### Community 58 - "session/manager.py"
Cohesion: 0.06
Nodes (12): AudioStartConfig, SessionConfigPatch, SyncTelemetry, VideoStartConfig, EngineSessionManager, EngineStreamSession, ModalityForbiddenError, zero_sync_telemetry() (+4 more)

### Community 59 - "engine-py/webrtc: gst peer"
Cohesion: 0.09
Nodes (15): apply_opus_ptime_to_sdp(), apply_video_bitrate_to_sdp(), embed_ice_candidates_in_sdp(), format_stun_uri(), format_turn_uri(), _on_answer_created(), _on_local_set(), _on_remote_set() (+7 more)

### Community 60 - ".github/workflows: engine docker"
Cohesion: 0.10
Nodes (21): with, build-args, cache-dependency-glob, cache-from, cache-to, context, enable-cache, fetch-depth (+13 more)

### Community 61 - "character-dialog.tsx"
Cohesion: 0.14
Nodes (11): class-variance-authority@^0.7.1, Badge(), badgeVariants, Field(), FieldLabel(), FieldSeparator(), fieldVariants, Label() (+3 more)

### Community 63 - "webrtc/manager.py"
Cohesion: 0.12
Nodes (9): _as_finite_float(), extract_gst_stats_entries(), _collect_field(), _collect_inner(), parse_webrtc_stats_entries(), _to_plain_stat_value(), _on_stats(), test_extract_gst_stats_entries_detaches_glib_enums_and_objects() (+1 more)

### Community 65 - "scripts"
Cohesion: 0.11
Nodes (19): scripts, build, dev, fallow, fallow:audit, format, format:check, format:py (+11 more)

### Community 66 - "server.ts"
Cohesion: 0.10
Nodes (16): ALLOWED_AUDIO_MIME, AUDIO_MIME_EXT, AudioProcessingError, AudioProcessor, AudioProcessorShape, makeAudioProcessor(), ProcessedRefAudio, RefAudioInput (+8 more)

### Community 67 - "lifespan"
Cohesion: 0.50
Nodes (3): lifespan(), _boot_sequence(), _run_async_boot()

### Community 68 - "video/accel.py"
Cohesion: 0.12
Nodes (12): _block_uses_gelu_tanh(), _CpuI420Chunk, _embed_time_only(), _find_mlp_up_down_and_act(), load_prequantized_fp8_dit(), _load_pth_dit_low_ram(), _patch_dit_hot_loops(), _fast_block_forward() (+4 more)

### Community 70 - "test_gst_webrtc_end_to_end_h264_opus_datachannel_loopback"
Cohesion: 0.07
Nodes (6): GstRuntime, test_gst_webrtc_chrome_rtx_offer_announces_nonzero_primary_ssrc(), test_gst_webrtc_end_to_end_h264_opus_datachannel_loopback(), _on_offer_pad(), _record_rtp_ssrc(), test_gst_webrtc_voice_only_chrome_offer_stats_and_ice_restart()

### Community 73 - "Root: turbo"
Cohesion: 0.12
Nodes (16): dependsOn, outputs, cache, persistent, futureFlags, experimentalPythonWorkspaces, dependsOn, $schema (+8 more)

### Community 74 - "cuda_graph_capture_guard"
Cohesion: 0.17
Nodes (5): cuda_graph_capture_guard(), _CudaGraphCaptureRWLock, test_rw_lock_allows_concurrent_readers(), test_rw_lock_reader_reentrancy_does_not_deadlock_with_waiting_writer(), test_rw_lock_writer_reentrancy_and_no_upgrade()

### Community 75 - "AdaptiveBitrateController"
Cohesion: 0.20
Nodes (4): AbrDecision, compute_opus_fec_loss_pct(), NetworkFeedback, test_adaptive_bitrate_aimd_drops_fast_and_recovers_gradually()

### Community 76 - "test_lavasr_enhancer_denoise_reference_and_upscale_handles_istft_tail_drop"
Cohesion: 0.12
Nodes (6): test_lavasr_enhancer_denoise_reference_and_upscale_handles_istft_tail_drop(), enhance(), __getitem__(), reshape(), squeeze(), unsqueeze()

### Community 77 - "_ensure_librosa_importable"
Cohesion: 0.12
Nodes (7): test_lavasr_enhancer_direct_48k_bwe_configures_fast_lr_merge_and_handles_tail_drop(), enhance(), __getitem__(), infer(), reshape(), squeeze(), unsqueeze()

### Community 78 - "Root: .oxlintrc"
Cohesion: 0.12
Nodes (15): categories, correctness, suspicious, env, builtin, ignorePatterns, rootDir, overrides (+7 more)

### Community 79 - "packages/shared-ts"
Cohesion: 0.14
Nodes (15): dependencies, effect@^4.1.5, devDependencies, @types/node@^26.6.6, exports, effect, @types/node, name (+7 more)

### Community 81 - "_install_fake_xvideo_modules"
Cohesion: 0.16
Nodes (6): _install_fake_xvideo_modules(), __call__(), sample(), test_pytorch_291_concurrent_capture_and_rng_across_modalities(), _capture_voice(), test_pytorch_291_voice_then_video_capture_and_vae_sample()

### Community 82 - "test_seedvc_defaults_use_light_vocal_polish_and_skip_reference_denoising"
Cohesion: 0.13
Nodes (7): _FakeTensor, test_seedvc_defaults_use_light_vocal_polish_and_skip_reference_denoising(), __getitem__(), _make_pipe(), mean(), __sub__(), unsqueeze()

### Community 85 - "turbo/generators: config"
Cohesion: 0.30
Nodes (13): assertValid(), findExistingTsPackageByName(), generator(), getRepoRoot(), getTsPackageShortName(), normalizePyBaseName(), normalizeTsInput(), runWorkspaceSync() (+5 more)

### Community 87 - "Root: tsconfig.base"
Cohesion: 0.15
Nodes (13): compilerOptions, esModuleInterop, forceConsistentCasingInFileNames, isolatedModules, module, moduleResolution, noUncheckedIndexedAccess, plugins (+5 more)

### Community 88 - "Web Personas & Token Client"
Cohesion: 0.22
Nodes (17): CreatePersonaInput, PersonaRecord, UpdatePersonaInput, MintedEngineToken, MintSessionTokenInput, CharacterDialogProps, StudioControlsProps, CreatePersonaInput (+9 more)

### Community 91 - "docs: AGENTS"
Cohesion: 0.20
Nodes (8): metamorph, pnpm, uv, Expo Dark System, Inter, JetBrains Mono, Turborepo Package Generators, Turborepo

### Community 95 - "_op"
Cohesion: 0.18
Nodes (11): __add__(), __mul__(), __radd__(), __rmul__(), __sub__(), __add__(), __mul__(), _op() (+3 more)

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

### Community 102 - "install_joyai_runtime_hooks"
Cohesion: 0.15
Nodes (4): install_joyai_runtime_hooks(), _patch_fp8_gelu_fusion(), _patch_sgl_fused_ops(), _patch_vae_rng_guard()

### Community 103 - "_create_dual_app"
Cohesion: 0.67
Nodes (3): _create_dual_app(), test_dual_engine_rejects_unauthorized_modality_in_token(), test_dual_modality_health_ready_status()

### Community 104 - "test_normalize_xlsr_wave_applies_cold_silence_variance_floor"
Cohesion: 0.17
Nodes (3): _normalize_xlsr_wave(), semantic_fn(), test_normalize_xlsr_wave_applies_cold_silence_variance_floor()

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

### Community 109 - "_patch_graph_runner"
Cohesion: 0.36
Nodes (6): _capture_hoisted_txt(), run_commit(), run_denoise(), run_denoise_phase(), run_store(), run_store_commit_phase()

### Community 110 - "test_signaling_and_control.py"
Cohesion: 0.11
Nodes (8): jwks_signer(), _better_auth_token(), _jwks_app(), test_http_auth_via_jwks(), test_no_verification_key_configured_rejects_tokens(), generate_ed25519_keypair(), jwks_for(), test_low_latency_engine_settings_defaults()

### Community 111 - ".github/workflows: engine docker"
Cohesion: 0.32
Nodes (8): steps, UV_PYTHON_PREFERENCE, env, id, name, run, uses, steps

### Community 112 - "apps/api: tsconfig.build"
Cohesion: 0.29
Nodes (6): compilerOptions, noEmit, outDir, rootDir, extends, include

### Community 113 - "codecs.py"
Cohesion: 0.29
Nodes (4): OfferMediaInfo, parse_offer_sdp_codecs(), test_parse_offer_sdp_codecs_handles_bundle_only_port_zero(), test_parse_offer_sdp_codecs_prefers_h264_high_then_main_then_constrained_baseline()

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

### Community 119 - "voice/accel.py"
Cohesion: 0.47
Nodes (4): _patch_graph_runner(), _detach_pub_alias(), _seed_from_cache(), _seed_prev1_only()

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

### Community 129 - "video/accel.py"
Cohesion: 0.60
Nodes (4): _patch_pipeline_latent_stats(), _denormalize_latents(), _get_stats(), _normalize_latents()

### Community 131 - "test_rw_lock_writer_waits_for_readers_and_blocks_new_readers"
Cohesion: 0.70
Nodes (5): test_rw_lock_writer_waits_for_readers_and_blocks_new_readers(), _reader1(), _reader2(), _record(), _writer()

### Community 132 - "use-is-mobile.ts"
Cohesion: 0.70
Nodes (4): getServerSnapshot(), getSnapshot(), subscribe(), useIsMobileStudio()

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
- **44 isolated node(s):** `RFC-8489`, `metamorph-engine`, `metamorph`, `Better Auth`, `Drizzle ORM` (+39 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1264 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **28 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `EngineSettings` connect `EngineSettings` to `VideoFrameOut`, `protocol.py`, `webrtc/manager.py`, `seedvc.py`, `.handle_offer`, `seedvc.py`, `protocol.py`, `_testing.py`, `webrtc/manager.py`, `mint_jwt`, `InstanceLifecycleManager`, `EngineSettings`, `engine-py/webrtc: gst peer`, `_testing.py`, `assets.py`, `session/manager.py`, `AuthError`, `test_gst_webrtc_end_to_end_h264_opus_datachannel_loopback`, `test_seedvc_defaults_use_light_vocal_polish_and_skip_reference_denoising`, `test_signaling_and_control.py`?**
  _High betweenness centrality (0.043) - this node is a cross-community bridge._
- **Are the 32 inferred relationships involving `EngineSettings` (e.g. with `create_app()` and `JWTAuthenticator`) actually correct?**
  _`EngineSettings` has 32 INFERRED edges - model-reasoned connections that need verification._
- **What connects `RFC-8489`, `metamorph-engine`, `metamorph` to the rest of the system?**
  _44 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `orchestrator/orchestrator.ts` be split into smaller, more focused modules?**
  _Cohesion score 0.06101914962674456 - nodes in this community are weakly interconnected._
- **Why does `GstWebRtcPeerTransport` connect `engine-py/webrtc: gst peer` to `VideoFrameOut`, `webrtc/manager.py`, `EngineSettings`, `codecs.py`, `EngineSettings`, `EngineSettings`, `engine-py/webrtc: gst peer`, `webrtc/manager.py`, `test_gst_webrtc_end_to_end_h264_opus_datachannel_loopback`, `AdaptiveBitrateController`?**
  _High betweenness centrality (0.020) - this node is a cross-community bridge._
- **Are the 11 inferred relationships involving `GstWebRtcPeerTransport` (e.g. with `EngineSettings` and `FrameFlags`) actually correct?**
  _`GstWebRtcPeerTransport` has 11 INFERRED edges - model-reasoned connections that need verification._
- **Should `API Assets & Errors` be split into smaller, more focused modules?**
  _Cohesion score 0.06896551724137931 - nodes in this community are weakly interconnected._