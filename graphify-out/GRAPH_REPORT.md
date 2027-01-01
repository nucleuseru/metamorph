# Graph Report - metamorph  (2027-01-01)

## Corpus Check
- 38 files · ~170,666 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 3227 nodes · 7298 edges · 153 communities (115 shown, 38 thin omitted)
- Extraction: 91% EXTRACTED · 9% INFERRED · 0% AMBIGUOUS · INFERRED: 664 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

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
- JoyAIVideoPipeline
- studio-view.tsx
- webrtc/manager.py
- Web Package Dependencies
- API Package Dependencies
- test_gating.py
- session-client.test.ts
- character-dialog.tsx
- _decode_audio_sync
- .handle_offer
- seedvc.py
- field.tsx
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
- engine-schemas.ts
- tests/video: test upscaler
- apps/infra: tsconfig
- _testing.py
- EngineSettings
- tests/video: test pipeline
- react
- Root: package
- Web Personas & Token Client
- session.py
- studio-view.tsx
- protocol.py
- video/accel.py
- seedvc.py
- importlib
- GstRuntime
- TemporalVideoPostProcessor
- _ensure_librosa_importable
- apps/web: components
- engine-py/webrtc: gst peer
- .github/workflows: engine docker
- character-dialog.tsx
- AuthError
- webrtc/manager.py
- _make_fake_torch
- scripts
- server.ts
- protocol.py
- video/accel.py
- ._configure_ice_servers
- tests/webrtc: test gst loopback
- EngineSessionManager
- mint_jwt
- Root: turbo
- cuda_graph_capture_guard
- AdaptiveBitrateController
- test_lavasr_enhancer_denoise_reference_and_upscale_handles_istft_tail_drop
- _ensure_librosa_importable
- Root: .oxlintrc
- packages/shared-ts
- _FakeTensor
- _install_fake_xvideo_modules
- test_seedvc_defaults_use_light_vocal_polish_and_skip_reference_denoising
- test_bt709_egress_packing_roundtrips_skin_and_foliage_colors
- mint_jwt
- turbo/generators: config
- _PyrLKTemporalStabilizer
- Root: tsconfig.base
- Web Personas & Token Client
- _PyTorch291Sim
- react
- docs: AGENTS
- server.ts
- ready
- video/test_pipeline.py
- _op
- .github/workflows: engine docker
- docs: engine
- test_cuda_graph_capture_replays_once_so_first_call_returns_computed_output
- packages/shared-ts: tsconfig.build
- docs: api
- engine-py/tests: test cuda guard
- video/accel.py
- _testing.py
- test_normalize_xlsr_wave_applies_cold_silence_variance_floor
- apps/infra: README
- Docs Web & Tooling Guide
- apps/web: tsconfig
- Root: docker compose
- _patch_graph_runner
- _testing.py
- .github/workflows: engine docker
- apps/api: tsconfig.build
- codecs.py
- .github/workflows: engine docker
- .github/workflows: engine docker
- Root: .oxfmtrc
- packages/shared-ts: tsconfig
- apps/api: tsconfig
- voice/accel.py
- engine-py/tests: testing
- test_compile_cache_tar_zst_roundtrip
- apps/web: tsconfig
- Docs Media & Video Architecture
- docs: api
- .github/workflows: engine docker
- Root: pnpm workspace
- video/accel.py
- video/accel.py
- codecs.py
- test_rw_lock_writer_waits_for_readers_and_blocks_new_readers
- use-is-mobile.ts
- studio-view.tsx
- Docs WebRTC & A/V Sync
- seedvc.py
- Docs Media & Video Architecture
- docs: engine
- codecs.py
- infra/scripts: deploy server
- engine-docker.yml CI/CD Workflow / Unified CUDA 12.8 Docker Image (apps/engine-py/Dockerfile)
- Docs Type Checkers
- Docs Engine Lifecycle State
- Root: pyproject
- apps/engine-py: pyproject

## God Nodes (most connected - your core abstractions)
1. `EngineSettings` - 66 edges
2. `_FakeTensor` - 59 edges
3. `RealtimeSessionClient` - 52 edges
4. `GstWebRtcPeerTransport` - 47 edges
5. `WebRtcSessionController` - 45 edges
6. `InstanceLifecycleManager` - 35 edges
7. `EngineStreamSession` - 35 edges
8. `VideoFrameOut` - 34 edges
9. `mint_jwt()` - 32 edges
10. `test_video_accel_frame0_streaming_and_partial_aware_inflight_accounting()` - 32 edges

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
- **Unified WebRTC A/V Media & Sync Flow** — docs_engine_voice_module, docs_engine_video_module, docs_engine_av_sync_aligner, docs_engine_webrtc_module, docs_engine_webrtc_signaling [EXTRACTED 1.00]
- **EdDSA JWKS Authentication Contract** — docs_engine_token_service, docs_engine_jwt_jwks_contract, docs_engine_jwt_authenticator, docs_engine_http_routes, docs_engine_webrtc_signaling [EXTRACTED 1.00]

## Communities (153 total, 38 thin omitted)

### Community 0 - "orchestrator/orchestrator.ts"
Cohesion: 0.05
Nodes (68): defaultOrchestratorConfig, OrchestratorConfigShape, ActiveSessionConflictError, InstanceNotFoundError, InstanceStateError, NoCapacityError, ProviderUnavailableError, StoreError (+60 more)

### Community 1 - "API Assets & Errors"
Cohesion: 0.07
Nodes (68): AssetListResponse, AssetsGroup, MediaAssetResponse, UploadAssetMultipart, BadGateway, BadRequest, Conflict, Forbidden (+60 more)

### Community 2 - "server.ts"
Cohesion: 0.05
Nodes (47): auth, AuthConfig, AuthInstance, AuthSession, createAuth(), createDrizzleDatabase(), isCrossSiteHttps(), schema (+39 more)

### Community 3 - "test_av_sync.py"
Cohesion: 0.06
Nodes (15): Track, _emit_cb(), _poll_thread(), TrackLatencyTracker, EngineAVSyncAligner, _HeldAudio, make_i420_frame(), _FakeClock (+7 more)

### Community 4 - "app-stage.ts"
Cohesion: 0.06
Nodes (53): app, env, AppStage, AppStageProps, ComputeStack, ComputeStackProps, config, StageName (+45 more)

### Community 5 - "RealtimeSessionClient"
Cohesion: 0.06
Nodes (15): applyOutboundVideoConstraints(), CameraConstraintOptions, clearMotionDegradationHint(), computeRms(), INITIAL_CONNECT_BACKOFF_MS, PendingIceCandidate, preferH264OnTransceiver(), preferLowLatencyOpusInSdp() (+7 more)

### Community 6 - "VideoFrameOut"
Cohesion: 0.06
Nodes (13): EngineSettings, _CpuI420Chunk, _Yuv420Frame, VideoFrameIn, VideoFrameOut, VideoGateEvent, VideoSession, VideoSessionConfig (+5 more)

### Community 7 - "protocol.py"
Cohesion: 0.06
Nodes (15): FrameFlags, AudioChunkIn, AudioChunkOut, AudioSessionConfig, VoicePipeline, VoiceSession, SimulatedVoicePipeline, SimulatedVoiceSession (+7 more)

### Community 8 - "webrtc/manager.py"
Cohesion: 0.07
Nodes (4): zero_sync_telemetry(), AUDIO_PUSH_CB, _HeldVideo, VIDEO_PUSH_CB

### Community 9 - "Modality"
Cohesion: 0.06
Nodes (43): engineSession, engineSigningKey, mediaAsset, persona, providerMachineStats, warmPoolInstance, account, jwks (+35 more)

### Community 10 - "voice/accel.py"
Cohesion: 0.07
Nodes (21): _BaseCudaGraphCache, CfmGraphCache, _run_step_graph(), compute_needed_hift_mel_frames(), configure_torch_cuda_backends(), fast_length_regulate(), fold_all_weight_norms(), HiftGraphCache (+13 more)

### Community 11 - "vastai.ts"
Cohesion: 0.06
Nodes (49): CacheUrlResolution, CacheUrlResolver, decodeProviderJson, GpuProvider, makeProviderRegistry(), ManagedProviderInstance, mapProviderHttpError(), normalizeGpuCacheSlug() (+41 more)

### Community 12 - "seedvc.py"
Cohesion: 0.06
Nodes (16): _decode_audio_sync(), LightVocalPolish, prepare_reference_audio(), _rbj_bandpass_zero_peak_sos(), _rbj_highpass_sos(), _rbj_peaking_sos(), resample_audio_linear(), soft_limit_audio() (+8 more)

### Community 13 - "JoyAIVideoPipeline"
Cohesion: 0.05
Nodes (15): default_vendor_dir(), _prepare_video_assets(), _apply_scheduler_shift(), _as_rgb_pil(), _configure_gpu_joyomni_env(), _JoyAIModules, _patch_joyai_compile_and_warmup(), _convert_conv3d_channels_last() (+7 more)

### Community 14 - "studio-view.tsx"
Cohesion: 0.09
Nodes (32): MobileStudioView(), MobileStudioViewProps, NativeModalSheet(), STUDIO_MODE_DESCRIPTIONS, StudioConfigState, StudioControls(), StudioControlsProps, StudioViewLayout (+24 more)

### Community 15 - "webrtc/manager.py"
Cohesion: 0.07
Nodes (9): get_settings(), JWTAuthenticator, LifecycleState, ConfigUpdateResponse, HealthResponse, ReadyResponse, SessionStatusResponse, ShutdownResponse (+1 more)

### Community 16 - "Web Package Dependencies"
Cohesion: 0.06
Nodes (45): nextConfig, dependencies, @base-ui/react@^1.9.0, better-auth@^1.7.27, class-variance-authority@^0.7.1, cn@^0.5.2, effect@^4.1.5, @metamorph/shared@workspace:* (+37 more)

### Community 17 - "API Package Dependencies"
Cohesion: 0.06
Nodes (43): dependencies, @aws-sdk/client-s3@^3.1175.0, @aws-sdk/s3-request-presigner@^3.1175.0, better-auth@^1.7.27, drizzle-orm@1.0.0-rc.6, effect@^4.1.5, @effect/platform-node@^4.1.5, @effect/sql-pg@^4.1.5 (+35 more)

### Community 18 - "test_gating.py"
Cohesion: 0.07
Nodes (9): SileroStreamingVad, _chunk_for_frames(), test_seedvc_record_infer_latency_aggregates_15_blocks(), test_silero_vad_fifo_slices_exact_512_sample_frames(), test_silero_vad_hysteresis_and_hangover_prevent_chatter(), test_silero_vad_incremental_feed_and_evaluate_matches_batch_is_speech_16k(), test_silero_vad_lookahead_window_keeps_speech_active_across_emission(), test_silero_vad_reset_clears_buffers_and_calls_reset_fn() (+1 more)

### Community 19 - "session-client.test.ts"
Cohesion: 0.05
Nodes (5): FakeDataChannel, FakeMediaStream, FakePeerConnection, FakeSender, FakeTrack

### Community 20 - "character-dialog.tsx"
Cohesion: 0.13
Nodes (29): Home(), HomeAuthView(), ALLOWED_AUDIO_TYPES, ALLOWED_IMAGE_TYPES, CharacterDialogProps, CharactersView(), handleToggleVoicePreview(), stopAudioPreview() (+21 more)

### Community 21 - "_decode_audio_sync"
Cohesion: 0.12
Nodes (10): AssetError, AssetLoader, _decode_image_sync(), test_base_asset_loader_blocks_ssrf_redirects_and_bad_content_length(), test_base_asset_loader_caps_streaming_body_without_content_length(), test_base_asset_loader_enforces_allowlist_and_limits(), test_base_asset_loader_fetches_and_decodes_base64(), test_base_asset_loader_resolve_bytes() (+2 more)

### Community 22 - ".handle_offer"
Cohesion: 0.10
Nodes (10): JWTClaims, _ActivePeer, WebRtcSessionController, _on_control_message(), _on_control_open(), _on_disconnected(), _supersede(), _poll_stats() (+2 more)

### Community 23 - "seedvc.py"
Cohesion: 0.11
Nodes (4): resample_audio_hq(), SeedVCVoicePipeline, SeedVCVoiceSession, _make_pipe()

### Community 24 - "field.tsx"
Cohesion: 0.09
Nodes (11): LifecycleConflictError, WebRtcIceCandidateRequest, WebRtcIceRestartRequest, WebRtcIceRestartResponse, WebRtcOkResponse, delete_webrtc_session(), post_webrtc_ice(), post_webrtc_ice_restart() (+3 more)

### Community 25 - "_testing.py"
Cohesion: 0.11
Nodes (11): _decode_wav_bytes_stdlib(), test_oversized_base64_audio_upload_returns_422(), test_partial_voice_config_patches_preserve_earlier_overrides(), test_voice_asset_loader_decodes_and_resamples(), test_voice_pod_streams_and_emits_speech_active_over_datachannel(), test_voice_worker_survives_transient_error_and_degrades_after_repeated_failures(), FakeWebRtcHub, build_voice_test_settings() (+3 more)

### Community 26 - "enhancer.py"
Cohesion: 0.09
Nodes (8): LavaSRGraphCache, _configure_lr_refiner(), _has_baked_lavasr_weights(), _invoke_enhance(), LavaSREnhancer, _bwe_eager(), _offline_local_snapshot(), _pad_to_multiple_1d()

### Community 27 - "webrtc/manager.py"
Cohesion: 0.10
Nodes (11): _configure_and_seed_compile_cache(), _configure_compile_cache_env(), _dir_has_files(), _ensure_video_models_downloaded(), _dl_joy(), _dl_mimo(), _pack_and_upload_compile_cache(), _read_compile_mode_marker() (+3 more)

### Community 28 - "mint_jwt"
Cohesion: 0.13
Nodes (15): build_engine_test_settings(), create_mock_engine_app(), _better_auth_token(), _jwks_app(), test_datachannel_auth_refresh_extends_expiry_past_initial_ttl(), test_http_auth_binds_first_user_when_user_id_unset(), test_http_auth_enforces_eddsa_claims_and_modalities(), test_http_auth_via_jwks() (+7 more)

### Community 29 - "Web Personas & Token Client"
Cohesion: 0.09
Nodes (30): queryKeys, useActiveSession(), useAssets(), useCreatePersona(), useCreateSession(), useDeleteAsset(), useDeletePersona(), useSessionDetail() (+22 more)

### Community 30 - "engine-schemas.ts"
Cohesion: 0.06
Nodes (30): BootstrapStatus, EngineControlClientAuthRefreshMessage, EngineControlClientNetworkStatsMessage, EngineControlClientPingMessage, EngineControlClientStopMessage, EngineControlClientTrackStateMessage, EngineControlClientUpdateConfigMessage, EngineControlServerAuthOkMessage (+22 more)

### Community 31 - "API Geo Macro Regions"
Cohesion: 0.11
Nodes (25): AF_COUNTRIES, APAC_COUNTRIES, countryToMacroRegion(), EU_COUNTRIES, expandPreferredRegions(), extractClientCountry(), GEO_COUNTRY_HEADERS, INVALID_COUNTRY_CODES (+17 more)

### Community 32 - ".warmup"
Cohesion: 0.11
Nodes (16): _cast_state_to_float32(), _file_size_or_none(), _from_pretrained_offline(), _has_local_hf_weights(), _load_seedvc_checkpoint(), _load_seedvc_state_dict(), _load_xlsr_model(), _normalize_xlsr_wave() (+8 more)

### Community 33 - "codecs.py"
Cohesion: 0.12
Nodes (10): create_h264_decoder(), create_video_encoder(), extract_i420_from_sample(), make_i420_gst_buffer(), _probe_gst_element(), probe_nvdec_h264(), probe_nvenc_h264(), set_enum_property_any() (+2 more)

### Community 34 - "studio-stage.tsx"
Cohesion: 0.18
Nodes (23): MediaDeviceSplitButton(), StudioStage(), formatTimer(), getSessionReadyMessage(), getStageStatusBadge(), isSessionProvisioningOrWarming(), StageStatusBadge, StudioCapturedMedia (+15 more)

### Community 35 - "engine-py/server: log forwarder"
Cohesion: 0.11
Nodes (6): configure_engine_logging(), run(), EngineLogForwarder, sign_log_batch(), test_log_forwarder_signs_and_ships_raw_lines_without_stripping(), _handler()

### Community 37 - "EngineSettings"
Cohesion: 0.09
Nodes (4): IceServerConfig, PeerCallbacks, _default_transport_factory(), FakeWebRtcPeerTransport

### Community 39 - "engine-schemas.ts"
Cohesion: 0.13
Nodes (24): decodeConfigUpdate, decodeJsonResponse(), decodeReady, decodeShutdown, decodeStatus, decodeWebRtcAnswer, decodeWebRtcIceRestart, decodeWebRtcOk (+16 more)

### Community 41 - "apps/infra: tsconfig"
Cohesion: 0.08
Nodes (25): compilerOptions, alwaysStrict, declaration, experimentalDecorators, inlineSourceMap, inlineSources, isolatedModules, lib (+17 more)

### Community 42 - "_testing.py"
Cohesion: 0.13
Nodes (9): create_app(), test_oversized_and_conflicting_image_uploads_return_422(), test_partial_video_config_patches_preserve_earlier_overrides(), test_video_pod_rv2v_and_hot_swap(), make_jpeg_bytes(), build_video_test_settings(), create_mock_video_app(), test_simulated_video_backend_auto_wires_and_reports_mock_health() (+1 more)

### Community 44 - "tests/video: test pipeline"
Cohesion: 0.08
Nodes (3): test_video_accel_frame0_streaming_and_partial_aware_inflight_accounting(), _denoise_chunk_graph(), request_stop()

### Community 45 - "react"
Cohesion: 0.19
Nodes (15): CharactersPage(), AppLayout(), StudioPage(), GoogleButton(), handleGoogleSignIn(), GoogleButtonProps, RequireAuth(), AppShell() (+7 more)

### Community 46 - "Root: package"
Cohesion: 0.11
Nodes (24): description, devDependencies, @effect/language-service@^0.87.5, @effect/tsgo@0.73.4, oxfmt@^0.79.0, oxlint@1.94.0, oxlint-tsgolint@7.0.2008, turbo@^2.11.13 (+16 more)

### Community 47 - "Web Personas & Token Client"
Cohesion: 0.13
Nodes (22): MintedIceServers, API_BASE_URL, ApiError, apiFetch(), closeWebRtcPeer(), getAsset(), getPersona(), MediaAsset (+14 more)

### Community 48 - "session.py"
Cohesion: 0.09
Nodes (3): get_session_status(), shutdown_instance(), update_session_config()

### Community 49 - "studio-view.tsx"
Cohesion: 0.14
Nodes (17): CharacterDialog(), handleSubmit(), handleUploadAudio(), handleUploadPhoto(), StudioView(), createCaptureRecord(), handleApplyPrompt(), handleCaptureOutputSnapshot() (+9 more)

### Community 50 - "protocol.py"
Cohesion: 0.10
Nodes (5): _default_video_pipeline(), _default_voice_pipeline(), EngineSessionManager, VideoPipeline, JoyAIVideoPipeline

### Community 51 - "video/accel.py"
Cohesion: 0.14
Nodes (15): _patch_streaming_session(), _cleanup_critical_event(), _decode_worker_prioritized(), _denoise_chunk_graph_deferred(), _dit_worker_deferred(), _encode_streaming_prompt(), _frames_to_tensor(), _get_critical_event() (+7 more)

### Community 52 - "seedvc.py"
Cohesion: 0.16
Nodes (4): _sosfilt_stateful(), StudioVocalChain, test_studio_vocal_chain_chunk_continuity_hpf_deesser_and_limiter(), test_studio_vocal_chain_vectorized_gain_curves_match_scalar_reference()

### Community 53 - "importlib"
Cohesion: 0.13
Nodes (8): _convert_state_dict(), main(), optimize_dit_checkpoint(), prepare_voice_models(), prune_xlsr(), main(), quantize_dit_state_dict(), _strip_known_prefixes()

### Community 54 - "GstRuntime"
Cohesion: 0.10
Nodes (7): lifespan(), _boot_sequence(), _run_async_boot(), assert_gstreamer_available(), GstRuntime, is_gstreamer_available(), _load_gst_modules()

### Community 55 - "TemporalVideoPostProcessor"
Cohesion: 0.13
Nodes (6): _cas_sharpen(), compute_aspect_crop_box(), TemporalVideoPostProcessor, test_compute_aspect_crop_box(), test_monochrome_micro_grain_is_deterministic_and_zero_chroma_noise(), test_postprocessor_applies_unified_720p_pipeline_across_all_resolutions()

### Community 56 - "_ensure_librosa_importable"
Cohesion: 0.10
Nodes (9): ensure_lavasr_importable(), _make_shim_module(), _ensure_dac_importable(), _ensure_librosa_importable(), _make_shim_module(), _slaney_mel_filterbank(), test_seedvc_librosa_mel_shim_overrides_installed_librosa(), test_seedvc_librosa_mel_shim_produces_slaney_filterbank() (+1 more)

### Community 57 - "apps/web: components"
Cohesion: 0.09
Nodes (21): aliases, components, hooks, lib, ui, utils, iconLibrary, menuAccent (+13 more)

### Community 59 - "engine-py/webrtc: gst peer"
Cohesion: 0.15
Nodes (10): apply_opus_ptime_to_sdp(), apply_video_bitrate_to_sdp(), embed_ice_candidates_in_sdp(), _on_answer_created(), _on_local_set(), _on_remote_set(), _on_answer_created(), _on_local_set() (+2 more)

### Community 60 - ".github/workflows: engine docker"
Cohesion: 0.10
Nodes (21): with, build-args, cache-dependency-glob, cache-from, cache-to, context, enable-cache, fetch-depth (+13 more)

### Community 61 - "character-dialog.tsx"
Cohesion: 0.14
Nodes (9): Field(), FieldDescription(), FieldLabel(), FieldSeparator(), fieldVariants, Input(), Label(), Separator() (+1 more)

### Community 63 - "webrtc/manager.py"
Cohesion: 0.13
Nodes (8): _as_finite_float(), extract_gst_stats_entries(), _collect_field(), _collect_inner(), parse_webrtc_stats_entries(), _to_plain_stat_value(), test_extract_gst_stats_entries_detaches_glib_enums_and_objects(), test_parse_webrtc_stats_entries_handles_rtcp_rr_and_fixed_point_ntp()

### Community 64 - "_make_fake_torch"
Cohesion: 0.11
Nodes (11): _FakeDevice, _make_fake_torch(), _avg_pool2d(), _conv2d(), _grid_sample(), __init__(), _interpolate(), _max_pool2d() (+3 more)

### Community 65 - "scripts"
Cohesion: 0.11
Nodes (19): scripts, build, dev, fallow, fallow:audit, format, format:check, format:py (+11 more)

### Community 66 - "server.ts"
Cohesion: 0.15
Nodes (11): ALLOWED_AUDIO_MIME, AUDIO_MIME_EXT, AudioProcessingError, AudioProcessorShape, makeAudioProcessor(), normalizeMime(), ProcessedRefAudio, RefAudioInput (+3 more)

### Community 68 - "video/accel.py"
Cohesion: 0.15
Nodes (11): _block_uses_gelu_tanh(), _embed_time_only(), _find_mlp_up_down_and_act(), load_prequantized_fp8_dit(), _load_pth_dit_low_ram(), _patch_dit_hot_loops(), _fast_block_forward(), _fast_transformer_forward() (+3 more)

### Community 70 - "tests/webrtc: test gst loopback"
Cohesion: 0.12
Nodes (3): test_gst_webrtc_end_to_end_h264_opus_datachannel_loopback(), _on_offer_pad(), _record_rtp_ssrc()

### Community 71 - "EngineSessionManager"
Cohesion: 0.12
Nodes (8): AudioStartConfig, BootstrapStatus, SessionConfigPatch, VideoStartConfig, WebRtcAnswerResponse, WebRtcAudioConfig, WebRtcOfferRequest, WebRtcVideoConfig

### Community 72 - "mint_jwt"
Cohesion: 0.18
Nodes (6): test_async_startup_failure_triggers_shutdown_webhook(), test_async_startup_serves_health_and_503_ready_while_warming(), test_disconnect_grace_timeout_and_reconnect_cancellation(), test_explicit_http_shutdown_triggers_teardown(), test_single_user_takeover_closes_stale_peer_without_disconnect_countdown(), WebhookRecorder

### Community 73 - "Root: turbo"
Cohesion: 0.12
Nodes (16): dependsOn, outputs, cache, persistent, futureFlags, experimentalPythonWorkspaces, dependsOn, $schema (+8 more)

### Community 74 - "cuda_graph_capture_guard"
Cohesion: 0.14
Nodes (7): cuda_graph_capture_guard(), cuda_rng_guard(), _CudaGraphCaptureRWLock, __call__(), test_rw_lock_allows_concurrent_readers(), test_rw_lock_reader_reentrancy_does_not_deadlock_with_waiting_writer(), test_rw_lock_writer_reentrancy_and_no_upgrade()

### Community 75 - "AdaptiveBitrateController"
Cohesion: 0.15
Nodes (5): AbrDecision, AdaptiveBitrateController, compute_opus_fec_loss_pct(), NetworkFeedback, test_adaptive_bitrate_aimd_drops_fast_and_recovers_gradually()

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
Cohesion: 0.14
Nodes (9): __init__(), __init__(), __init__(), test_seedvc_defaults_use_light_vocal_polish_and_skip_reference_denoising(), device(), __getitem__(), mean(), __sub__() (+1 more)

### Community 84 - "mint_jwt"
Cohesion: 0.14
Nodes (5): test_apply_opus_ptime_to_sdp_configures_low_latency_framing(), test_assert_gstreamer_available_reports_missing_elements_and_version(), test_load_gst_modules_imports_gi_repository_namespaces_via_meta_path(), test_low_latency_engine_settings_defaults(), test_webrtc_ice_candidate_and_disconnect_transitions_to_grace()

### Community 85 - "turbo/generators: config"
Cohesion: 0.30
Nodes (13): assertValid(), findExistingTsPackageByName(), generator(), getRepoRoot(), getTsPackageShortName(), normalizePyBaseName(), normalizeTsInput(), runWorkspaceSync() (+5 more)

### Community 87 - "Root: tsconfig.base"
Cohesion: 0.15
Nodes (13): compilerOptions, esModuleInterop, forceConsistentCasingInFileNames, isolatedModules, module, moduleResolution, noUncheckedIndexedAccess, plugins (+5 more)

### Community 88 - "Web Personas & Token Client"
Cohesion: 0.35
Nodes (12): CreatePersonaInput, PersonaRecord, UpdatePersonaInput, CreatePersonaInput, CreateSessionInput, HotSwapConfigInput, SessionInitialConfig, SessionTokenResponse (+4 more)

### Community 90 - "react"
Cohesion: 0.20
Nodes (8): @tanstack/react-query@^5.90.0, inter, jetbrainsMono, metadata, RootLayout(), viewport, Providers(), @tanstack/react-query

### Community 91 - "docs: AGENTS"
Cohesion: 0.20
Nodes (8): metamorph, pnpm, uv, Expo Dark System, Inter, JetBrains Mono, Turborepo Package Generators, Turborepo

### Community 92 - "server.ts"
Cohesion: 0.25
Nodes (9): ObjectStorageShape, PutObjectInput, SignedUploadUrlInput, SignedUrlInput, signLocalDownload(), StorageError, StoredObject, verifyLocalDownload() (+1 more)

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
Cohesion: 0.28
Nodes (5): no_inference_mode(), test_no_inference_mode_enters_inference_false_before_no_grad(), _get(), _inference_mode(), _no_grad()

### Community 102 - "video/accel.py"
Cohesion: 0.22
Nodes (3): install_joyai_runtime_hooks(), _patch_sgl_fused_ops(), _patch_vae_rng_guard()

### Community 103 - "_testing.py"
Cohesion: 0.44
Nodes (5): _create_dual_app(), test_dual_engine_rejects_unauthorized_modality_in_token(), test_dual_modality_health_ready_status(), test_dual_modality_webrtc_streaming_and_hotswap(), mint_jwt()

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

### Community 130 - "codecs.py"
Cohesion: 0.40
Nodes (3): format_stun_uri(), format_turn_uri(), test_turn_and_stun_uri_percent_encoding()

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
- **44 isolated node(s):** `metamorph`, `metamorph-engine`, `RFC-8489`, `Engine Lifecycle Webhook Endpoint`, `tsc (TypeScript 7)` (+39 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1334 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **38 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `EngineSettings` connect `VideoFrameOut` to `protocol.py`, `webrtc/manager.py`, `seedvc.py`, `JoyAIVideoPipeline`, `webrtc/manager.py`, `_decode_audio_sync`, `.handle_offer`, `seedvc.py`, `_testing.py`, `mint_jwt`, `InstanceLifecycleManager`, `EngineSettings`, `engine-py/webrtc: gst peer`, `_testing.py`, `protocol.py`, `AuthError`, `protocol.py`, `._configure_ice_servers`, `tests/webrtc: test gst loopback`, `test_seedvc_defaults_use_light_vocal_polish_and_skip_reference_denoising`, `mint_jwt`?**
  _High betweenness centrality (0.070) - this node is a cross-community bridge._
- **Are the 32 inferred relationships involving `EngineSettings` (e.g. with `create_app()` and `JWTAuthenticator`) actually correct?**
  _`EngineSettings` has 32 INFERRED edges - model-reasoned connections that need verification._
- **What connects `metamorph`, `metamorph-engine`, `RFC-8489` to the rest of the system?**
  _44 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `orchestrator/orchestrator.ts` be split into smaller, more focused modules?**
  _Cohesion score 0.05352743561030235 - nodes in this community are weakly interconnected._
- **Why does `EngineSessionManager` connect `protocol.py` to `VideoFrameOut`, `webrtc/manager.py`, `JoyAIVideoPipeline`, `webrtc/manager.py`, `.handle_offer`, `_testing.py`, `session.py`, `EngineSessionManager`?**
  _High betweenness centrality (0.020) - this node is a cross-community bridge._
- **Are the 19 inferred relationships involving `_FakeTensor` (e.g. with `test_lavasr_enhancer_denoise_reference_and_upscale_handles_istft_tail_drop()` and `enhance()`) actually correct?**
  _`_FakeTensor` has 19 INFERRED edges - model-reasoned connections that need verification._
- **Should `API Assets & Errors` be split into smaller, more focused modules?**
  _Cohesion score 0.07110398289227479 - nodes in this community are weakly interconnected._