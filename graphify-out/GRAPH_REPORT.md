# Graph Report - metamorph  (2026-12-30)

## Corpus Check
- 257 files · ~170,202 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 24 file(s) not represented in the graph (top: (none) 12, .hbs 5, .example 2)

## Summary
- 3219 nodes · 7536 edges · 143 communities (110 shown, 33 thin omitted)
- Extraction: 91% EXTRACTED · 9% INFERRED · 0% AMBIGUOUS · INFERRED: 699 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `6a2191fe`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- EngineSessionManager
- vastai.ts
- orchestrator/orchestrator.ts
- Engine Media Track Session
- test_voice_session.py
- Infra CDK App & Stage
- API Assets & Errors
- Web Personas & Token Client
- domain.ts
- EngineSettings
- studio-view.tsx
- RealtimeSessionClient
- studio-controls.tsx
- _configure_and_seed_compile_cache
- API Database Schema
- _patch_joyai_compile_and_warmup
- webrtc/manager.py
- Engine FakeTensor Test Helpers
- Web Character Dialog UI
- AudioChunkIn
- video/accel.py
- API Package Dependencies
- post_webrtc_offer
- joyai.py
- Web Package Dependencies
- _patch_graph_runner
- API Geo Macro Regions
- engine-py/session: assets
- studio-stage.tsx
- dsp.py
- react
- voice/accel.py
- test_lavasr_enhancer_direct_48k_bwe_configures_fast_lr_merge_and_handles_tail_drop
- create_app
- engine-py/webrtc: gst peer
- enhancer.py
- seedvc.py
- FakePeerConnection
- engine-schemas.ts
- _testing.py
- AudioChunkIn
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
- gst_peer.py
- prepare_voice_models.py
- apps/web: components
- engine-tokens.ts
- engine-py/webrtc: abr
- .github/workflows: engine docker
- tests/video: test upscaler
- LifecycleState
- test_upscaler.py
- Root: package
- test_cuda_guard.py
- get_session_status
- SpanVideoUpscaler
- test_gating.py
- tests/webrtc: test gst loopback
- Root: turbo
- VideoFrameOut
- EngineStreamSession
- test_lavasr_enhancer_denoise_reference_and_upscale_handles_istft_tail_drop
- Root: .oxlintrc
- packages/shared-ts
- tests/video: test upscaler
- test_normalize_xlsr_wave_applies_cold_silence_variance_floor
- _FakeConv2d
- turbo/generators: config
- Root: tsconfig.base
- docs: api
- audio-processor.ts
- test_bt709_egress_packing_roundtrips_skin_and_foliage_colors
- docs: AGENTS
- docs: engine
- test_gst_loopback.py
- .github/workflows: engine docker
- engine-api.test.ts
- codecs.py
- JWTAuthenticator
- packages/shared-ts: tsconfig.build
- apps/infra: README
- apps/web: tsconfig
- Root: docker compose
- Docs Media & Video Architecture
- engine-py/video: upscaler
- Docs Web & Tooling Guide
- .github/workflows: engine docker
- apps/api: tsconfig.build
- test_apply_scheduler_shift_and_startup_settle_gate
- test_light_vocal_polish_chunk_continuity_hpf_transparency_and_limiter
- .github/workflows: engine docker
- .github/workflows: engine docker
- Root: .oxfmtrc
- EngineSettings
- packages/shared-ts: tsconfig
- apps/api: tsconfig
- engine-py/tests: test cuda guard
- engine-py/tests: testing
- tests/video: test upscaler
- test_cuda_graph_capture_replays_once_so_first_call_returns_computed_output
- apps/web: tsconfig
- .github/workflows: engine docker
- Root: pnpm workspace
- lifespan
- VideoPipeline
- test_seedvc_defaults_use_light_vocal_polish_and_skip_reference_denoising
- Docs WebRTC & A/V Sync
- video/test_pipeline.py
- infra/scripts: deploy server
- Docs Engine Lifecycle State
- Docs Type Checkers
- Root: pyproject
- apps/engine-py: pyproject
- .__init__
- .from_pretrained
- test_dual_modality_session.py
- storage.ts
- test_signaling_and_control.py
- seedvc.py
- scripts
- ensure_lavasr_importable
- JoyAIVideoPipeline
- _testing.py

## God Nodes (most connected - your core abstractions)
1. `EngineSettings` - 66 edges
2. `RealtimeSessionClient` - 53 edges
3. `GstWebRtcPeerTransport` - 52 edges
4. `StudioView()` - 50 edges
5. `WebRtcSessionController` - 45 edges
6. `_FakeTensor` - 43 edges
7. `EngineSessionManager` - 41 edges
8. `EngineStreamSession` - 39 edges
9. `InstanceLifecycleManager` - 35 edges
10. `VideoFrameOut` - 35 edges

## Surprising Connections (you probably didn't know these)
- `CreateMediaAssetInput` --references--> `AssetKind`  [EXTRACTED]
  apps/api/src/repositories/assets.ts → packages/shared-ts/src/domain.ts
- `SessionIceServersResponse` --references--> `IceServerConfig`  [EXTRACTED]
  apps/web/src/lib/api-client.ts → packages/shared-ts/src/engine-schemas.ts
- `@metamorph/web` --implements--> `Expo Dark System`  [INFERRED]
  docs/web.md → DESIGN.md
- `CreateSessionInput` --references--> `ProviderName`  [EXTRACTED]
  apps/web/src/lib/api-client.ts → packages/shared-ts/src/domain.ts
- `SessionDetail` --references--> `OrchestratedSessionStatus`  [EXTRACTED]
  apps/web/src/lib/api-client.ts → packages/shared-ts/src/domain.ts

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **AWS CDK API Infrastructure Stacks** — apps_infra_readme_infra, apps_infra_readme_network_stack, apps_infra_readme_storage_stack, apps_infra_readme_database_stack, apps_infra_readme_compute_stack [EXTRACTED 1.00]
- **Polyglot Monorepo Tooling Stack** — docs_monorepo_turborepo, agents_pnpm, agents_uv, docs_tooling_oxfmt, docs_tooling_oxlint, docs_tooling_tsc, docs_tooling_ruff, docs_tooling_ty [EXTRACTED 1.00]
- **Real-Time WebRTC Signaling, Auth & TURN Flow** — docs_api_sessions_endpoints, docs_api_engine_token_service, docs_api_turn_service, docs_monorepo_coturn, docs_engine_jwt_authenticator, docs_engine_webrtc_module [EXTRACTED 1.00]

## Communities (143 total, 33 thin omitted)

### Community 0 - "EngineSessionManager"
Cohesion: 0.16
Nodes (3): AudioStartConfig, VideoStartConfig, EngineSessionManager

### Community 1 - "vastai.ts"
Cohesion: 0.09
Nodes (29): CacheUrlResolver, normalizeGpuCacheSlug(), clamp(), computeTelemetryMultiplier(), decodeVastCreate, decodeVastList, decodeVastSearch, decodeVastShow (+21 more)

### Community 2 - "orchestrator/orchestrator.ts"
Cohesion: 0.07
Nodes (58): ActiveSessionConflictError, InstanceNotFoundError, NoCapacityError, ProviderUnavailableError, StoreError, WebhookVerificationError, OrchestratorEventBus, OrchestratorEventBusShape (+50 more)

### Community 3 - "Engine Media Track Session"
Cohesion: 0.08
Nodes (12): Track, TrackLatencyTracker, EngineAVSyncAligner, make_i420_frame(), _FakeClock, test_audio_slice_ms_20_override_preserves_20ms_slices(), test_chunk_start_video_egress_eliminates_phantom_jitter_and_origin_drift(), test_dual_track_holds_faster_video_to_match_slower_audio() (+4 more)

### Community 4 - "test_voice_session.py"
Cohesion: 0.11
Nodes (12): create_app(), test_oversized_base64_audio_upload_returns_422(), test_partial_voice_config_patches_preserve_earlier_overrides(), test_voice_asset_loader_decodes_and_resamples(), test_voice_pod_streams_and_emits_speech_active_over_datachannel(), test_voice_worker_survives_transient_error_and_degrades_after_repeated_failures(), test_simulated_video_backend_auto_wires_and_reports_mock_health(), build_voice_test_settings() (+4 more)

### Community 5 - "Infra CDK App & Stage"
Cohesion: 0.06
Nodes (53): app, env, AppStage, AppStageProps, ComputeStack, ComputeStackProps, config, StageName (+45 more)

### Community 6 - "API Assets & Errors"
Cohesion: 0.07
Nodes (68): AssetListResponse, AssetsGroup, MediaAssetResponse, UploadAssetMultipart, BadGateway, BadRequest, Conflict, Forbidden (+60 more)

### Community 7 - "Web Personas & Token Client"
Cohesion: 0.06
Nodes (53): useAssets(), useCreateSession(), useDeleteAsset(), useDeletePersona(), usePersonas(), useSessionDetail(), useSessionEngineStatus(), useSessions() (+45 more)

### Community 8 - "domain.ts"
Cohesion: 0.22
Nodes (8): SessionConnectionInfo, SessionConfigUpdatedEvent, SessionConnectionMode, SessionFailedEvent, SessionReadyEvent, SessionStatusEvent, SessionStoppedEvent, TERMINAL_SESSION_STATUSES

### Community 9 - "EngineSettings"
Cohesion: 0.08
Nodes (8): _default_voice_pipeline(), AudioSessionConfig, VoicePipeline, VoiceSession, SimulatedVoicePipeline, _sine(), test_simulated_voice_converts_speech_and_passthrough(), test_simulated_voice_vad_silence_and_resampling()

### Community 10 - "studio-view.tsx"
Cohesion: 0.07
Nodes (34): handleSubmit(), handleUploadAudio(), handleUploadPhoto(), StudioViewLayout, DEFAULT_CONFIG, SESSION_STATUS_RANK, StudioView(), createCaptureRecord() (+26 more)

### Community 11 - "RealtimeSessionClient"
Cohesion: 0.09
Nodes (3): clearMotionDegradationHint(), preferLowLatencyOpusInSdp(), RealtimeSessionClient

### Community 12 - "studio-controls.tsx"
Cohesion: 0.16
Nodes (23): Home(), HomeAuthView(), StudioConfigState, StudioControls(), StudioControlsProps, handleSelectCharacter(), AlertTitle(), Card() (+15 more)

### Community 13 - "_configure_and_seed_compile_cache"
Cohesion: 0.11
Nodes (10): _configure_and_seed_compile_cache(), _configure_compile_cache_env(), _dir_has_files(), _ensure_video_models_downloaded(), _dl_joy(), _dl_mimo(), _read_compile_mode_marker(), _resolve_video_compile_mode() (+2 more)

### Community 14 - "API Database Schema"
Cohesion: 0.12
Nodes (22): auth, AuthConfig, createAuth(), isCrossSiteHttps(), relations, schema, AssetRepositoryShape, CreateMediaAssetInput (+14 more)

### Community 15 - "_patch_joyai_compile_and_warmup"
Cohesion: 0.25
Nodes (6): _patch_joyai_compile_and_warmup(), _convert_conv3d_channels_last(), _maybe_setup_decode(), _maybe_setup_encode(), _maybe_setup_encode_dynamic(), _save_orig_encode()

### Community 16 - "webrtc/manager.py"
Cohesion: 0.08
Nodes (14): LifecycleConflictError, BootstrapStatus, ConfigUpdateResponse, SessionConfigPatch, SessionStatusResponse, ShutdownResponse, WebRtcAnswerResponse, WebRtcAudioConfig (+6 more)

### Community 17 - "Engine FakeTensor Test Helpers"
Cohesion: 0.07
Nodes (14): _FakeTensor, _install_fake_xvideo_modules(), __call__(), __init__(), sample(), _make_voice_caches(), __call__(), _PyTorch291Sim (+6 more)

### Community 18 - "Web Character Dialog UI"
Cohesion: 0.09
Nodes (37): ALLOWED_AUDIO_TYPES, ALLOWED_IMAGE_TYPES, CharacterDialog(), CharacterDialogProps, CharactersView(), handleToggleVoicePreview(), stopAudioPreview(), Alert() (+29 more)

### Community 19 - "AudioChunkIn"
Cohesion: 0.14
Nodes (8): FrameFlags, AudioChunkIn, AudioChunkOut, SimulatedVoiceSession, test_seedvc_push_audio_feeds_vad_incrementally_and_resets_on_pts_jump(), _fake_process(), test_seedvc_push_audio_resyncs_pts_across_dropped_chunks(), _fake_process()

### Community 20 - "video/accel.py"
Cohesion: 0.08
Nodes (18): _block_uses_gelu_tanh(), _embed_time_only(), _find_mlp_up_down_and_act(), install_joyai_runtime_hooks(), load_prequantized_fp8_dit(), _load_pth_dit_low_ram(), _patch_dit_hot_loops(), _fast_block_forward() (+10 more)

### Community 21 - "API Package Dependencies"
Cohesion: 0.06
Nodes (43): dependencies, @aws-sdk/client-s3@^3.1175.0, @aws-sdk/s3-request-presigner@^3.1175.0, better-auth@^1.7.27, drizzle-orm@1.0.0-rc.6, effect@^4.1.5, @effect/platform-node@^4.1.5, @effect/sql-pg@^4.1.5 (+35 more)

### Community 22 - "post_webrtc_offer"
Cohesion: 0.13
Nodes (6): delete_webrtc_session(), post_webrtc_ice(), post_webrtc_ice_restart(), post_webrtc_offer(), WebRtcNotReadyError, WebRtcPeerNotFoundError

### Community 23 - "joyai.py"
Cohesion: 0.08
Nodes (9): main(), quantize_dit_state_dict(), _strip_known_prefixes(), _CpuI420Chunk, _Yuv420Frame, _pack_and_upload_compile_cache(), _configure_gpu_joyomni_env(), _PreparedVideoAssets (+1 more)

### Community 24 - "Web Package Dependencies"
Cohesion: 0.07
Nodes (38): nextConfig, dependencies, @base-ui/react@^1.9.0, better-auth@^1.7.27, class-variance-authority@^0.7.1, cn@^0.5.2, effect@^4.1.5, @metamorph/shared@workspace:* (+30 more)

### Community 25 - "_patch_graph_runner"
Cohesion: 0.20
Nodes (10): _patch_graph_runner(), _capture_hoisted_txt(), run_commit(), run_denoise(), run_denoise_phase(), run_store(), run_store_commit_phase(), _detach_pub_alias() (+2 more)

### Community 26 - "API Geo Macro Regions"
Cohesion: 0.09
Nodes (31): AF_COUNTRIES, APAC_COUNTRIES, countryToMacroRegion(), EU_COUNTRIES, expandPreferredRegions(), extractClientCountry(), GEO_COUNTRY_HEADERS, getClientCountryFromRequest (+23 more)

### Community 27 - "engine-py/session: assets"
Cohesion: 0.16
Nodes (7): test_base_asset_loader_blocks_ssrf_redirects_and_bad_content_length(), test_base_asset_loader_caps_streaming_body_without_content_length(), test_base_asset_loader_enforces_allowlist_and_limits(), test_base_asset_loader_fetches_and_decodes_base64(), test_base_asset_loader_resolve_bytes(), StaticAssetTransport, test_low_latency_engine_settings_defaults()

### Community 28 - "studio-stage.tsx"
Cohesion: 0.12
Nodes (34): MobileStudioView(), handleShareOrSaveCapture(), MobileStudioViewProps, NativeModalSheet(), STUDIO_MODE_DESCRIPTIONS, MediaDeviceSplitButton(), StudioStage(), StudioStageProps (+26 more)

### Community 29 - "dsp.py"
Cohesion: 0.09
Nodes (9): _rbj_bandpass_zero_peak_sos(), _rbj_highpass_sos(), _rbj_peaking_sos(), resample_audio_linear(), soft_limit_audio(), _sosfilt_stateful(), StudioVocalChain, test_studio_vocal_chain_chunk_continuity_hpf_deesser_and_limiter() (+1 more)

### Community 30 - "react"
Cohesion: 0.11
Nodes (22): @tanstack/react-query@^5.90.0, CharactersPage(), AppLayout(), StudioPage(), inter, jetbrainsMono, metadata, RootLayout() (+14 more)

### Community 31 - "voice/accel.py"
Cohesion: 0.07
Nodes (21): cuda_graph_capture_guard(), no_inference_mode(), _BaseCudaGraphCache, CfmGraphCache, _run_step_graph(), configure_torch_cuda_backends(), HiftGraphCache, _is_real_hift_generator() (+13 more)

### Community 33 - "create_app"
Cohesion: 0.19
Nodes (7): test_oversized_and_conflicting_image_uploads_return_422(), test_partial_video_config_patches_preserve_earlier_overrides(), test_video_asset_loader_decodes_url_and_base64(), test_video_pod_rv2v_and_hot_swap(), FakeWebRtcHub, build_video_test_settings(), create_mock_video_app()

### Community 34 - "engine-py/webrtc: gst peer"
Cohesion: 0.07
Nodes (5): IceServerConfig, format_stun_uri(), format_turn_uri(), WebRtcPeerTransport, test_turn_and_stun_uri_percent_encoding()

### Community 36 - "seedvc.py"
Cohesion: 0.09
Nodes (15): fold_all_weight_norms(), _cast_state_to_float32(), _file_size_or_none(), _from_pretrained_offline(), _has_local_hf_weights(), _load_seedvc_checkpoint(), _load_seedvc_state_dict(), _load_xlsr_model() (+7 more)

### Community 37 - "FakePeerConnection"
Cohesion: 0.05
Nodes (5): FakeDataChannel, FakeMediaStream, FakePeerConnection, FakeSender, FakeTrack

### Community 38 - "engine-schemas.ts"
Cohesion: 0.05
Nodes (54): decodeConfigUpdate, decodeJsonResponse(), decodeReady, decodeShutdown, decodeStatus, decodeWebRtcAnswer, decodeWebRtcIceRestart, decodeWebRtcOk (+46 more)

### Community 39 - "_testing.py"
Cohesion: 0.12
Nodes (17): build_engine_test_settings(), create_mock_engine_app(), _jwks_app(), test_http_auth_binds_first_user_when_user_id_unset(), test_no_verification_key_configured_rejects_tokens(), test_async_startup_failure_triggers_shutdown_webhook(), test_async_startup_serves_health_and_503_ready_while_warming(), test_disconnect_grace_timeout_and_reconnect_cancellation() (+9 more)

### Community 40 - "AudioChunkIn"
Cohesion: 0.12
Nodes (5): LightVocalPolish, resample_audio_hq(), SeedVCVoicePipeline, SeedVCVoiceSession, _make_pipe()

### Community 41 - "engine-py/webrtc: gst peer"
Cohesion: 0.10
Nodes (14): apply_opus_ptime_to_sdp(), embed_ice_candidates_in_sdp(), OfferMediaInfo, parse_offer_sdp_codecs(), _on_answer_created(), _on_local_set(), _on_remote_set(), _on_answer_created() (+6 more)

### Community 44 - "engine-py/server: log forwarder"
Cohesion: 0.10
Nodes (6): configure_engine_logging(), run(), EngineLogForwarder, sign_log_batch(), test_log_forwarder_signs_and_ships_raw_lines_without_stripping(), _handler()

### Community 45 - "engine-py/webrtc: gst peer"
Cohesion: 0.15
Nodes (3): extract_i420_from_sample(), GstWebRtcPeerTransport, _update()

### Community 46 - "apps/infra: tsconfig"
Cohesion: 0.08
Nodes (25): compilerOptions, alwaysStrict, declaration, experimentalDecorators, inlineSourceMap, inlineSources, isolatedModules, lib (+17 more)

### Community 47 - "Root: package"
Cohesion: 0.11
Nodes (24): description, devDependencies, @effect/language-service@^0.87.5, @effect/tsgo@0.73.4, oxfmt@^0.79.0, oxlint@1.94.0, oxlint-tsgolint@7.0.2008, turbo@^2.11.13 (+16 more)

### Community 48 - "engine-py/webrtc: manager"
Cohesion: 0.11
Nodes (10): JWTClaims, _ActivePeer, WebRtcSessionController, _on_control_message(), _on_control_open(), _on_disconnected(), _supersede(), _poll_stats() (+2 more)

### Community 49 - "engine-py/video: accel"
Cohesion: 0.13
Nodes (18): _patch_streaming_session(), _cleanup_critical_event(), _decode_worker_prioritized(), _denoise_chunk_graph_deferred(), _dit_worker_deferred(), _encode_streaming_prompt(), _frames_to_tensor(), _get_critical_event() (+10 more)

### Community 50 - "FakeWebRtcPeerTransport"
Cohesion: 0.09
Nodes (3): PeerCallbacks, _default_transport_factory(), FakeWebRtcPeerTransport

### Community 51 - "gst_peer.py"
Cohesion: 0.12
Nodes (6): get_settings(), ModalityForbiddenError, zero_sync_telemetry(), AUDIO_PUSH_CB, _HeldAudio, VIDEO_PUSH_CB

### Community 52 - "prepare_voice_models.py"
Cohesion: 0.23
Nodes (5): _convert_state_dict(), main(), optimize_dit_checkpoint(), prepare_voice_models(), prune_xlsr()

### Community 53 - "apps/web: components"
Cohesion: 0.09
Nodes (21): aliases, components, hooks, lib, ui, utils, iconLibrary, menuAccent (+13 more)

### Community 54 - "engine-tokens.ts"
Cohesion: 0.07
Nodes (41): engineSession, engineSigningKey, mediaAsset, persona, providerMachineStats, warmPoolInstance, account, jwks (+33 more)

### Community 55 - "engine-py/webrtc: abr"
Cohesion: 0.07
Nodes (14): AbrDecision, AdaptiveBitrateController, _as_finite_float(), compute_opus_fec_loss_pct(), extract_gst_stats_entries(), _collect_field(), _collect_inner(), NetworkFeedback (+6 more)

### Community 56 - ".github/workflows: engine docker"
Cohesion: 0.10
Nodes (21): with, build-args, cache-dependency-glob, cache-from, cache-to, context, enable-cache, fetch-depth (+13 more)

### Community 58 - "LifecycleState"
Cohesion: 0.13
Nodes (5): LifecycleState, HealthResponse, ReadyResponse, health(), ready()

### Community 59 - "test_upscaler.py"
Cohesion: 0.16
Nodes (11): _install_fake_modules(), _make_fake_torch(), _avg_pool2d(), _isfinite(), _pad(), _make_identity_span_state_dict(), test_span_forward_normalizes_input_without_denormalizing_output(), test_span_upscaler_calibration_probe_and_upscale_pipeline() (+3 more)

### Community 60 - "Root: package"
Cohesion: 0.11
Nodes (19): scripts, build, dev, fallow, fallow:audit, format, format:check, format:py (+11 more)

### Community 61 - "test_cuda_guard.py"
Cohesion: 0.09
Nodes (12): cuda_rng_guard(), _CudaGraphCaptureRWLock, _patch_vae_rng_guard(), _guarded_sample(), test_rw_lock_allows_concurrent_readers(), test_rw_lock_reader_reentrancy_does_not_deadlock_with_waiting_writer(), test_rw_lock_writer_reentrancy_and_no_upgrade(), test_rw_lock_writer_waits_for_readers_and_blocks_new_readers() (+4 more)

### Community 62 - "get_session_status"
Cohesion: 0.13
Nodes (3): get_session_status(), shutdown_instance(), update_session_config()

### Community 63 - "SpanVideoUpscaler"
Cohesion: 0.09
Nodes (7): compute_aspect_crop_box(), _cuda_native_bf16_supported(), _PreSrChunkSeamSmoother, SpanVideoUpscaler, _TemporalDetailStabilizer, _unwrap_state_dict(), test_compute_aspect_crop_box()

### Community 64 - "test_gating.py"
Cohesion: 0.07
Nodes (9): SileroStreamingVad, _chunk_for_frames(), test_seedvc_record_infer_latency_aggregates_15_blocks(), test_silero_vad_fifo_slices_exact_512_sample_frames(), test_silero_vad_hysteresis_and_hangover_prevent_chatter(), test_silero_vad_incremental_feed_and_evaluate_matches_batch_is_speech_16k(), test_silero_vad_lookahead_window_keeps_speech_active_across_emission(), test_silero_vad_reset_clears_buffers_and_calls_reset_fn() (+1 more)

### Community 65 - "tests/webrtc: test gst loopback"
Cohesion: 0.11
Nodes (3): test_gst_webrtc_end_to_end_h264_opus_datachannel_loopback(), _on_offer_pad(), _record_rtp_ssrc()

### Community 66 - "Root: turbo"
Cohesion: 0.12
Nodes (16): dependsOn, outputs, cache, persistent, futureFlags, experimentalPythonWorkspaces, dependsOn, $schema (+8 more)

### Community 67 - "VideoFrameOut"
Cohesion: 0.07
Nodes (12): VideoFrameIn, VideoFrameOut, VideoGateEvent, VideoSession, VideoSessionConfig, JoyAIVideoSession, SimulatedVideoPipeline, SimulatedVideoSession (+4 more)

### Community 68 - "EngineStreamSession"
Cohesion: 0.10
Nodes (4): SyncTelemetry, EngineStreamSession, _emit_cb(), _poll_thread()

### Community 70 - "Root: .oxlintrc"
Cohesion: 0.12
Nodes (15): categories, correctness, suspicious, env, builtin, ignorePatterns, rootDir, overrides (+7 more)

### Community 71 - "packages/shared-ts"
Cohesion: 0.14
Nodes (15): dependencies, effect@^4.1.5, devDependencies, @types/node@^26.6.6, exports, effect, @types/node, name (+7 more)

### Community 72 - "tests/video: test upscaler"
Cohesion: 0.15
Nodes (4): _FakeModule, _FakePixelShuffle, _FakeSequential, _FakeSiLU

### Community 73 - "test_normalize_xlsr_wave_applies_cold_silence_variance_floor"
Cohesion: 0.17
Nodes (3): _normalize_xlsr_wave(), semantic_fn(), test_normalize_xlsr_wave_applies_cold_silence_variance_floor()

### Community 74 - "_FakeConv2d"
Cohesion: 0.29
Nodes (4): _conv2d_np(), _FakeConv2d, _interpolate(), _resize_np()

### Community 75 - "turbo/generators: config"
Cohesion: 0.30
Nodes (13): assertValid(), findExistingTsPackageByName(), generator(), getRepoRoot(), getTsPackageShortName(), normalizePyBaseName(), normalizeTsInput(), runWorkspaceSync() (+5 more)

### Community 76 - "Root: tsconfig.base"
Cohesion: 0.15
Nodes (13): compilerOptions, esModuleInterop, forceConsistentCasingInFileNames, isolatedModules, module, moduleResolution, noUncheckedIndexedAccess, plugins (+5 more)

### Community 77 - "docs: api"
Cohesion: 0.20
Nodes (12): apps/api AGENTS.md, Better Auth, Drizzle ORM, Effect v4, EngineTokenService, @metamorph/api, GPU Engine Orchestrator, Real-Time Sessions & WebRTC API (/sessions) (+4 more)

### Community 78 - "audio-processor.ts"
Cohesion: 0.08
Nodes (21): ProviderInstanceStatus, ProvisionedInstance, LocalProcessRecord, LocalProviderConfig, makeLocalProvider(), pipePrefixedLogs(), resolveWorkspaceRoot(), resolveHardwareProfile() (+13 more)

### Community 79 - "test_bt709_egress_packing_roundtrips_skin_and_foliage_colors"
Cohesion: 0.09
Nodes (12): test_bt709_egress_packing_roundtrips_skin_and_foliage_colors(), __add__(), __mul__(), __radd__(), __rmul__(), __sub__(), __add__(), __mul__() (+4 more)

### Community 80 - "docs: AGENTS"
Cohesion: 0.20
Nodes (8): metamorph, pnpm, uv, Expo Dark System, Inter, JetBrains Mono, Turborepo Package Generators, Turborepo

### Community 81 - "docs: engine"
Cohesion: 0.22
Nodes (11): apps/engine-py AGENTS.md, engine-docker.yml CI/CD, EngineSettings, LavaSR v2, metamorph-engine, Mock Engine Backend (ENGINE_BACKEND=mock), Silero VAD, Video Pipeline (video/) (+3 more)

### Community 83 - ".github/workflows: engine docker"
Cohesion: 0.18
Nodes (10): concurrency, cancel-in-progress, group, jobs, test, name, permissions, contents (+2 more)

### Community 84 - "engine-api.test.ts"
Cohesion: 0.06
Nodes (39): AuthInstance, AuthSession, createDrizzleDatabase(), defaultOrchestratorConfig, OrchestratorConfig, EngineOrchestrator, ReconcilerLayer, buildEngineEnv() (+31 more)

### Community 85 - "codecs.py"
Cohesion: 0.11
Nodes (9): create_h264_decoder(), create_video_encoder(), make_i420_gst_buffer(), _probe_gst_element(), probe_nvdec_h264(), probe_nvenc_h264(), set_enum_property_any(), set_if_property() (+1 more)

### Community 86 - "JWTAuthenticator"
Cohesion: 0.10
Nodes (3): AuthError, JWTAuthenticator, require_http_auth()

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

### Community 96 - "test_apply_scheduler_shift_and_startup_settle_gate"
Cohesion: 0.18
Nodes (3): _apply_scheduler_shift(), _wrapped_warmup_full(), test_apply_scheduler_shift_and_startup_settle_gate()

### Community 98 - ".github/workflows: engine docker"
Cohesion: 0.29
Nodes (7): env, if, name, needs, runs-on, IMAGE_REPO, build-and-deploy

### Community 99 - ".github/workflows: engine docker"
Cohesion: 0.29
Nodes (7): on, pull_request, push, paths, branches, paths, tags

### Community 100 - "Root: .oxfmtrc"
Cohesion: 0.29
Nodes (6): ignorePatterns, overrides, $schema, sortImports, sortTailwindcss, functions

### Community 101 - "EngineSettings"
Cohesion: 0.08
Nodes (6): EngineSettings, AssetError, AssetLoader, _decode_audio_sync(), _decode_image_sync(), _decode_wav_bytes_stdlib()

### Community 102 - "packages/shared-ts: tsconfig"
Cohesion: 0.29
Nodes (6): compilerOptions, noEmit, rewriteRelativeImportExtensions, types, extends, include

### Community 103 - "apps/api: tsconfig"
Cohesion: 0.33
Nodes (5): compilerOptions, noEmit, rewriteRelativeImportExtensions, extends, include

### Community 104 - "engine-py/tests: test cuda guard"
Cohesion: 0.47
Nodes (4): test_no_inference_mode_enters_inference_false_before_no_grad(), _get(), _inference_mode(), _no_grad()

### Community 108 - "apps/web: tsconfig"
Cohesion: 0.33
Nodes (4): exclude, extends, include, $schema

### Community 109 - ".github/workflows: engine docker"
Cohesion: 0.33
Nodes (6): max_jobs, default, description, type, workflow_dispatch, inputs

### Community 110 - "Root: pnpm workspace"
Cohesion: 0.33
Nodes (5): allowBuilds, esbuild, @parcel/watcher, @swc/core, packages

### Community 111 - "lifespan"
Cohesion: 0.50
Nodes (3): lifespan(), _boot_sequence(), _run_async_boot()

### Community 114 - "Docs WebRTC & A/V Sync"
Cohesion: 0.50
Nodes (4): EngineAVSyncAligner, WebRTC DataChannel Control Protocol, GStreamer WebRTC & A/V Sync (webrtc/), @metamorph/shared

### Community 129 - ".__init__"
Cohesion: 0.29
Nodes (4): _configure_lr_refiner(), _invoke_enhance(), _bwe_eager(), infer()

### Community 131 - "test_dual_modality_session.py"
Cohesion: 0.52
Nodes (4): _create_dual_app(), test_dual_engine_rejects_unauthorized_modality_in_token(), test_dual_modality_health_ready_status(), test_dual_modality_webrtc_streaming_and_hotswap()

### Community 132 - "storage.ts"
Cohesion: 0.18
Nodes (15): AppOrchestratorLayer, AppProviderRegistryLayer, cleanOption(), parseCsv(), parseRegionList(), ObjectStorage, ObjectStorageShape, PutObjectInput (+7 more)

### Community 133 - "test_signaling_and_control.py"
Cohesion: 0.11
Nodes (6): assert_gstreamer_available(), GstRuntime, is_gstreamer_available(), _load_gst_modules(), test_assert_gstreamer_available_reports_missing_elements_and_version(), test_load_gst_modules_imports_gi_repository_namespaces_via_meta_path()

### Community 134 - "seedvc.py"
Cohesion: 0.07
Nodes (13): compute_needed_hift_mel_frames(), fast_length_regulate(), prepare_reference_audio(), _ensure_dac_importable(), _ensure_librosa_importable(), _make_shim_module(), _slaney_mel_filterbank(), test_prepare_reference_audio_trims_silence_removes_dc_and_normalizes() (+5 more)

### Community 136 - "scripts"
Cohesion: 0.33
Nodes (6): scripts, build, dev, start, test, typecheck

### Community 138 - "JoyAIVideoPipeline"
Cohesion: 0.10
Nodes (6): default_vendor_dir(), _default_video_pipeline(), _prepare_video_assets(), _as_rgb_pil(), _JoyAIModules, JoyAIVideoPipeline

### Community 139 - "_testing.py"
Cohesion: 0.12
Nodes (9): jwks_signer(), _better_auth_token(), test_datachannel_auth_refresh_extends_expiry_past_initial_ttl(), test_http_auth_enforces_eddsa_claims_and_modalities(), test_http_auth_via_jwks(), test_webrtc_token_expiry_watchdog_closes_peer(), generate_ed25519_keypair(), jwks_for() (+1 more)

## Knowledge Gaps
- **36 isolated node(s):** `metamorph`, `metamorph-engine`, `RFC-8489`, `EngineAVSyncAligner`, `Engine Lifecycle Webhook Endpoint` (+31 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1323 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **33 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `EngineSettings` connect `EngineSettings` to `EngineSessionManager`, `test_voice_session.py`, `EngineSettings`, `webrtc/manager.py`, `AudioChunkIn`, `joyai.py`, `engine-py/session: assets`, `create_app`, `engine-py/webrtc: gst peer`, `_testing.py`, `AudioChunkIn`, `engine-py/server: lifecycle`, `engine-py/webrtc: gst peer`, `engine-py/webrtc: manager`, `FakeWebRtcPeerTransport`, `gst_peer.py`, `tests/webrtc: test gst loopback`, `VideoFrameOut`, `EngineStreamSession`, `test_gst_loopback.py`, `JWTAuthenticator`, `VideoPipeline`, `test_seedvc_defaults_use_light_vocal_polish_and_skip_reference_denoising`, `seedvc.py`, `JoyAIVideoPipeline`?**
  _High betweenness centrality (0.023) - this node is a cross-community bridge._
- **Are the 32 inferred relationships involving `EngineSettings` (e.g. with `create_app()` and `JWTAuthenticator`) actually correct?**
  _`EngineSettings` has 32 INFERRED edges - model-reasoned connections that need verification._
- **What connects `metamorph`, `metamorph-engine`, `RFC-8489` to the rest of the system?**
  _36 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `vastai.ts` be split into smaller, more focused modules?**
  _Cohesion score 0.08712121212121213 - nodes in this community are weakly interconnected._
- **Why does `test_lavasr_enhancer_denoise_reference_and_upscale_handles_istft_tail_drop()` connect `test_lavasr_enhancer_denoise_reference_and_upscale_handles_istft_tail_drop` to `enhancer.py`, `seedvc.py`?**
  _High betweenness centrality (0.018) - this node is a cross-community bridge._
- **Are the 11 inferred relationships involving `GstWebRtcPeerTransport` (e.g. with `EngineSettings` and `FrameFlags`) actually correct?**
  _`GstWebRtcPeerTransport` has 11 INFERRED edges - model-reasoned connections that need verification._
- **Should `orchestrator/orchestrator.ts` be split into smaller, more focused modules?**
  _Cohesion score 0.07243243243243243 - nodes in this community are weakly interconnected._