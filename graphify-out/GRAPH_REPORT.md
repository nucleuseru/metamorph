# Graph Report - metamorph  (2026-12-25)

## Corpus Check
- Large corpus: 751 files · ~734,120 words. Semantic extraction will be expensive (many Claude tokens). Consider running on a subfolder.

## Summary
- 3068 nodes · 7345 edges · 137 communities (111 shown, 26 thin omitted)
- Extraction: 91% EXTRACTED · 9% INFERRED · 0% AMBIGUOUS · INFERRED: 665 edges (avg confidence: 0.9)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- API Auth & Core Router
- API Media Assets & Uploads
- Engine Config & CUDA Guards
- API Orchestrator Config & Errors
- Web Persona & Studio Types
- Engine Modality & Auth Errors
- Engine Track Sync & Latency
- Web Mobile Studio View
- Engine Instance Lifecycle Manager
- API GPU Provider Registry
- Engine FastAPI Main Entrypoint
- Web Next.js Dependencies
- Web WebRTC Media Constraints
- Root Monorepo Tooling Deps
- Engine SPAN 2x Video Upscaler
- API Drizzle Database Schema
- Engine CPU Mock Test Harness
- Engine Streaming Silero VAD
- Monorepo Rules & Architecture Docs
- API Package Dependencies
- Engine FakeTensor Test Doubles
- Web Home & Character Dialogs
- Engine Asset Loader & Security
- Engine CUDA Graph Capture Lock
- Engine Video Pipeline Interface
- Engine Sync Telemetry & Manager
- Engine Voice Conversion Session
- Engine GStreamer Codec Probes
- Dual Modality Integration Tests
- Engine Settings Test Helpers
- Engine Audio Pipeline Interface
- Engine LavaSR v2 Graph Cache
- Web Desktop Studio View
- API Geo Region Mapping
- Engine Broadcast Vocal DSP Chain
- Web DataChannel Test Mocks
- Engine ICE Server Config
- Engine JoyAI Runtime Hooks
- Engine Weight Norm & Offline HF
- Engine Opus SDP & ICE Formatting
- Video Frame-0 Streaming Tests
- Web Studio Stage & UI Controls
- Shared Engine Control Schemas
- Engine Bootstrap & Start Config
- Engine GstWebRtc Peer Transport
- Infra TypeScript Configuration
- Engine CUDA RNG Read-Write Lock
- Engine GStreamer Stats Extractor
- Engine JoyAI Streaming Patch
- Engine Voice Model Prep Script
- Web shadcn/ui Component Config
- Web App Router Pages & Layout
- Infra CDK App & Stage Setup
- Infra CDK Dev Dependencies
- CI Engine Docker Build Args
- Engine Log Forwarder Service
- Engine FakeTensor Ops Doubles
- Engine Modality & CUDA Tests
- Engine Pytest Fixtures & JWKS
- Engine Video Session Tests
- API Engine HTTP Client
- Engine Compile Cache Management
- Engine BF16 Support & NHWC SPAN
- Engine GStreamer H264 Factories
- Engine SDP Offer Codec Parsing
- Engine Fake Torch Test Setup
- Turborepo Pipeline Configuration
- API Audio Processor Service
- API Engine Token Signing & AES
- Engine Abstract Voice Pipeline
- LavaSR Enhancer Unit Tests
- GStreamer WebRTC Loopback Tests
- Infra Compute Stack (CDK)
- Oxlint Root Configuration
- Shared TS Package Dependencies
- Engine Log Forwarder & Tests
- API & Infra Agent Docs
- Engine Audio Dep Import Shims
- Engine Adaptive Bitrate Control
- Engine FakeModule Test Doubles
- Engine JoyAI Compile & Warmup
- Web Form Field Components
- Base TypeScript Configuration
- Shared Session Connection Types
- Engine App Lifespan & Boot
- Engine SPAN Model Builder
- API S3 Object Storage Service
- Engine Vendor Dir Resolution
- CI Engine Docker Workflow
- Engine Health & Shutdown Endpoint
- Engine Asset Audio Decoding
- Seed-VC VAD & PTS Jump Tests
- Shared TS Build Configuration
- Engine Video Egress/Ingest Loops
- Infra AWS CDK Dependencies
- Web TypeScript Compiler Options
- Local Docker Compose Services
- Engine Graph Runner Capture
- Engine Seed-VC DiT/CFM Patch
- CI Docker Build Steps
- Shared Session Domain Events
- API Build TypeScript Config
- Engine Video Model Downloads
- Engine Conv2d Test Fakes
- Infra DB, Network & Storage Stacks
- Web MediaStream Test Mock
- CI Workflow Job Definitions
- CI Workflow Trigger Rules
- Oxfmt Root Configuration
- Shared TS Compiler Config
- API TypeScript Config
- Engine Logging & Uvicorn Runner
- Engine Asset Prefetch & Warmup
- Engine Graph Runner Cache Patch
- Engine I420 GstBuffer Helpers
- Engine STUN/TURN URI Formatters
- CUDA Inference Mode Tests
- Lifecycle Webhook Test Doubles
- Compile Cache Roundtrip Test
- Engine FakeDevice Test Double
- Web Next.js Agent & README Docs
- Web TSConfig Include/Exclude
- CI Workflow Dispatch Inputs
- PNPM Workspace Build Config
- Engine-Py Agent Documentation
- Engine FP8 GELU Fusion Patch
- Engine Latent Stats GPU Cache
- Web Live Output Recorder
- Voice Model Bake Unit Tests
- JoyAI Runtime Hooks Tests
- Infra Server Deploy Script
- Root Python Workspace Config
- Engine-Py Python Project Config

## God Nodes (most connected - your core abstractions)
1. `EngineSettings` - 64 edges
2. `RealtimeSessionClient` - 57 edges
3. `GstWebRtcPeerTransport` - 52 edges
4. `StudioView()` - 48 edges
5. `WebRtcSessionController` - 45 edges
6. `EngineSessionManager` - 41 edges
7. `_FakeTensor` - 40 edges
8. `EngineStreamSession` - 39 edges
9. `InstanceLifecycleManager` - 35 edges
10. `VideoFrameOut` - 35 edges

## Surprising Connections (you probably didn't know these)
- `MintSessionTokenInput` --references--> `Modality`  [EXTRACTED]
  apps/api/src/services/engine-tokens.ts → packages/shared-ts/src/engine-schemas.ts
- `MintedEngineToken` --references--> `Modality`  [EXTRACTED]
  apps/api/src/services/engine-tokens.ts → packages/shared-ts/src/engine-schemas.ts
- `EngineClientShape` --references--> `EngineConfigUpdateResponse`  [EXTRACTED]
  apps/api/src/orchestrator/engine-client.ts → packages/shared-ts/src/engine-schemas.ts
- `EngineClientShape` --references--> `EngineSessionStatusResponse`  [EXTRACTED]
  apps/api/src/orchestrator/engine-client.ts → packages/shared-ts/src/engine-schemas.ts
- `EngineClientShape` --references--> `WebRtcAnswerResponse`  [EXTRACTED]
  apps/api/src/orchestrator/engine-client.ts → packages/shared-ts/src/engine-schemas.ts

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Authenticated WebRTC Session Flow** — docs_api_sessions_api, docs_api_engine_token_service, docs_api_turn_service, docs_engine_webrtc_transport, docs_engine_jwt_authenticator [EXTRACTED 1.00]
- **Ephemeral GPU Compile Cache Loop** — docs_api_object_storage, docs_api_orchestrator, docs_engine_compile_cache, docs_engine_video_pipeline [EXTRACTED 1.00]
- **Unified Polyglot Root Tooling** — docs_monorepo_turborepo, docs_tooling_ox_stack, docs_tooling_py_stack, agents_root_tooling_rule [EXTRACTED 1.00]
- **Metamorph AWS CDK Stack Architecture** — apps_infra_readme_network_stack, apps_infra_readme_storage_stack, apps_infra_readme_database_stack, apps_infra_readme_compute_stack [EXTRACTED 1.00]
- **Unified GPU Inference Engine Models** — apps_engine_py_agents_metamorph_engine, apps_engine_py_agents_seed_vc, apps_engine_py_agents_joyai_video_edit [EXTRACTED 1.00]

## Communities (137 total, 26 thin omitted)

### Community 0 - "API Auth & Core Router"
Cohesion: 0.05
Nodes (53): Api, auth, AuthConfig, AuthInstance, AuthSession, createAuth(), createDrizzleDatabase(), isCrossSiteHttps() (+45 more)

### Community 1 - "API Media Assets & Uploads"
Cohesion: 0.07
Nodes (66): AssetListResponse, AssetsGroup, MediaAssetResponse, UploadAssetMultipart, BadGateway, BadRequest, Conflict, Forbidden (+58 more)

### Community 2 - "Engine Config & CUDA Guards"
Cohesion: 0.05
Nodes (11): FrameFlags, _Yuv420Frame, VideoFrameIn, VideoFrameOut, VideoGateEvent, VideoPipeline, VideoSession, SimulatedVideoPipeline (+3 more)

### Community 3 - "API Orchestrator Config & Errors"
Cohesion: 0.06
Nodes (55): OrchestratorConfigShape, ActiveSessionConflictError, InstanceNotFoundError, InstanceStateError, NoCapacityError, ProviderUnavailableError, StoreError, WebhookVerificationError (+47 more)

### Community 4 - "Web Persona & Studio Types"
Cohesion: 0.07
Nodes (62): CreatePersonaInput, PersonaRecord, UpdatePersonaInput, CharacterDialogProps, StudioControlsProps, queryKeys, useActiveSession(), useAssets() (+54 more)

### Community 5 - "Engine Modality & Auth Errors"
Cohesion: 0.05
Nodes (16): AuthError, JWTAuthenticator, JWTClaims, require_http_auth(), WebRtcAudioConfig, WebRtcVideoConfig, NetworkFeedback, _ActivePeer (+8 more)

### Community 6 - "Engine Track Sync & Latency"
Cohesion: 0.07
Nodes (14): Track, TrackLatencyTracker, EngineAVSyncAligner, _HeldAudio, _HeldVideo, make_i420_frame(), _FakeClock, test_audio_slice_ms_20_override_preserves_20ms_slices() (+6 more)

### Community 7 - "Web Mobile Studio View"
Cohesion: 0.08
Nodes (45): MobileStudioView(), handleShareOrSaveCapture(), MobileStudioViewProps, NativeModalSheet(), STUDIO_MODE_DESCRIPTIONS, StudioConfigState, StudioControls(), StudioStageProps (+37 more)

### Community 8 - "Engine Instance Lifecycle Manager"
Cohesion: 0.05
Nodes (8): InstanceLifecycleManager, LifecycleState, ConfigUpdateResponse, SessionStatusResponse, ShutdownResponse, get_session_status(), shutdown_instance(), update_session_config()

### Community 9 - "API GPU Provider Registry"
Cohesion: 0.06
Nodes (48): CacheUrlResolver, makeProviderRegistry(), normalizeGpuCacheSlug(), clamp(), computeTelemetryMultiplier(), decodeVastCreate, decodeVastList, decodeVastSearch (+40 more)

### Community 10 - "Engine FastAPI Main Entrypoint"
Cohesion: 0.06
Nodes (15): LifecycleConflictError, HealthResponse, ReadyResponse, WebRtcAnswerResponse, WebRtcIceCandidateRequest, WebRtcIceRestartRequest, WebRtcIceRestartResponse, WebRtcOfferRequest (+7 more)

### Community 11 - "Web Next.js Dependencies"
Cohesion: 0.04
Nodes (52): nextConfig, dependencies, @base-ui/react@^1.9.0, better-auth@^1.7.27, class-variance-authority@^0.7.1, cn@^0.5.2, effect@^4.1.5, @metamorph/shared@workspace:* (+44 more)

### Community 12 - "Web WebRTC Media Constraints"
Cohesion: 0.08
Nodes (9): applyLowLatencyVideoHint(), applyOutboundVideoConstraints(), computeRms(), preferH264OnTransceiver(), preferLowLatencyOpusInSdp(), RealtimeSessionCallbacks, RealtimeSessionClient, toRtcIceServers() (+1 more)

### Community 13 - "Root Monorepo Tooling Deps"
Cohesion: 0.05
Nodes (53): description, devDependencies, @effect/language-service@^0.87.5, @effect/tsgo@0.73.4, oxfmt@^0.79.0, oxlint@1.94.0, oxlint-tsgolint@7.0.2008, turbo@^2.11.13 (+45 more)

### Community 14 - "Engine SPAN 2x Video Upscaler"
Cohesion: 0.08
Nodes (11): compute_aspect_crop_box(), compute_needed_hift_mel_frames(), configure_torch_cuda_backends(), fast_length_regulate(), prepare_reference_audio(), resample_audio_hq(), resample_audio_linear(), soft_limit_audio() (+3 more)

### Community 15 - "API Drizzle Database Schema"
Cohesion: 0.09
Nodes (36): engineSession, engineSigningKey, mediaAsset, persona, providerMachineStats, warmPoolInstance, account, jwks (+28 more)

### Community 16 - "Engine CPU Mock Test Harness"
Cohesion: 0.10
Nodes (23): build_engine_test_settings(), create_mock_engine_app(), _better_auth_token(), _jwks_app(), test_datachannel_auth_refresh_extends_expiry_past_initial_ttl(), test_http_auth_binds_first_user_when_user_id_unset(), test_http_auth_enforces_eddsa_claims_and_modalities(), test_http_auth_via_jwks() (+15 more)

### Community 17 - "Engine Streaming Silero VAD"
Cohesion: 0.07
Nodes (9): SileroStreamingVad, _chunk_for_frames(), test_seedvc_record_infer_latency_aggregates_15_blocks(), test_silero_vad_fifo_slices_exact_512_sample_frames(), test_silero_vad_hysteresis_and_hangover_prevent_chatter(), test_silero_vad_incremental_feed_and_evaluate_matches_batch_is_speech_16k(), test_silero_vad_lookahead_window_keeps_speech_active_across_emission(), test_silero_vad_reset_clears_buffers_and_calls_reset_fn() (+1 more)

### Community 18 - "Monorepo Rules & Architecture Docs"
Cohesion: 0.07
Nodes (39): metamorph Monorepo, Expo Dark Color Tokens, UI Component Specs (Buttons, Cards, Inputs, Chips, Badges), Expo Dark System, Inter and JetBrains Mono Typography, @metamorph/api (apps/api), Reference Assets & Personas API, Better Auth (+31 more)

### Community 19 - "API Package Dependencies"
Cohesion: 0.06
Nodes (41): dependencies, @aws-sdk/client-s3@^3.1175.0, @aws-sdk/s3-request-presigner@^3.1175.0, better-auth@^1.7.27, drizzle-orm@1.0.0-rc.6, effect@^4.1.5, @effect/platform-node@^4.1.5, @effect/sql-pg@^4.1.5 (+33 more)

### Community 20 - "Engine FakeTensor Test Doubles"
Cohesion: 0.08
Nodes (6): _FakeTensor, _install_fake_xvideo_modules(), __call__(), __init__(), sample(), _PyTorch291Sim

### Community 21 - "Web Home & Character Dialogs"
Cohesion: 0.14
Nodes (31): Home(), HomeAuthView(), ALLOWED_AUDIO_TYPES, ALLOWED_IMAGE_TYPES, CharacterDialog(), CharactersView(), handleToggleVoicePreview(), stopAudioPreview() (+23 more)

### Community 22 - "Engine Asset Loader & Security"
Cohesion: 0.10
Nodes (8): AssetError, AssetLoader, _decode_image_sync(), test_base_asset_loader_blocks_ssrf_redirects_and_bad_content_length(), test_base_asset_loader_caps_streaming_body_without_content_length(), test_base_asset_loader_enforces_allowlist_and_limits(), test_base_asset_loader_fetches_and_decodes_base64(), test_base_asset_loader_resolve_bytes()

### Community 23 - "Engine CUDA Graph Capture Lock"
Cohesion: 0.12
Nodes (10): cuda_graph_capture_guard(), no_inference_mode(), _BaseCudaGraphCache, CfmGraphCache, _run_step_graph(), HiftGraphCache, solve_euler_fast(), XlsrGraphCache (+2 more)

### Community 24 - "Engine Video Pipeline Interface"
Cohesion: 0.09
Nodes (8): _default_video_pipeline(), _CpuI420Chunk, VideoSessionConfig, _as_rgb_pil(), _JoyAIModules, JoyAIVideoPipeline, JoyAIVideoSession, test_joyai_inflight_cap_and_split_chunk_flags()

### Community 25 - "Engine Sync Telemetry & Manager"
Cohesion: 0.10
Nodes (6): SyncTelemetry, EngineStreamSession, ModalityForbiddenError, zero_sync_telemetry(), AUDIO_PUSH_CB, VIDEO_PUSH_CB

### Community 26 - "Engine Voice Conversion Session"
Cohesion: 0.11
Nodes (7): AudioSessionConfig, VoiceSession, SimulatedVoicePipeline, SimulatedVoiceSession, _sine(), test_simulated_voice_converts_speech_and_passthrough(), test_simulated_voice_vad_silence_and_resampling()

### Community 27 - "Engine GStreamer Codec Probes"
Cohesion: 0.08
Nodes (7): _probe_gst_element(), probe_nvdec_h264(), probe_nvenc_h264(), assert_gstreamer_available(), GstRuntime, is_gstreamer_available(), _load_gst_modules()

### Community 28 - "Dual Modality Integration Tests"
Cohesion: 0.12
Nodes (14): _create_dual_app(), test_dual_engine_rejects_unauthorized_modality_in_token(), test_dual_modality_health_ready_status(), test_dual_modality_webrtc_streaming_and_hotswap(), test_oversized_base64_audio_upload_returns_422(), test_partial_voice_config_patches_preserve_earlier_overrides(), test_voice_asset_loader_decodes_and_resamples(), test_voice_pod_streams_and_emits_speech_active_over_datachannel() (+6 more)

### Community 29 - "Engine Settings Test Helpers"
Cohesion: 0.07
Nodes (5): EngineSettings, get_settings(), PeerCallbacks, _default_transport_factory(), FakeWebRtcPeerTransport

### Community 30 - "Engine Audio Pipeline Interface"
Cohesion: 0.10
Nodes (5): _default_voice_pipeline(), AudioChunkIn, SeedVCVoicePipeline, SeedVCVoiceSession, _slaney_mel_filterbank()

### Community 31 - "Engine LavaSR v2 Graph Cache"
Cohesion: 0.09
Nodes (9): LavaSRGraphCache, ensure_lavasr_importable(), _has_baked_lavasr_weights(), _invoke_enhance(), LavaSREnhancer, _bwe_eager(), _make_shim_module(), _offline_local_snapshot() (+1 more)

### Community 32 - "Web Desktop Studio View"
Cohesion: 0.10
Nodes (22): handleSubmit(), handleUploadAudio(), handleUploadPhoto(), StudioView(), createCaptureRecord(), handleApplyPrompt(), handleCaptureOutputSnapshot(), handlePickStyleSuggestion() (+14 more)

### Community 33 - "API Geo Region Mapping"
Cohesion: 0.11
Nodes (25): AF_COUNTRIES, APAC_COUNTRIES, countryToMacroRegion(), EU_COUNTRIES, expandPreferredRegions(), extractClientCountry(), GEO_COUNTRY_HEADERS, INVALID_COUNTRY_CODES (+17 more)

### Community 34 - "Engine Broadcast Vocal DSP Chain"
Cohesion: 0.12
Nodes (7): _rbj_bandpass_zero_peak_sos(), _rbj_highpass_sos(), _rbj_peaking_sos(), _sosfilt_stateful(), StudioVocalChain, test_studio_vocal_chain_chunk_continuity_hpf_deesser_and_limiter(), test_studio_vocal_chain_vectorized_gain_curves_match_scalar_reference()

### Community 35 - "Web DataChannel Test Mocks"
Cohesion: 0.07
Nodes (4): FakeDataChannel, FakePeerConnection, FakeSender, FakeTrack

### Community 37 - "Engine JoyAI Runtime Hooks"
Cohesion: 0.12
Nodes (14): _block_uses_gelu_tanh(), _embed_time_only(), _find_mlp_up_down_and_act(), install_joyai_runtime_hooks(), load_prequantized_fp8_dit(), _load_pth_dit_low_ram(), _patch_dit_hot_loops(), _fast_block_forward() (+6 more)

### Community 38 - "Engine Weight Norm & Offline HF"
Cohesion: 0.10
Nodes (16): fold_all_weight_norms(), _file_size_or_none(), _from_pretrained_offline(), _has_local_hf_weights(), _load_seedvc_checkpoint(), _load_seedvc_state_dict(), _load_xlsr_model(), _load_campplus_state() (+8 more)

### Community 39 - "Engine Opus SDP & ICE Formatting"
Cohesion: 0.10
Nodes (12): apply_opus_ptime_to_sdp(), embed_ice_candidates_in_sdp(), _on_answer_created(), _on_local_set(), _on_remote_set(), _on_answer_created(), _on_local_set(), _on_remote_set() (+4 more)

### Community 40 - "Video Frame-0 Streaming Tests"
Cohesion: 0.08
Nodes (7): test_video_accel_frame0_streaming_and_partial_aware_inflight_accounting(), __add__(), __mul__(), _op(), __radd__(), __rmul__(), __sub__()

### Community 41 - "Web Studio Stage & UI Controls"
Cohesion: 0.19
Nodes (21): MediaDeviceSplitButton(), StudioStage(), Badge(), badgeVariants, Button(), buttonVariants, DropdownMenu(), DropdownMenuContent() (+13 more)

### Community 42 - "Shared Engine Control Schemas"
Cohesion: 0.07
Nodes (27): EngineControlClientAuthRefreshMessage, EngineControlClientNetworkStatsMessage, EngineControlClientPingMessage, EngineControlClientStopMessage, EngineControlClientTrackStateMessage, EngineControlClientUpdateConfigMessage, EngineControlServerAuthOkMessage, EngineControlServerConfigUpdatedMessage (+19 more)

### Community 43 - "Engine Bootstrap & Start Config"
Cohesion: 0.13
Nodes (5): AudioStartConfig, BootstrapStatus, SessionConfigPatch, VideoStartConfig, EngineSessionManager

### Community 45 - "Infra TypeScript Configuration"
Cohesion: 0.08
Nodes (25): compilerOptions, alwaysStrict, declaration, experimentalDecorators, inlineSourceMap, inlineSources, isolatedModules, lib (+17 more)

### Community 46 - "Engine CUDA RNG Read-Write Lock"
Cohesion: 0.09
Nodes (11): cuda_rng_guard(), _CudaGraphCaptureRWLock, _guarded_sample(), _is_real_hift_generator(), patch_hift_generator(), _gpu_sinegen_forward(), _set_nonpersistent_buffer(), __call__() (+3 more)

### Community 47 - "Engine GStreamer Stats Extractor"
Cohesion: 0.12
Nodes (9): _as_finite_float(), extract_gst_stats_entries(), _collect_field(), _collect_inner(), parse_webrtc_stats_entries(), _to_plain_stat_value(), _on_stats(), test_extract_gst_stats_entries_detaches_glib_enums_and_objects() (+1 more)

### Community 48 - "Engine JoyAI Streaming Patch"
Cohesion: 0.13
Nodes (16): _patch_streaming_session(), _cleanup_critical_event(), _decode_worker_prioritized(), _denoise_chunk_graph_deferred(), _dit_worker_deferred(), _encode_streaming_prompt(), _frames_to_tensor(), _get_critical_event() (+8 more)

### Community 49 - "Engine Voice Model Prep Script"
Cohesion: 0.13
Nodes (8): _convert_state_dict(), main(), optimize_dit_checkpoint(), prepare_voice_models(), prune_xlsr(), main(), quantize_dit_state_dict(), _strip_known_prefixes()

### Community 50 - "Web shadcn/ui Component Config"
Cohesion: 0.09
Nodes (21): aliases, components, hooks, lib, ui, utils, iconLibrary, menuAccent (+13 more)

### Community 51 - "Web App Router Pages & Layout"
Cohesion: 0.21
Nodes (13): CharactersPage(), AppLayout(), StudioPage(), GoogleButton(), handleGoogleSignIn(), GoogleButtonProps, RequireAuth(), AppShell() (+5 more)

### Community 52 - "Infra CDK App & Stage Setup"
Cohesion: 0.25
Nodes (9): app, env, AppStage, config, PipelineStack, RunnerStack, env, aws-cdk-lib (+1 more)

### Community 53 - "Infra CDK Dev Dependencies"
Cohesion: 0.13
Nodes (20): devDependencies, aws-cdk@2.1148.1, jest@^30, @swc/core@^1.15.0, @swc/jest@^0.2.39, tsx@^4.23.0, @types/jest@^30, @types/node@^24.10.1 (+12 more)

### Community 54 - "CI Engine Docker Build Args"
Cohesion: 0.10
Nodes (21): with, build-args, cache-dependency-glob, cache-from, cache-to, context, enable-cache, fetch-depth (+13 more)

### Community 55 - "Engine Log Forwarder Service"
Cohesion: 0.15
Nodes (3): EngineLogForwarder, test_log_forwarder_signs_and_ships_raw_lines_without_stripping(), _handler()

### Community 57 - "Engine Modality & CUDA Tests"
Cohesion: 0.15
Nodes (9): _make_voice_caches(), test_pytorch_291_concurrent_capture_and_rng_across_modalities(), _capture_voice(), test_pytorch_291_voice_then_video_capture_and_vae_sample(), test_rw_lock_writer_waits_for_readers_and_blocks_new_readers(), _reader1(), _reader2(), _record() (+1 more)

### Community 58 - "Engine Pytest Fixtures & JWKS"
Cohesion: 0.15
Nodes (3): jwks_signer(), jwks_for(), make_jpeg_bytes()

### Community 59 - "Engine Video Session Tests"
Cohesion: 0.19
Nodes (7): test_oversized_and_conflicting_image_uploads_return_422(), test_partial_video_config_patches_preserve_earlier_overrides(), test_video_asset_loader_decodes_url_and_base64(), test_video_pod_rv2v_and_hot_swap(), StaticAssetTransport, build_video_test_settings(), create_mock_video_app()

### Community 60 - "API Engine HTTP Client"
Cohesion: 0.18
Nodes (16): decodeConfigUpdate, decodeJsonResponse(), decodeReady, decodeShutdown, decodeStatus, decodeWebRtcAnswer, decodeWebRtcIceRestart, decodeWebRtcOk (+8 more)

### Community 61 - "Engine Compile Cache Management"
Cohesion: 0.20
Nodes (6): _configure_and_seed_compile_cache(), _configure_compile_cache_env(), _dir_has_files(), _pack_and_upload_compile_cache(), _read_compile_mode_marker(), _resolve_video_compile_mode()

### Community 62 - "Engine BF16 Support & NHWC SPAN"
Cohesion: 0.17
Nodes (4): _cuda_native_bf16_supported(), SpanVideoUpscaler, _unwrap_state_dict(), _cast_state_to_float32()

### Community 63 - "Engine GStreamer H264 Factories"
Cohesion: 0.18
Nodes (5): create_h264_decoder(), create_video_encoder(), set_enum_property_any(), set_if_property(), update_encoder_bitrate()

### Community 64 - "Engine SDP Offer Codec Parsing"
Cohesion: 0.12
Nodes (7): OfferMediaInfo, parse_offer_sdp_codecs(), test_assert_gstreamer_available_reports_missing_elements_and_version(), test_load_gst_modules_imports_gi_repository_namespaces_via_meta_path(), test_low_latency_engine_settings_defaults(), test_parse_offer_sdp_codecs_handles_bundle_only_port_zero(), test_parse_offer_sdp_codecs_prefers_h264_constrained_baseline_and_preserves_order()

### Community 65 - "Engine Fake Torch Test Setup"
Cohesion: 0.19
Nodes (8): _install_fake_modules(), _make_fake_torch(), _isfinite(), _pad(), _make_identity_span_state_dict(), test_span_upscaler_calibration_probe_and_upscale_pipeline(), test_span_upscaler_falls_back_to_bicubic_on_failed_probe(), test_span_upscaler_rejects_emulated_bf16_and_uses_nhwc_channels_last()

### Community 66 - "Turborepo Pipeline Configuration"
Cohesion: 0.12
Nodes (16): dependsOn, outputs, cache, persistent, futureFlags, experimentalPythonWorkspaces, dependsOn, $schema (+8 more)

### Community 67 - "API Audio Processor Service"
Cohesion: 0.17
Nodes (10): ALLOWED_AUDIO_MIME, AUDIO_MIME_EXT, AudioProcessingError, AudioProcessorShape, makeAudioProcessor(), ProcessedRefAudio, RefAudioInput, resolveSafeInputExtension() (+2 more)

### Community 68 - "API Engine Token Signing & AES"
Cohesion: 0.16
Nodes (11): decryptPrivateKeyPem(), deriveAesKey(), encryptPrivateKeyPem(), EngineJwtClaims, EngineTokenError, EngineTokenServiceShape, generateEd25519KeyMaterial, KEY_ENCRYPTION_INFO (+3 more)

### Community 71 - "GStreamer WebRTC Loopback Tests"
Cohesion: 0.13
Nodes (3): test_gst_webrtc_end_to_end_h264_opus_datachannel_loopback(), _on_offer_pad(), _record_rtp_ssrc()

### Community 72 - "Infra Compute Stack (CDK)"
Cohesion: 0.23
Nodes (12): AppStageProps, ComputeStack, ComputeStackProps, StageName, DatabaseStackProps, addBaseBootstrapCommands(), addEc2AutoRecoveryAlarm(), allowTcpToTarget() (+4 more)

### Community 73 - "Oxlint Root Configuration"
Cohesion: 0.12
Nodes (15): categories, correctness, suspicious, env, builtin, ignorePatterns, rootDir, overrides (+7 more)

### Community 74 - "Shared TS Package Dependencies"
Cohesion: 0.14
Nodes (15): dependencies, effect@^4.1.5, devDependencies, @types/node@^26.6.6, exports, effect, @types/node, name (+7 more)

### Community 76 - "API & Infra Agent Docs"
Cohesion: 0.19
Nodes (14): apps/api AGENTS.md, Effect v4, AWS CDK (aws-cdk-lib), CDK App Structure (bin/, lib/, cdk.json), apps/infra AGENTS.md, ComputeStack, DatabaseStack, Metamorph Infrastructure (@metamorph/infra) README (+6 more)

### Community 77 - "Engine Audio Dep Import Shims"
Cohesion: 0.18
Nodes (6): _ensure_dac_importable(), _ensure_librosa_importable(), _make_shim_module(), test_seedvc_librosa_mel_shim_overrides_installed_librosa(), test_seedvc_librosa_mel_shim_produces_slaney_filterbank(), test_seedvc_shims_set_valid_module_specs_for_find_spec()

### Community 78 - "Engine Adaptive Bitrate Control"
Cohesion: 0.16
Nodes (4): AbrDecision, AdaptiveBitrateController, compute_opus_fec_loss_pct(), test_adaptive_bitrate_aimd_drops_fast_and_recovers_gradually()

### Community 79 - "Engine FakeModule Test Doubles"
Cohesion: 0.20
Nodes (3): _FakeModule, _FakePixelShuffle, _FakeSequential

### Community 80 - "Engine JoyAI Compile & Warmup"
Cohesion: 0.21
Nodes (7): _patch_joyai_compile_and_warmup(), _convert_conv3d_channels_last(), _maybe_setup_decode(), _maybe_setup_encode(), _maybe_setup_encode_dynamic(), _save_orig_encode(), _wrapped_warmup_full()

### Community 81 - "Web Form Field Components"
Cohesion: 0.18
Nodes (4): Field(), FieldSeparator(), fieldVariants, Label()

### Community 82 - "Base TypeScript Configuration"
Cohesion: 0.15
Nodes (13): compilerOptions, esModuleInterop, forceConsistentCasingInFileNames, isolatedModules, module, moduleResolution, noUncheckedIndexedAccess, plugins (+5 more)

### Community 83 - "Shared Session Connection Types"
Cohesion: 0.18
Nodes (11): MintedIceServers, SessionConnectionInfo, SessionIceServersResponse, SessionConnectionMode, EngineControlClientMessage, EngineControlServerMessage, IceServerConfig, WebRtcAnswerResponse (+3 more)

### Community 84 - "Engine App Lifespan & Boot"
Cohesion: 0.18
Nodes (6): create_app(), lifespan(), _boot_sequence(), _run_async_boot(), test_simulated_video_backend_auto_wires_and_reports_mock_health(), test_simulated_voice_backend_auto_wires_and_reports_mock_health()

### Community 85 - "Engine SPAN Model Builder"
Cohesion: 0.18
Nodes (6): _build_span_model(), fuse_eval_conv(), _pad_1x1_to_3x3(), _FakeSiLU, test_conv3xc_fuse_matches_unfused_branches(), test_span_forward_normalizes_input_without_denormalizing_output()

### Community 86 - "API S3 Object Storage Service"
Cohesion: 0.25
Nodes (9): ObjectStorageShape, PutObjectInput, SignedUploadUrlInput, SignedUrlInput, signLocalDownload(), StorageError, StoredObject, verifyLocalDownload() (+1 more)

### Community 87 - "Engine Vendor Dir Resolution"
Cohesion: 0.20
Nodes (3): default_vendor_dir(), _configure_gpu_joyomni_env(), _PreparedVideoAssets

### Community 88 - "CI Engine Docker Workflow"
Cohesion: 0.18
Nodes (10): concurrency, cancel-in-progress, group, jobs, test, name, permissions, contents (+2 more)

### Community 89 - "Engine Health & Shutdown Endpoint"
Cohesion: 0.22
Nodes (3): health(), ready(), _graph_runner_for_chunk()

### Community 91 - "Seed-VC VAD & PTS Jump Tests"
Cohesion: 0.24
Nodes (5): AudioChunkOut, test_seedvc_push_audio_feeds_vad_incrementally_and_resets_on_pts_jump(), _fake_process(), test_seedvc_push_audio_resyncs_pts_across_dropped_chunks(), _fake_process()

### Community 92 - "Shared TS Build Configuration"
Cohesion: 0.20
Nodes (9): compilerOptions, declaration, declarationMap, noEmit, outDir, rootDir, types, extends (+1 more)

### Community 95 - "Infra AWS CDK Dependencies"
Cohesion: 0.19
Nodes (9): dependencies, aws-cdk-lib@^2.275.0, constructs@^10.5.0, scripts, build, cdk, test, typecheck (+1 more)

### Community 96 - "Web TypeScript Compiler Options"
Cohesion: 0.22
Nodes (9): compilerOptions, allowImportingTsExtensions, allowJs, incremental, jsx, lib, noEmit, paths (+1 more)

### Community 97 - "Local Docker Compose Services"
Cohesion: 0.22
Nodes (8): command, container_name, image, ports, restart, volumes, services, coturn

### Community 98 - "Engine Graph Runner Capture"
Cohesion: 0.36
Nodes (6): _capture_hoisted_txt(), run_commit(), run_denoise(), run_denoise_phase(), run_store(), run_store_commit_phase()

### Community 99 - "Engine Seed-VC DiT/CFM Patch"
Cohesion: 0.29
Nodes (5): _is_real_seedvc_model(), patch_seedvc_dit_and_cfm(), _can_use_fast_euler(), _make_fast_attn_forward(), _patched_solve_euler()

### Community 100 - "CI Docker Build Steps"
Cohesion: 0.32
Nodes (8): steps, UV_PYTHON_PREFERENCE, env, id, name, run, uses, steps

### Community 101 - "Shared Session Domain Events"
Cohesion: 0.25
Nodes (7): SessionConfigUpdatedEvent, SessionFailedEvent, SessionReadyEvent, SessionStatusEvent, SessionStoppedEvent, EngineConfigUpdateResponse, EngineSessionStatusResponse

### Community 102 - "API Build TypeScript Config"
Cohesion: 0.29
Nodes (6): compilerOptions, noEmit, outDir, rootDir, extends, include

### Community 103 - "Engine Video Model Downloads"
Cohesion: 0.33
Nodes (4): _ensure_video_models_downloaded(), _dl_joy(), _dl_mimo(), _snapshot_download_compat()

### Community 104 - "Engine Conv2d Test Fakes"
Cohesion: 0.29
Nodes (4): _conv2d_np(), _FakeConv2d, _interpolate(), _resize_np()

### Community 105 - "Infra DB, Network & Storage Stacks"
Cohesion: 0.29
Nodes (3): DatabaseStack, NetworkStack, StorageStack

### Community 107 - "CI Workflow Job Definitions"
Cohesion: 0.29
Nodes (7): env, if, name, needs, runs-on, IMAGE_REPO, build-and-deploy

### Community 108 - "CI Workflow Trigger Rules"
Cohesion: 0.29
Nodes (7): on, pull_request, push, paths, branches, paths, tags

### Community 109 - "Oxfmt Root Configuration"
Cohesion: 0.29
Nodes (6): ignorePatterns, overrides, $schema, sortImports, sortTailwindcss, functions

### Community 110 - "Shared TS Compiler Config"
Cohesion: 0.29
Nodes (6): compilerOptions, noEmit, rewriteRelativeImportExtensions, types, extends, include

### Community 111 - "API TypeScript Config"
Cohesion: 0.33
Nodes (5): compilerOptions, noEmit, rewriteRelativeImportExtensions, extends, include

### Community 114 - "Engine Graph Runner Cache Patch"
Cohesion: 0.47
Nodes (4): _patch_graph_runner(), _detach_pub_alias(), _seed_from_cache(), _seed_prev1_only()

### Community 116 - "Engine STUN/TURN URI Formatters"
Cohesion: 0.40
Nodes (3): format_stun_uri(), format_turn_uri(), test_turn_and_stun_uri_percent_encoding()

### Community 117 - "CUDA Inference Mode Tests"
Cohesion: 0.47
Nodes (4): test_no_inference_mode_enters_inference_false_before_no_grad(), _get(), _inference_mode(), _no_grad()

### Community 121 - "Web Next.js Agent & README Docs"
Cohesion: 0.33
Nodes (5): apps/web AGENTS.md, apps/web README.md, Geist Font (next/font), Next.js Web App, Vercel Platform

### Community 122 - "Web TSConfig Include/Exclude"
Cohesion: 0.33
Nodes (4): exclude, extends, include, $schema

### Community 123 - "CI Workflow Dispatch Inputs"
Cohesion: 0.33
Nodes (6): max_jobs, default, description, type, workflow_dispatch, inputs

### Community 124 - "PNPM Workspace Build Config"
Cohesion: 0.33
Nodes (5): allowBuilds, esbuild, @parcel/watcher, @swc/core, packages

### Community 125 - "Engine-Py Agent Documentation"
Cohesion: 0.40
Nodes (5): apps/engine-py AGENTS.md, Engine Docker Targets (voice, full), JoyAI-Video-Edit, metamorph-engine, Seed-VC

### Community 127 - "Engine Latent Stats GPU Cache"
Cohesion: 0.60
Nodes (4): _patch_pipeline_latent_stats(), _denormalize_latents(), _get_stats(), _normalize_latents()

## Knowledge Gaps
- **26 isolated node(s):** `RFC-8489`, `metamorph-engine`, `metamorph`, `Expo Dark Color Tokens`, `Inter and JetBrains Mono Typography` (+21 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1213 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **26 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `EngineSettings` connect `Engine Settings Test Helpers` to `Engine Config & CUDA Guards`, `Engine Modality & Auth Errors`, `Engine Instance Lifecycle Manager`, `Engine FastAPI Main Entrypoint`, `Engine SPAN 2x Video Upscaler`, `Engine CPU Mock Test Harness`, `Engine Asset Loader & Security`, `Engine Video Pipeline Interface`, `Engine Sync Telemetry & Manager`, `Engine Voice Conversion Session`, `Dual Modality Integration Tests`, `Engine Audio Pipeline Interface`, `Engine Opus SDP & ICE Formatting`, `Engine Bootstrap & Start Config`, `Engine GstWebRtc Peer Transport`, `Engine Video Session Tests`, `Engine SDP Offer Codec Parsing`, `GStreamer WebRTC Loopback Tests`, `Engine App Lifespan & Boot`, `Engine Vendor Dir Resolution`, `Engine Asset Audio Decoding`, `Engine Hot-Swap & Emitters`?**
  _High betweenness centrality (0.033) - this node is a cross-community bridge._
- **Are the 30 inferred relationships involving `EngineSettings` (e.g. with `create_app()` and `JWTAuthenticator`) actually correct?**
  _`EngineSettings` has 30 INFERRED edges - model-reasoned connections that need verification._
- **What connects `RFC-8489`, `metamorph-engine`, `metamorph` to the rest of the system?**
  _26 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `API Auth & Core Router` be split into smaller, more focused modules?**
  _Cohesion score 0.05225718194254446 - nodes in this community are weakly interconnected._
- **Why does `GstWebRtcPeerTransport` connect `Engine GstWebRtc Peer Transport` to `Engine Config & CUDA Guards`, `Engine Modality & Auth Errors`, `Engine FastAPI Main Entrypoint`, `Engine GStreamer Codec Probes`, `Engine Settings Test Helpers`, `Engine Audio Pipeline Interface`, `Engine ICE Server Config`, `Engine Opus SDP & ICE Formatting`, `Engine GStreamer Stats Extractor`, `Engine GStreamer H264 Factories`, `GStreamer WebRTC Loopback Tests`, `Engine I420 GstBuffer Helpers`, `Engine STUN/TURN URI Formatters`?**
  _High betweenness centrality (0.022) - this node is a cross-community bridge._
- **Are the 11 inferred relationships involving `GstWebRtcPeerTransport` (e.g. with `EngineSettings` and `FrameFlags`) actually correct?**
  _`GstWebRtcPeerTransport` has 11 INFERRED edges - model-reasoned connections that need verification._
- **Should `API Media Assets & Uploads` be split into smaller, more focused modules?**
  _Cohesion score 0.07140758154569497 - nodes in this community are weakly interconnected._