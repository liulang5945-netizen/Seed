/**
 * Browser-safe vocabulary for the Taiji local-runtime life namespace: the
 * snapshot the Host polls from the runtime, the frames that carry it to a
 * panel, and the control verbs a panel issues back.
 *
 * Every field names something the runtime actually reports. A quantity nobody
 * measures stays absent rather than defaulted, because a permanent zero in the
 * contract reads as a fact and hides that the source never answered.
 */

declare module '@taiji/dsh-typert-protocol' {
  interface RemoteErrorDetailsMap {
    /** The runtime answered with a non-2xx status. */
    'life/runtime-error': { readonly status: number; readonly detail: string }
    /** The runtime never answered: connection, DNS, or timeout failure. */
    'life/runtime-unreachable': { readonly baseURL: string; readonly reason: string }
    /** The verb needs a source the running runtime does not serve. */
    'life/unavailable': { readonly source: 'life' | 'knowledge'; readonly reason: string }
    /** The runtime is in a state that forbids this verb. */
    'life/conflict': { readonly reason: string }
    /** The request is not a shape the runtime accepts. */
    'life/bad-request': { readonly field: string; readonly reason: string }
    /** A value the namespace could not carry as a Remote failure at all. */
    'life/stream-failed': { readonly reason: string }
  }
}

/** Which organ answered the life numbers. */
export type LifeSource = 'native' | 'legacy' | 'absent'

/** Whether the runtime answered the status read. */
export type LifeRuntimeState = 'ok' | 'down'

/** Whether the gated Legacy surface answered. */
export type LifeLegacyState = 'ok' | 'disabled' | 'down'

/** Whether the gated knowledge surface answered. */
export type LifeKnowledgeState = 'ok' | 'disabled' | 'down'

/** How the current training progress stream stands. */
export type LifeTrainingStreamState = 'idle' | 'streaming' | 'closed'

/** Runtime health projection. */
export interface LifeHealthView {
  /** `ok`, `loading`, `downloading`, or `error`. */
  readonly state: string
  /** Whether a model is loaded. */
  readonly modelLoaded: boolean
  /** Loaded model name, empty when none is loaded. */
  readonly modelName: string
  /** Whether the Seed native runtime is active. */
  readonly seedActive: boolean
  /** Whether startup finished. */
  readonly startupComplete: boolean
}

/** Workbench capability snapshot, from the status payload's `tools` section. */
export interface LifeWorkbenchView {
  /** Snapshot state as the runtime reports it; `ok` or an error marker. */
  readonly status: string
  /** Offered capabilities; zero is a measured zero. */
  readonly count: number
  /** The snapshot's source module, e.g. the workbench module that produced it. */
  readonly source: string
  /** Who owns the snapshot; empty when the runtime names no owner. */
  readonly owner: string
  /** Revision counter of the current snapshot. */
  readonly revision: number
  /** The runtime's own failure text, empty while the snapshot answers. */
  readonly error: string
}

/** Runtime authentication state, from the status payload's `auth` section. */
export interface LifeAuthView {
  /** Whether the runtime enforces authentication at all. */
  readonly enabled: boolean
  /** Whether this Host's request carried valid credentials. */
  readonly authenticated: boolean
  /** Whether a token was presented and validated. */
  readonly tokenValid: boolean
}

/** Host memory projection. */
export interface LifeMemoryView {
  /** Total memory in GiB. */
  readonly totalGb: number
  /** Available memory in GiB. */
  readonly availableGb: number
  /** Used memory as a percentage. */
  readonly usedPct: number
}

/** Native homeostasis measurements, scaled by the runtime to 0..100. */
export interface LifeNativeView {
  /** Observation count the organ has advanced through. */
  readonly tick: number
  /** Organ mode, for example `wake`. */
  readonly mode: string
  /** Open need map; the runtime owns the vocabulary. */
  readonly needs: Readonly<Record<string, number>>
  /** Open drive map; the runtime owns the vocabulary. */
  readonly drives: Readonly<Record<string, number>>
}

/** Legacy scheduler measurements. */
export interface LifeLegacyView {
  /** Whether the scheduler loop is running. */
  readonly isRunning: boolean
  /** Current activity, for example `idle` or `feeding`. */
  readonly lifeState: string
  /** The need the scheduler acts on first, empty when none dominates. */
  readonly dominantNeed: string
  /** Open need map; the scheduler owns the vocabulary and its scale. */
  readonly needs: Readonly<Record<string, number>>
  /** Heartbeats the scheduler counted. */
  readonly totalHeartbeats: number
  /** Events the scheduler recorded. */
  readonly totalEvents: number
  /** ISO-8601 instant of the last heartbeat, absent before the first one. */
  readonly lastHeartbeat?: string
  /** ISO-8601 instant of the last activity, absent before the first one. */
  readonly lastActivity?: string
}

/** Life numbers from whichever organ answered. */
export interface LifeLifeView {
  /** Whether that organ reports itself running. */
  readonly isRunning: boolean
  /** Native measurements, present only when the native organ answered. */
  readonly native?: LifeNativeView
  /** Legacy measurements, present only when the Legacy scheduler answered. */
  readonly legacy?: LifeLegacyView
}

/** One training progress sample from the runtime's stream. */
export interface LifeProgressView {
  /** Completed fraction, 0..1. */
  readonly fraction: number
  /** Steps completed. */
  readonly step: number
  /** Window-mean loss, as the runtime computes it. */
  readonly loss: number
  /** Seconds elapsed. */
  readonly elapsed: number
  /** Estimated seconds remaining, absent while the runtime cannot estimate. */
  readonly eta?: number
  /** Current epoch. */
  readonly epoch: number
  /** Total epochs. */
  readonly totalEpochs: number
  /** Measured samples per second. */
  readonly samplesPerSec: number
  /** Total steps planned for this run. */
  readonly totalSteps: number
}

/** One checkpoints directory entry. */
export interface LifeCheckpointView {
  /** File name inside the runtime's checkpoint directory. */
  readonly filename: string
  /** Step the checkpoint was written at. */
  readonly step: number
  /** File size in bytes. */
  readonly bytes: number
  /** ISO-8601 file modification instant, empty when the runtime omits it. */
  readonly modifiedUtc: string
  /** ISO-8601 instant the runtime recorded for the save, empty when omitted. */
  readonly savedAtUtc: string
  /** Epochs the runtime reports for the checkpoint. */
  readonly numEpochs: number
}

/** One trainable dataset file as `GET /api/train/files` lists it. */
export interface LifeDatasetView {
  /** POSIX path relative to the runtime's data directory. */
  readonly path: string
  /** File size in bytes. */
  readonly sizeBytes: number
}

/** Training state, progress, and the checkpoint roster. */
export interface LifeTrainingView {
  /** Whether a training run holds the runtime's training lock. */
  readonly isTraining: boolean
  /** Whether a pause has been requested and not yet observed. */
  readonly pauseRequested: boolean
  /** Whether a stop has been requested and not yet observed. */
  readonly stopRequested: boolean
  /** Whether a publish holds the runtime's publish lock. */
  readonly publishing: boolean
  /** Latest progress sample, present only while a stream reported one. */
  readonly progress?: LifeProgressView
  /** Checkpoint roster, newest first; absent when its read did not answer. */
  readonly checkpoints?: readonly LifeCheckpointView[]
  /** Trainable dataset roster, absent when the roster read did not answer. */
  readonly datasets?: readonly LifeDatasetView[]
  /**
   * Warnings the runtime's own progress stream carried for this Host's last
   * run — a corpus-drift notice on a resumed run is the case that matters.
   * Absent while no run reported one; a new run clears the list.
   */
  readonly warnings?: readonly string[]
}

/** One knowledge-base file as `GET /api/rag/files` lists it. */
export interface LifeKnowledgeFileView {
  /** File name inside the runtime's document directory. */
  readonly name: string
  /** File size in bytes, absent when the runtime could not stat the file. */
  readonly sizeBytes?: number
  /** `indexed` once the index holds the file, `pending` while only the file is on disk. */
  readonly status: string
}

/** Knowledge base size, present only when the gated surface answered. */
export interface LifeKnowledgeView {
  /** Indexed documents. */
  readonly docCount: number
  /** Indexed chunks. */
  readonly chunkCount: number
  /** Whether embeddings exist. */
  readonly hasEmbeddings: boolean
  /** Embedding dimension, zero when the runtime reports none. */
  readonly embedDim: number
  /** Mounted files, absent when the file list read did not answer. */
  readonly files?: readonly LifeKnowledgeFileView[]
}

/** Memory journal counts, as the consolidation status reports them. */
export interface LifeJournalView {
  /** Entries the journal holds. */
  readonly entries: number
  /** Entry counts by kind; the runtime owns the vocabulary. */
  readonly byKind: Readonly<Record<string, number>>
  /** Sessions the journal has seen. */
  readonly sessions: number
  /** Unix seconds of the newest entry, zero while the journal is empty. */
  readonly lastRecordedAt: number
}

/** The data ring's product as the runtime last wrote it. */
export interface LifeSpecView {
  /** Why the readiness gate passed, in the runtime's own words. */
  readonly reason: string
  /** Datasets the spec names, ready to hand to a training request. */
  readonly datasets: readonly string[]
  /** Weaknesses the pass measured, in the runtime's own words. */
  readonly weaknesses: readonly string[]
}

/** The newest sleep pass's own report, in the runtime's words. */
export interface LifePassReportView {
  /** What triggered the pass. */
  readonly reason: string
  /** Why the data ring was ready, or what held it back. */
  readonly specReason: string
  /** How long the pass took, in milliseconds. */
  readonly durationMs: number
  /** Weaknesses the pass measured. */
  readonly weaknesses: readonly string[]
  /** What this pass could not measure, stated instead of guessed. */
  readonly notes: readonly string[]
  /** Workbench capabilities this pass folded into the rehearsal corpus. */
  readonly workbenchCapabilities: number
}

/** Native sleep consolidation and the memory journal it rehearses. */
export interface LifeConsolidationView {
  /** Sleep passes completed. */
  readonly passes: number
  /** Unix seconds of the last pass, zero when none has run. */
  readonly lastPassAt: number
  /** Dataset-relative name of the newest corpus, empty when none was written. */
  readonly lastCorpus: string
  /** Distinct texts rolled forward across passes. */
  readonly projectedDigests: number
  /** Whether a pass is running right now. */
  readonly running: boolean
  /** The spec file as it stands, null while the readiness gate has never passed. */
  readonly spec: LifeSpecView | null
  /** The newest pass's report, null before the first pass. */
  readonly lastReport: LifePassReportView | null
  /** The journal this pass reads from, counted live. */
  readonly journal: LifeJournalView
}

/** Where the running model came from, as `GET /api/artifacts` reports it. */
export interface LifeArtifactsView {
  /** Checkpoint the live runtime answers with; empty means the built-in seed. */
  readonly activeId: string
  /** Checkpoint settings name after the next start; empty means the built-in seed. */
  readonly configuredId: string
}

/** Availability of every source behind one snapshot. */
export interface LifeAvailability {
  /** Runtime status read. */
  readonly runtime: LifeRuntimeState
  /** Gated Legacy life surface. */
  readonly legacy: LifeLegacyState
  /** Gated knowledge surface. */
  readonly knowledge: LifeKnowledgeState
  /** Training progress stream. */
  readonly trainingStream: LifeTrainingStreamState
}

/** One complete reading of the runtime, naming the organ that answered. */
export interface LifeSnapshot {
  /** Which organ answered the life numbers. */
  readonly source: LifeSource
  /** ISO-8601 instant this snapshot was observed. */
  readonly observedAt: string
  /** Whether the observation is recent enough to act on. */
  readonly fresh: boolean
  /** Poll interval in force when this snapshot was observed. */
  readonly pollIntervalMs: number
  /** Health projection, absent when the status read failed. */
  readonly health?: LifeHealthView
  /** Memory projection, absent when the status read failed. */
  readonly memory?: LifeMemoryView
  /** Life numbers, absent when neither organ answered. */
  readonly life?: LifeLifeView
  /** Training projection, absent when status failed or omitted training. */
  readonly training?: LifeTrainingView
  /** Knowledge projection, absent when the gated surface did not answer. */
  readonly knowledge?: LifeKnowledgeView
  /** Memory and consolidation projection, absent when the runtime does not serve it. */
  readonly consolidation?: LifeConsolidationView
  /** Model publish surface: which checkpoint answers, and which settings names. */
  readonly artifacts?: LifeArtifactsView
  /** Workbench capability snapshot, absent on a runtime that does not report the section. */
  readonly workbench?: LifeWorkbenchView
  /** Runtime authentication state, absent on a runtime that does not report the section. */
  readonly auth?: LifeAuthView
  /** Local Taiji V8 Stage-1 closed-loop pipeline state, absent when the runtime does not serve it. */
  readonly v8Pipeline?: LifeV8PipelineView
  /** Availability of every source behind this snapshot. */
  readonly availability: LifeAvailability
  /** One line per source that did not answer, in operator-readable form. */
  readonly unavailable: readonly string[]
}

/** Result of the single-snapshot read. */
export interface LifeSnapshotValue {
  /** The observed snapshot. */
  readonly snapshot: LifeSnapshot
}

/**
 * One frame of the Life state stream. The stream always opens with
 * `baseline`; every later frame replaces the whole snapshot, because a panel
 * renders the reading as a unit and a small snapshot makes field-level
 * increments pure overhead.
 */
export type LifeFollowFrame =
  | { readonly type: 'baseline'; readonly value: LifeSnapshot }
  | { readonly type: 'snapshot'; readonly value: LifeSnapshot }

/** Request to start a native training run. */
export interface LifeTrainStartRequest {
  /** Dataset file names inside the runtime's dataset directory; omitted uses the runtime's default corpus. */
  readonly datasets?: readonly string[]
  /** Parameter budget for the run; omitted uses the runtime's default. */
  readonly parameterBudget?: number
  /** Random seed; omitted uses the runtime's default. */
  readonly seed?: number
  /** Upper bound on symbols consumed; omitted uses the runtime's default. */
  readonly maxSymbols?: number
}

/** Request to run one native sleep consolidation pass. */
export interface LifeConsolidateRequest {
  /** Operator-visible reason recorded with the pass; omitted uses the runtime's default. */
  readonly reason?: string
}

/** Request to continue training from a saved checkpoint. */
export interface LifeResumeCheckpointRequest {
  /** Checkpoint file name inside the runtime's checkpoint directory. */
  readonly checkpoint: string
  /** Dataset paths relative to the data directory; omitted trains the runtime default corpus. */
  readonly datasets?: readonly string[]
  /** Upper bound on ticks added; omitted runs the selected corpus through once. */
  readonly maxTicks?: number
}

/** Request to answer later turns from a platform-owned checkpoint. */
export interface LifeActivateRequest {
  /** Checkpoint name inside the runtime's checkpoint directory; the empty string activates the built-in seed. */
  readonly checkpointId: string
}

/**
 * Request to upload one dataset file into the runtime's data directory.
 *
 * The Client-to-Host channel is a JSON string body, so the bytes travel as
 * canonical base64 — the same encoding the attachment admission uses for
 * browser-picked files.
 */
export interface LifeUploadDatasetRequest {
  /** File name the operator picked; the Host keeps only its basename. */
  readonly name: string
  /** The file's bytes as base64. */
  readonly data: string
}

/** Request to delete one dataset file from the runtime's data directory. */
export interface LifeDeleteDatasetRequest {
  /** POSIX path relative to the runtime's data directory, as the roster lists it. */
  readonly path: string
}

/** Request to delete one checkpoint from the runtime's checkpoint directory. */
export interface LifeDeleteCheckpointRequest {
  /** File name inside the runtime's checkpoint directory, as the roster lists it. */
  readonly filename: string
}

/**
 * Request to upload one knowledge document into the runtime's document
 * directory. The bytes travel as canonical base64 like the dataset upload.
 */
export interface LifeUploadKnowledgeRequest {
  /** File name the operator picked; the Host keeps only its basename. */
  readonly name: string
  /** The file's bytes as base64. */
  readonly data: string
}

/** Request to delete one knowledge document. */
export interface LifeDeleteKnowledgeRequest {
  /** File name inside the runtime's document directory, as the file list shows it. */
  readonly name: string
}

/** Request to force one Legacy life activity. */
export interface LifeActionRequest {
  /** Activity to force. */
  readonly action: 'feed' | 'sleep' | 'play'
  /** Operator-visible reason recorded with the activity. */
  readonly reason?: string
}

/** Result of an accepted control verb, in the runtime's own words. */
export interface LifeControlValue {
  /** Message the runtime returned for the accepted verb. */
  readonly message: string
}

/** Device selector for local Taiji V8 Stage-1 training. */
export type LifeV8DeviceChoice = 'auto' | 'cpu' | 'cuda'

/** Precision selector for local Taiji V8 Stage-1 training. */
export type LifeV8PrecisionChoice = 'auto' | 'fp32' | 'bf16'

/** Validation set handling mode during V8 corpus pack construction. */
export type LifeV8ValMode = 'auto' | 'reuse_frozen' | 'split_new'

/** Recommended hyperparameter preset for one compute device class. */
export interface LifeV8ComputePreset {
  /** Resolved compute device (`cpu` or `cuda`). */
  readonly device: 'cpu' | 'cuda'
  /** Resolved numeric precision (`fp32` or `bf16`). */
  readonly precision: 'fp32' | 'bf16'
  /** Whether BF16 autocast is enabled. */
  readonly bf16: boolean
  /** Whether TF32 math is enabled. */
  readonly tf32: boolean
  /** CPU thread count (0 means unused on CUDA). */
  readonly threads: number
  /** Recommended batch size. */
  readonly batchSize: number
  /** Recommended sequence length in bytes. */
  readonly seqLen: number
  /** Recommended default step count. */
  readonly steps: number
  /** Evaluation interval in steps. */
  readonly evalEvery: number
  /** Validation batches per evaluation. */
  readonly valBatches: number
  /** Peak learning rate. */
  readonly lr: number
  /** Minimum cosine learning rate. */
  readonly minLr: number
  /** Warmup step count. */
  readonly warmupSteps: number
}

/** Detected local CPU and CUDA capabilities for V8 training. */
export interface LifeV8HardwareView {
  /** Logical CPU core count. */
  readonly cpuCores: number
  /** Total system memory in GiB. */
  readonly ramGb: number
  /** Whether CUDA is available to PyTorch. */
  readonly cudaAvailable: boolean
  /** Detected CUDA GPU name, empty when unavailable. */
  readonly gpuName: string
  /** Detected CUDA VRAM in GiB. */
  readonly vramGb: number
  /** CUDA compute capability string (e.g. `8.9`), empty when unavailable. */
  readonly cudaCapability: string
  /** Whether CUDA hardware supports native (non-emulated) BF16. */
  readonly cudaBf16Supported: boolean
  /** Whether CUDA hardware supports TF32 tensor cores. */
  readonly cudaTf32Supported: boolean
  /** Whether the CPU reports BF16 support. */
  readonly cpuBf16Supported: boolean
  /** Device the runtime recommends for `auto`. */
  readonly recommendedDevice: 'cpu' | 'cuda'
  /** Concrete CPU and CUDA default presets. */
  readonly presets: Readonly<{ cpu: LifeV8ComputePreset; cuda: LifeV8ComputePreset }>
}

/** One frozen benchmark validation ruler discovered under `data/`. */
export interface LifeV8RulerView {
  /** POSIX path relative to the runtime's `data/` directory. */
  readonly path: string
  /** File name of the validation ruler. */
  readonly name: string
  /** File size in bytes. */
  readonly sizeBytes: number
  /** Number of uint16 byte-tokens in the ruler. */
  readonly tokenCount: number
  /** Last modification time in UTC ISO-8601 format. */
  readonly modifiedUtc: string
}

/** Cleaning, deduplication, and anti-leakage counters for one V8 corpus pack. */
export interface LifeV8PackStatsView {
  /** Total raw documents scanned before filtering. */
  readonly rawDocs: number
  /** Documents dropped for being shorter than `minBytes`. */
  readonly droppedShort: number
  /** Documents dropped by boilerplate/persona noise filters. */
  readonly droppedNoise: number
  /** Documents dropped for matching capability-suite eval prompts. */
  readonly droppedEvalPrompt: number
  /** Training documents dropped for exact overlap with val or frozen rulers. */
  readonly droppedValLeakExact: number
  /** Training documents dropped for prefix overlap with val or frozen rulers. */
  readonly droppedValLeakPrefix: number
  /** Duplicate documents removed by exact digest inside training. */
  readonly droppedTrainDupExact: number
  /** Near-duplicate documents removed by prefix digest inside training. */
  readonly droppedTrainDupPrefix: number
  /** Retained training documents written to `train.bin`. */
  readonly keptTrainDocs: number
  /** Retained or reused validation documents. */
  readonly keptValDocs: number
  /** Number of uint16 tokens in `train.bin`. */
  readonly trainTokens: number
  /** Number of uint16 tokens in `val.bin`. */
  readonly valTokens: number
}

/** One prepared V8 corpus pack ready for Stage-1 training. */
export interface LifeV8PackView {
  /** Unique pack identifier. */
  readonly packId: string
  /** Operator-visible pack name. */
  readonly name: string
  /** Creation time in UTC ISO-8601 format, empty for prebuilt canonical packs. */
  readonly createdAtUtc: string
  /** Raw source dataset paths relative to `data/`. */
  readonly sourceDatasets: readonly string[]
  /** Validation strategy used (`reuse_frozen` or `split_new`). */
  readonly valMode: string
  /** Relative path to `train.bin` under `data/`. */
  readonly trainBin: string
  /** Relative path to `val.bin` under `data/`. */
  readonly valBin: string
  /** Size of `train.bin` in bytes. */
  readonly trainBytes: number
  /** Size of `val.bin` in bytes. */
  readonly valBytes: number
  /** Token count of `train.bin`. */
  readonly trainTokens: number
  /** Token count of `val.bin`. */
  readonly valTokens: number
  /** Frozen rulers checked during decontamination. */
  readonly frozenRulersChecked: readonly string[]
  /** Whether `val.bin` yields disjoint `val`/`ctrl` halves at `seq_len=256`. */
  readonly valCtrlDisjointSeq256: boolean
  /** Whether `val.bin` yields disjoint `val`/`ctrl` halves at `seq_len=512`. */
  readonly valCtrlDisjointSeq512: boolean
  /** Whether the pack may be deleted by the operator. */
  readonly deletable: boolean
  /** Cleaning and decontamination statistics. */
  readonly stats: LifeV8PackStatsView
}

/** Status of the latest corpus packing & decontamination background job. */
export interface LifeV8PrepareJobView {
  /** Unique job identifier. */
  readonly jobId: string
  /** Job state (`running`, `completed`, or `failed`). */
  readonly status: string
  /** Start timestamp in UTC ISO-8601 format. */
  readonly startedAtUtc: string
  /** Completion timestamp in UTC ISO-8601 format, empty while running. */
  readonly finishedAtUtc: string
  /** Source dataset paths requested. */
  readonly datasets: readonly string[]
  /** Validation mode requested. */
  readonly valMode: string
  /** Produced pack manifest, null until completed. */
  readonly manifest: LifeV8PackView | null
  /** Error message when failed, empty otherwise. */
  readonly error: string
  /** Whether an auto-chained Stage-1 training run started after packing. */
  readonly autoTrainStarted: boolean
  /** Error message if auto-chained training failed to launch. */
  readonly autoTrainError: string
}

/** Live telemetry for the latest managed local V8 Stage-1 training run. */
export interface LifeV8RunView {
  /** Unique run identifier. */
  readonly runId: string
  /** Lifecycle status (`running`, `paused`, `stopping`, `stopped`, `completed`, or `failed`). */
  readonly status: string
  /** Whether the subprocess currently holds the training lock. */
  readonly active: boolean
  /** OS process id of the trainer subprocess. */
  readonly pid: number
  /** Pack id used for training. */
  readonly packId: string
  /** Output directory path relative to the project root. */
  readonly outDir: string
  /** Resolved compute device (`cpu` or `cuda`). */
  readonly device: 'cpu' | 'cuda'
  /** Resolved numeric precision (`fp32` or `bf16`). */
  readonly precision: 'fp32' | 'bf16'
  /** Runtime explanation for the chosen device and precision. */
  readonly deviceReason: string
  /** Active batch size. */
  readonly batchSize: number
  /** Active sequence length. */
  readonly seqLen: number
  /** Target step budget for this run. */
  readonly targetSteps: number
  /** Starting global optimizer step. */
  readonly startStep: number
  /** Current global optimizer step. */
  readonly step: number
  /** Steps finished in this run. */
  readonly stepsDone: number
  /** Completed fraction in `0..1`. */
  readonly fraction: number
  /** Active training elapsed seconds (pause time excluded). */
  readonly elapsedS: number
  /** Estimated remaining seconds, null when unavailable. */
  readonly etaS: number | null
  /** Measured throughput in bytes per second. */
  readonly bps: number
  /** Latest training loss, null before first eval. */
  readonly trainLoss: number | null
  /** Latest selection validation loss, null before first eval. */
  readonly valLoss: number | null
  /** Latest validation bits-per-byte, null before first eval. */
  readonly valBpb: number | null
  /** Latest disjoint control validation loss, null before first eval. */
  readonly ctrlValLoss: number | null
  /** Best validation loss observed during the run. */
  readonly bestValLoss: number | null
  /** Current model parameter count, null before reported. */
  readonly params: number | null
  /** Natural topology growth events recorded in this run. */
  readonly growthEvents: number
  /** Whether `val.bin` split into disjoint `val` and `ctrl` halves for `seqLen`. */
  readonly valCtrlDisjoint: boolean
  /** Project-relative path to `best_v8.pt`, empty until saved. */
  readonly bestCheckpoint: string
  /** Project-relative path to `latest_v8.pt`, empty until saved. */
  readonly latestCheckpoint: string
  /** Start timestamp in UTC ISO-8601 format. */
  readonly startedAtUtc: string
  /** Finish timestamp in UTC ISO-8601 format, empty while running. */
  readonly finishedAtUtc: string
  /** Process exit code, null while running. */
  readonly exitCode: number | null
  /** Error summary when failed, empty otherwise. */
  readonly error: string
}

/** One discoverable V8 checkpoint capsule or session file. */
export interface LifeV8CheckpointView {
  /** Project-relative path (e.g. `data/v8_runs/.../best_v8.pt`). */
  readonly path: string
  /** Checkpoint file name. */
  readonly name: string
  /** Logical directory group. */
  readonly group: string
  /** File size in bytes. */
  readonly sizeBytes: number
  /** Last modification Unix timestamp in seconds. */
  readonly mtimeEpoch: number
}

/** Active Taiji V8 living runtime summary. */
export interface LifeV8RuntimeView {
  /** Whether a V8 living runtime is currently activated. */
  readonly active: boolean
  /** Runtime display name when active. */
  readonly name: string
  /** Activated checkpoint path, empty when inactive. */
  readonly checkpointPath: string
  /** Parameter count when active, zero otherwise. */
  readonly parameters: number
}

/** Full projection of `GET /api/train/v8/status`. */
export interface LifeV8PipelineView {
  /** Detected local CPU and CUDA capabilities. */
  readonly hardware: LifeV8HardwareView
  /** Discovered frozen validation rulers under `data/`. */
  readonly frozenRulers: readonly LifeV8RulerView[]
  /** Available V8 corpus packs (user-built and prebuilt canonical). */
  readonly packs: readonly LifeV8PackView[]
  /** Latest corpus preparation job, null before any run. */
  readonly prepareJob: LifeV8PrepareJobView | null
  /** Latest V8 Stage-1 training run, null before any run. */
  readonly run: LifeV8RunView | null
  /** Discoverable V8 checkpoints for resume or activation. */
  readonly checkpoints: readonly LifeV8CheckpointView[]
  /** Current active V8 living runtime state. */
  readonly runtime: LifeV8RuntimeView
}

/** Optional Stage-1 training parameters chained immediately after packing completes. */
export interface LifeV8AutoTrainConfig {
  /** Optional V8 checkpoint path to resume from. */
  readonly resumeCheckpoint?: string
  /** Target compute device (`auto`, `cpu`, or `cuda`). */
  readonly device?: LifeV8DeviceChoice
  /** Target numeric precision (`auto`, `fp32`, or `bf16`). */
  readonly precision?: LifeV8PrecisionChoice
  /** Optimizer step budget. */
  readonly steps?: number
  /** Optional batch size override. */
  readonly batchSize?: number
  /** Optional sequence length override. */
  readonly seqLen?: number
  /** Optional peak learning rate override. */
  readonly lr?: number
  /** Optional minimum learning rate override. */
  readonly minLr?: number
  /** Optional warmup steps override. */
  readonly warmupSteps?: number
  /** Optional evaluation interval in steps. */
  readonly evalEvery?: number
  /** Optional validation batches per evaluation. */
  readonly valBatches?: number
  /** Enable organic V8 multi-axis growth. */
  readonly autoGrow?: boolean
  /** Maximum parameter ceiling for organic growth. */
  readonly growMaxParams?: number
  /** Enable V8 R2 unified protocol. */
  readonly r2Protocol?: boolean
  /** Reset rolling growth/sampler state when switching corpora. */
  readonly resetCorpusState?: boolean
  /** Optional friendly run name. */
  readonly runName?: string
}

/** Request to deduplicate, decontaminate, and pack raw datasets for V8 Stage-1. */
export interface LifeV8PrepareCorpusRequest {
  /** Dataset paths relative to the runtime's `data/` directory. */
  readonly datasets: readonly string[]
  /** Optional operator label for the output pack. */
  readonly packName?: string
  /** Validation strategy (`auto`, `reuse_frozen`, or `split_new`). */
  readonly valMode?: LifeV8ValMode
  /** Frozen validation ruler path when `valMode` is `reuse_frozen`. */
  readonly frozenValBin?: string
  /** Whether to decontaminate against all discovered frozen rulers. */
  readonly decontaminateAllRulers?: boolean
  /** Validation split fraction when `valMode` is `split_new`. */
  readonly valRatio?: number
  /** Optional auto-chained Stage-1 training configuration. */
  readonly autoTrain?: LifeV8AutoTrainConfig
}

/** Request to start a managed local V8 Stage-1 training run. */
export interface LifeV8StartTrainingRequest {
  /** Prepared pack identifier to train on. */
  readonly packId?: string
  /** Direct `train.bin` path relative to `data/` when not using `packId`. */
  readonly trainBin?: string
  /** Direct `val.bin` path relative to `data/` when not using `packId`. */
  readonly valBin?: string
  /** Optional V8 checkpoint path to resume from. */
  readonly resumeCheckpoint?: string
  /** Target compute device (`auto`, `cpu`, or `cuda`). */
  readonly device?: LifeV8DeviceChoice
  /** Target numeric precision (`auto`, `fp32`, or `bf16`). */
  readonly precision?: LifeV8PrecisionChoice
  /** Optimizer step budget. */
  readonly steps?: number
  /** Optional batch size override. */
  readonly batchSize?: number
  /** Optional sequence length override. */
  readonly seqLen?: number
  /** Optional peak learning rate override. */
  readonly lr?: number
  /** Optional minimum learning rate override. */
  readonly minLr?: number
  /** Optional warmup steps override. */
  readonly warmupSteps?: number
  /** Optional evaluation interval in steps. */
  readonly evalEvery?: number
  /** Optional validation batches per evaluation. */
  readonly valBatches?: number
  /** Enable organic V8 multi-axis growth. */
  readonly autoGrow?: boolean
  /** Maximum parameter ceiling for organic growth. */
  readonly growMaxParams?: number
  /** Enable V8 R2 unified protocol. */
  readonly r2Protocol?: boolean
  /** Reset rolling growth/sampler state when resuming on a new corpus. */
  readonly resetCorpusState?: boolean
  /** Optional friendly run name. */
  readonly runName?: string
}

/** Request to activate a trained Taiji V8 living checkpoint. */
export interface LifeV8ActivateRequest {
  /** Project-relative V8 checkpoint path inside `data/`, `checkpoints/`, or `output/`. */
  readonly checkpointPath: string
  /** Inference device (`cpu` or `cuda`). */
  readonly device?: 'cpu' | 'cuda'
  /** Optional living subject identifier. */
  readonly subjectId?: string
}
